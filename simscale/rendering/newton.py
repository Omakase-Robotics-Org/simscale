"""Newton camera adapters for the Isaac Lab 3.0 PhysX task runtime."""

import logging
from functools import partial

import newton
import numpy as np
import warp as wp
from isaaclab.scene_data import SceneDataFormat
from isaaclab.sim import SimulationContext
from isaaclab.sim.views import FrameView
from isaaclab.utils.buffers import TimestampedBuffer
from isaaclab_newton.physics import NewtonBuilderCfg, NewtonQueries
from isaaclab_newton.renderers.newton_warp_renderer import NewtonWarpRenderer
from isaaclab_newton.renderers.visual_material import VisualMaterialWriter
from pxr import Tf, Usd, UsdGeom, UsdLux

from .newton_config import NewtonCameraBackendCfg
from .newton_kernels import _clip_camera_rays, _mounted_camera_poses, _multisample_rays
from .newton_materials import match_diffuse_materials
from .runtime import NEWTON_RUNTIME_HELP

logger = logging.getLogger(__name__)


def _usd_pose(matrix):
    """Convert a USD row-vector transform to a Warp position and xyzw quaternion."""
    position = matrix.ExtractTranslation()
    rotation = matrix.ExtractRotationQuat()
    return (*position, *rotation.GetImaginary(), rotation.GetReal())


def _image_view(array):
    """View a single-camera Lab 3.0 buffer as Newton's world-height-width layout."""
    return None if array is None else array.reshape((array.shape[0], array.shape[2], array.shape[3]))


class NewtonCameraBackend:
    """Keep visual geometry and poses for rigid PhysX scenes."""

    def __init__(self, cfg):
        builder = SimulationContext.instance().get_or_create_backend(NewtonBuilderCfg(physics_cfg=cfg.physics_cfg))
        self.model = builder.finalize(device=cfg.device)
        if self.model.particle_count:
            raise ValueError("The Newton camera adapter currently supports rigid task scenes only.")
        self.state_0 = self.model.state()
        self.bvh_refit = TimestampedBuffer()

    def create_visual_material_writer(self, batches):
        """Expose the same shape-color update interface as Isaac Lab's renderer."""
        return VisualMaterialWriter(self.model, batches)

    def close(self):
        """Release geometry after the camera sensors have closed."""
        self.model = self.state_0 = None


class NewtonCameraRenderer(NewtonWarpRenderer):
    """Render rigid task scenes with Newton's Warp or OptiX camera implementation.

    The task continues to use PhysX. A Newton model supplies visual geometry and
    acceleration structures, with body poses copied from the scene data provider.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self._cameras = []
        self._notice = None
        self._appearance_dirty = False
        self.newton_cfg = NewtonCameraBackendCfg(
            physics_cfg=self.newton_cfg.physics_cfg, device=self.newton_cfg.device
        )

    def prepare_stage(self, stage, num_envs):
        """Retain the visual stage before model initialization."""
        self._stage = stage

    def initialize(self):
        """Bind the scene model and configure the selected camera ray tracer."""
        if not hasattr(newton.sensors, "SensorCamera"):
            raise RuntimeError(NEWTON_RUNTIME_HELP)
        sim = SimulationContext.instance()
        self._stage = sim.stage
        self.backend = sim.get_or_create_backend(self.newton_cfg)
        self._scene_data_provider = sim.get_scene_data_provider()
        self._transform_mapping = self._scene_data_provider.create_mapping(list(self.backend.model.body_label))
        if self.cfg.profile != "original":
            match_diffuse_materials(self.backend.model, self._stage, self.cfg.profile)
        self.newton_sensor = _CameraAdapter(self.backend.model, self.cfg, self._stage)
        self._optix_timestamp = None
        self._notice = Tf.Notice.Register(Usd.Notice.ObjectsChanged, self._scene_changed, self._stage)

    def _scene_changed(self, notice, stage):
        """Defer material and light changes until the next synchronous capture."""
        for path in (*notice.GetChangedInfoOnlyPaths(), *notice.GetResyncedPaths()):
            if path.name.startswith(("inputs:", "outputs:", "material:binding", "primvars:display")):
                self._appearance_dirty = True

    def create_render_data(self, spec):
        """Track camera captures so material reloads invalidate captured queries."""
        data = super().create_render_data(spec)
        if data._distortion is not None:
            raise ValueError("Newton task cameras currently require pinhole projection.")
        data.mount_view = FrameView(spec.cfg.prim_path, device=spec.device, stage=self._stage)
        indices = {path: i for i, path in enumerate(self.backend.model.body_label)}
        cache = UsdGeom.XformCache()
        parents, prefixes = [], []
        for path in spec.camera_prim_paths:
            parent = self._stage.GetPrimAtPath(path).GetParent()
            body = parent
            while body and str(body.GetPath()) not in indices:
                body = body.GetParent()
            prefix = cache.GetLocalToWorldTransform(parent)
            if body:
                prefix = prefix * cache.GetLocalToWorldTransform(body).GetInverse()
            parents.append(indices[str(body.GetPath())] if body else -1)
            prefixes.append(_usd_pose(prefix))
        device = self.backend.model.device
        data.mount_parents = wp.array(parents, dtype=wp.int32, device=device)
        data.mount_prefixes = wp.array(prefixes, dtype=wp.transformf, device=device)
        data.live_positions = wp.empty(spec.num_instances, dtype=wp.vec3f, device=device)
        data.live_rotations = wp.empty(spec.num_instances, dtype=wp.quatf, device=device)
        self._cameras.append(data)
        return data

    def render(self, render_data):
        """Refresh body transforms and render without changing the physics solver."""
        if self._appearance_dirty:
            if self.cfg.profile != "original":
                match_diffuse_materials(self.backend.model, self._stage, self.cfg.profile)
            self.newton_sensor = _CameraAdapter(self.backend.model, self.cfg, self._stage)
            for camera in self._cameras:
                camera.newton_sensor = self.newton_sensor
                camera.graph = None
            self._appearance_dirty = False
        backend, provider = self.backend, self._scene_data_provider
        poses = SceneDataFormat.Transform()
        if provider.get_transforms(poses, mapping=self._transform_mapping, count=backend.model.body_count):
            backend.state_0.body_q = poses.transforms
        # FrameView world poses can remain at their USD values when Kit camera
        # rendering is off. Compose each live local mount with the PhysX body pose.
        positions, rotations = render_data.mount_view.get_local_poses()
        position_array, rotation_array = positions.warp, rotations.warp
        position_array = wp.array(
            ptr=position_array.ptr,
            shape=(self.backend.model.world_count,),
            dtype=wp.vec3f,
            device=position_array.device,
            copy=False,
        )
        rotation_array = wp.array(
            ptr=rotation_array.ptr,
            shape=(self.backend.model.world_count,),
            dtype=wp.quatf,
            device=rotation_array.device,
            copy=False,
        )
        wp.launch(
            _mounted_camera_poses,
            self.backend.model.world_count,
            [
                backend.state_0.body_q,
                render_data.mount_parents,
                render_data.mount_prefixes,
                position_array,
                rotation_array,
                render_data.camera_transforms,
                render_data.live_positions,
                render_data.live_rotations,
            ],
            device=self.backend.model.device,
        )
        timestamp = provider.backend.transforms_timestamp
        kind = self.newton_sensor.sensor.backend
        if kind == "warp":
            render_data.graph = NewtonQueries.run_query(
                backend,
                timestamp,
                partial(self._launch_render, render_data),
                render_data.graph,
                use_cuda_graph=self.cfg.use_cuda_graph,
            )
        else:
            if timestamp != self._optix_timestamp:
                if backend.model.optix_shapes is None:
                    backend.model.bvh_build_shapes(backend.state_0, backend="optix")
                else:
                    backend.model.bvh_refit_shapes(backend.state_0, backend="optix")
                self._optix_timestamp = timestamp
            self._launch_render(render_data)
        if render_data.ppisp_pipeline is not None:
            render_data.ppisp_pipeline.apply(render_data._ppisp_hdr_source, render_data._ppisp_rgba_dest)

    def update_camera(self, render_data, positions, orientations, intrinsics):
        """Update mounted poses and retain calibrated rays for the quality profile."""
        super().update_camera(render_data, positions, orientations, intrinsics)
        if not hasattr(render_data, "clipped_rays"):
            wp.launch(
                _clip_camera_rays,
                (render_data.height, render_data.width),
                [render_data.camera_rays, render_data.near_clip or 0.0],
                device=self.backend.model.device,
            )
            render_data.clipped_rays = True
        if self.cfg.samples_per_pixel > 1 and not hasattr(render_data, "sampled_rays"):
            if render_data._distortion is not None:
                raise ValueError("The Newton quality profile currently requires pinhole cameras.")
            render_data.sampled_rays = wp.empty(
                (render_data.height, render_data.width, self.cfg.samples_per_pixel, 2),
                dtype=wp.vec3f,
                device=self.backend.model.device,
            )
            wp.launch(
                _multisample_rays,
                (render_data.height, render_data.width, self.cfg.samples_per_pixel),
                [intrinsics.warp, render_data.sampled_rays, render_data.near_clip or 0.0],
                device=self.backend.model.device,
            )

    def update_camera_intrinsics(self, render_data, intrinsics, parameters):
        """Update multisampled rays when calibration changes at runtime."""
        super().update_camera_intrinsics(render_data, intrinsics, parameters)
        wp.launch(
            _clip_camera_rays,
            (render_data.height, render_data.width),
            [render_data.camera_rays, render_data.near_clip or 0.0],
            device=self.backend.model.device,
        )
        if hasattr(render_data, "sampled_rays"):
            wp.launch(
                _multisample_rays,
                (render_data.height, render_data.width, self.cfg.samples_per_pixel),
                [intrinsics, render_data.sampled_rays, render_data.near_clip or 0.0],
                device=self.backend.model.device,
            )

    def _launch_render(self, render_data):
        """Pass the persistent camera buffers to the installed Newton camera API."""
        sensor = self.newton_sensor.sensor
        outputs = render_data.outputs
        sensor.default_render_config.max_distance = render_data.far_clip or self.cfg.max_distance
        background_depth = {
            "none": float("inf"),
            "zero": 0.0,
            "max": sensor.default_render_config.max_distance,
        }[self.cfg.depth_clipping_behavior]
        sensor.update(
            self.backend.state_0,
            render_data.camera_transforms.flatten(),
            getattr(
                render_data,
                "sampled_rays",
                render_data.camera_rays.reshape((render_data.height, render_data.width, 1, 2)),
            ),
            color_image=_image_view(outputs.color_image),
            hdr_color_image=_image_view(outputs.hdr_color_image),
            albedo_image=_image_view(outputs.albedo_image),
            depth_image=_image_view(outputs.depth_image),
            forward_depth_image=_image_view(outputs.forward_depth_image),
            normal_image=_image_view(outputs.normals_image),
            shape_index_image=_image_view(outputs.shape_index_image),
            clear_data=sensor.ClearData(clear_color=render_data.clear_color, clear_depth=background_depth),
            sync_deformables=False,
        )
        if set(render_data._depth_dests) & render_data._PLANE_DEPTH_KINDS:
            render_data._copy_plane_depth()
            render_data._apply_depth_clipping(self.cfg.depth_clipping_behavior)
        render_data._convert_segmentation()

    def read_output(self, render_data, camera_data):
        """Publish capture poses alongside pixels from the same physics state."""
        super().read_output(render_data, camera_data)
        wp.copy(camera_data.pos_w.warp, render_data.live_positions)
        wp.copy(camera_data.quat_w_world.warp, render_data.live_rotations)

    def cleanup(self, render_data):
        """Drop a camera and its graph when the sensor is removed."""
        if render_data in self._cameras:
            self._cameras.remove(render_data)
        if render_data is not None and hasattr(render_data, "mount_view"):
            render_data.mount_view.close()
        super().cleanup(render_data)

    def close(self):
        """Unregister visual updates before releasing native camera resources."""
        if self._notice is not None:
            self._notice.Revoke()
            self._notice = None
        for camera in self._cameras:
            camera.mount_view.close()
        self._cameras.clear()
        super().close()


class _CameraAdapter:
    """Keep the Lab 3.0 camera-buffer layout while using Newton's current API."""

    def __init__(self, model, cfg, stage):
        self.model = model
        self.sensor = newton.sensors.SensorCamera(
            model,
            backend="optix" if cfg.renderer_type == "newton_optix" else "warp",
            default_render_config=newton.sensors.SensorCamera.RenderConfig(
                enable_textures=cfg.enable_textures,
                enable_shadows=cfg.enable_shadows,
                enable_ambient_lighting=cfg.enable_ambient_lighting,
                enable_backface_culling=cfg.enable_backface_culling,
                render_order=newton.sensors.SensorCamera.RenderOrder[cfg.render_order.upper()],
                tile_width=cfg.tile_rendering_width,
                tile_height=cfg.tile_rendering_height,
                block_dim=cfg.kernel_block_dim,
            ),
        )
        self.utils = self.sensor
        if cfg.samples_per_pixel > 1:
            self.sensor.default_render_config.anti_aliasing = self.sensor.AntiAliasing.MSAA
        if cfg.profile == "original" and cfg.create_default_light:
            self.sensor.create_default_light(enable_shadows=cfg.enable_shadows)
        elif cfg.profile != "original":
            self.sensor.default_render_config.enable_shadows = cfg.profile == "quality"
            illumination = np.ones(3)
            for prim in stage.Traverse():
                if prim.IsA(UsdLux.DomeLight):
                    dome = UsdLux.DomeLight(prim)
                    illumination = np.asarray(dome.GetColorAttr().Get()) * float(dome.GetIntensityAttr().Get()) / 600
                    if dome.GetTextureFileAttr().Get():
                        logger.warning(
                            "Newton cameras approximate dome color and intensity; HDRI maps are not sampled."
                        )
                    break
            self.sensor.set_ambient_light(tuple(illumination * 0.7), tuple(illumination * 0.08))
            self.sensor.create_default_light(
                enable_shadows=cfg.profile == "quality",
                direction=wp.vec3f(-0.5, 0.4, -0.7),
                color=tuple(illumination * 0.25),
            )
