"""Connect Isaac Lab's camera sensors to an isolated OVRTX renderer."""

import os
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import torch
import warp as wp
from isaaclab.renderers import BaseRenderer
from isaaclab.renderers.camera_render_spec import CameraRenderSpec
from isaaclab.scene_data import SceneDataFormat
from isaaclab.sim import SimulationContext
from isaaclab.sim.views import FrameView
from isaaclab_ov.renderers.ovrtx_usd import build_render_product_as_string
from pxr import Tf, Usd, UsdGeom
from torch.multiprocessing.reductions import reduce_tensor


@dataclass
class _Camera:
    spec: CameraRenderSpec
    render_scope_name: str
    view: FrameView
    local_poses: np.ndarray | None = None
    intrinsics: np.ndarray | None = None
    render_product_name: str = "RenderProduct"
    outputs: dict = field(default_factory=dict)
    shared: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)


class PhysxOvrtxRenderer(BaseRenderer):
    """Publish synchronous tiled camera frames from the same PhysX scene as the task.

    Kit and standalone OVRTX own separate native USD runtimes. The worker receives the
    composed visual scene, then only rigid transforms on ordinary simulation steps.
    Images remain on the rendering GPU until the camera requests its output.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.cameras = {}
        self._next_camera = 0
        self._stage = self._notice = self._process = self._connection = self._files = None
        self._dirty = True
        self._scene_file = None
        self._pending = set()
        self._timestamp = None
        self._matrices = SceneDataFormat.TransposedMatrix44d()

    def supported_output_types(self):
        """Expose the render products declared by this camera configuration."""
        return self.cfg.supported_output_types()

    def prepare_stage(self, stage, num_envs):
        """Watch the live USD stage for changes to rendered appearance."""
        self._stage = stage
        self._notice = Tf.Notice.Register(Usd.Notice.ObjectsChanged, self._scene_changed, stage)

    def _scene_changed(self, notice, stage):
        # Physics owns rigid transforms. USD owns shading, visibility, camera calibration
        # and lighting. Coalesce any number of appearance edits into one scene reload.
        if self._dirty:
            return
        for path in (*notice.GetResyncedPaths(), *notice.GetChangedInfoOnlyPaths()):
            if not str(path).startswith("/World/"):
                continue
            if path.name.startswith(
                ("inputs:", "outputs:", "material:binding", "primvars:display", "collection:", "semantics:")
            ) or path.name in {
                "visibility",
                "focalLength",
                "horizontalAperture",
                "verticalAperture",
                "horizontalApertureOffset",
                "verticalApertureOffset",
                "clippingRange",
            }:
                self._dirty = True
                return
            if path.IsPrimPath() or path.name.startswith("xformOp"):
                prim = stage.GetPrimAtPath(path.GetPrimPath())
                if prim and (
                    prim.IsA(UsdGeom.Camera)
                    or prim.GetTypeName().endswith("Light")
                    or prim.GetTypeName() in ("Material", "Shader", "Mesh")
                ):
                    self._dirty = True
                    return

    def create_render_data(self, spec):
        """Register one tiled sensor and its calibrated camera mounts."""
        name = f"SimScaleCamera{self._next_camera}"
        self._next_camera += 1
        view = FrameView(spec.cfg.prim_path, device=spec.device, stage=self._stage)
        camera = _Camera(spec, name, view)
        self.cameras[name] = camera
        self._dirty = True
        return camera

    def set_outputs(self, render_data, output_data):
        """Allocate exportable CUDA storage for each Isaac Lab observation buffer."""
        render_data.outputs = output_data
        device = torch.device(render_data.spec.device)
        self._gpu = device.index if device.type == "cuda" and device.index is not None else torch.cuda.current_device()
        render_data.shared = {
            name: torch.empty_like(buf.torch, device=f"cuda:{self._gpu}") for name, buf in output_data.items()
        }
        self._dirty = True

    def _start_worker(self):
        parent, child = socket.socketpair()
        with child, parent:
            # The child inherits the bidirectional control socket as file descriptor 0.
            self._process = subprocess.Popen(
                [sys.executable, "-c", "from simscale.rendering.worker import serve\nserve(0)"],
                stdin=child,
            )
            self._connection = Connection(parent.detach())
        self._files = TemporaryDirectory(prefix="simscale-ovrtx-")

    def _request(self, *command):
        """Wait for a complete capture or surface the worker traceback in the simulator."""
        try:
            self._connection.send(command)
            timeout_s = float(os.environ.get("SIMSCALE_OVRTX_TIMEOUT_S", "300"))
            if not self._connection.poll(timeout_s):
                raise TimeoutError(f"OVRTX did not finish the camera request within {timeout_s:g} seconds.")
            ok, result = self._connection.recv()
        except (BrokenPipeError, EOFError, ConnectionResetError) as exc:
            raise RuntimeError(f"OVRTX worker exited during {command[0]} (status {self._process.poll()}).") from exc
        if not ok:
            raise RuntimeError(f"OVRTX {command[0]} failed:\n{result}")
        return result

    def _load_scene(self):
        """Publish the composed scene, calibrated cameras and shared buffer handles."""
        if self._process is None:
            self._start_worker()
        sim = SimulationContext.instance()
        self._provider = sim.get_scene_data_provider()
        paths = self._provider.backend.transform_paths
        cache = UsdGeom.XformCache()
        scales = [
            np.linalg.norm(np.asarray(cache.GetLocalToWorldTransform(self._stage.GetPrimAtPath(path)))[:3, :3], axis=1)
            for path in paths
        ]
        self._scales = wp.array(np.asarray(scales), dtype=wp.vec3f, device=sim.device)
        with NamedTemporaryFile(dir=self._files.name, suffix=".usdc", delete=False) as file:
            scene_path = Path(file.name)
        self._stage.Flatten().Export(str(scene_path))
        cameras = {}
        for name, camera in self.cameras.items():
            spec = camera.spec
            cameras[name] = {
                "product": build_render_product_as_string(spec, camera, device_id=self._gpu),
                "paths": spec.camera_prim_paths,
                "num_envs": spec.num_instances,
                "width": spec.cfg.width,
                "height": spec.cfg.height,
                "data_types": tuple(spec.cfg.data_types or ("rgb",)),
                "background_color": spec.cfg.background_color,
                "isp_enabled": spec.cfg.isp_cfg is not None,
                "local_poses": camera.local_poses,
                "intrinsics": camera.intrinsics,
                "buffers": {key: reduce_tensor(tensor)[1] for key, tensor in camera.shared.items()},
            }
        self._request(
            "load",
            str(scene_path),
            paths,
            cameras,
            self._gpu,
            self.cfg.profile,
            self.cfg.antialiasing,
            self.cfg.product_layout,
        )
        if self._scene_file is not None:
            self._scene_file.unlink()
        self._scene_file = scene_path
        self._pending.clear()
        self._dirty = False

    def update_transforms(self):
        """Take a single PhysX snapshot when the batch of camera poses is ready."""

    def update_geometries(self):
        """Task meshes are rigid and follow their PhysX bodies."""

    def update_camera(self, render_data, positions, orientations, intrinsics):
        """Capture local mount edits, including poses written only to PhysX Fabric."""
        position, rotation = render_data.view.get_local_poses()
        poses = np.concatenate((position.torch.cpu().numpy(), rotation.torch.cpu().numpy()), axis=1)
        if render_data.local_poses is None or not np.allclose(render_data.local_poses, poses, atol=1e-6):
            render_data.local_poses = poses
            self._dirty = True

    def update_camera_intrinsics(self, render_data, intrinsics, parameters):
        """Apply per-environment pinhole calibration to the next captured frame."""
        render_data.intrinsics = parameters.numpy().copy()
        self._dirty = True

    def render(self, render_data):
        """Capture the sensor as part of its synchronized rig."""
        self.render_batch([render_data])

    def render_batch(self, render_data):
        """Capture the requested cameras at the current PhysX state."""
        if not render_data:
            return
        if self._dirty:
            self._load_scene()
        # Lazy Isaac Lab observations request each eye individually. Submit the rig
        # once per physics state. A second request for the same eye starts a fresh
        # capture, including explicit same-pose render warmups during replay.
        requested = {camera.render_scope_name for camera in render_data}
        timestamp = self._provider.backend.transforms_timestamp
        if self._timestamp != timestamp or not requested.issubset(self._pending):
            if not self._provider.get_transforms(self._matrices, scales=self._scales):
                raise RuntimeError("PhysX did not publish rigid transforms for the task cameras.")
            torch.cuda.current_stream(self._gpu).synchronize()
            info = self._request("render", list(self.cameras), self._matrices.matrices.numpy())
            for name, camera in self.cameras.items():
                camera.info = info.get(name, {})
            self._timestamp = timestamp
            self._pending = set(self.cameras)
        self._pending.difference_update(requested)

    def read_output(self, render_data, camera_data):
        """Copy the completed frame and semantic labels into the sensor."""
        for name, tensor in render_data.shared.items():
            render_data.outputs[name].torch.copy_(tensor)
        if render_data.info:
            camera_data.info.update(render_data.info)

    def cleanup(self, render_data):
        """Remove a sensor when Isaac Lab invalidates its render data."""
        if render_data is not None:
            camera = self.cameras.pop(render_data.render_scope_name, None)
            if camera is not None:
                camera.view.close()
            self._dirty = True

    def close(self):
        """Release the native worker, USD listener and exported scene files."""
        if self._notice is not None:
            self._notice.Revoke()
            self._notice = None
        if self._connection is not None:
            self._connection.close()
            self._connection = None
        if self._process is not None:
            try:
                self._process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            self._process = None
        if self._files is not None:
            self._files.cleanup()
            self._files = None
        for camera in self.cameras.values():
            camera.view.close()
        self.cameras.clear()
