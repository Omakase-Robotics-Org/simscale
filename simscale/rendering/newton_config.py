"""Camera settings for Newton rendering with the task's existing physics."""

from isaaclab.utils import configclass
from isaaclab_newton.physics import NewtonBackendCfg
from isaaclab_newton.renderers import NewtonWarpRendererCfg

from .settings import RENDER_PROFILES


@configclass
class NewtonCameraCfg(NewtonWarpRendererCfg):
    """Select the ray tracer independently of the task physics backend."""

    class_type: str = "simscale.rendering.newton:NewtonCameraRenderer"
    colorize_semantic_segmentation: bool = False
    depth_clipping_behavior: str = "none"
    """Use infinite background depth by default, matching the task background-mask contract."""
    profile: str = "balanced"
    tile_rendering_width: int = 16
    tile_rendering_height: int = 16
    kernel_block_dim: int = 128
    samples_per_pixel: int | None = None
    """Pinhole samples per pixel; defaults to one for balanced and two for quality."""

    def __post_init__(self):
        """Validate the visual target before constructing the renderer."""
        if self.profile not in RENDER_PROFILES:
            raise ValueError("Newton profile must be 'original', 'balanced' or 'quality'.")
        if self.samples_per_pixel is None:
            self.samples_per_pixel = 2 if self.profile == "quality" else 1
        if self.samples_per_pixel not in (1, 2, 4):
            raise ValueError("Newton samples_per_pixel must be 1, 2 or 4.")

    def supported_output_types(self):
        """Expose the RGB, depth and integer semantic layouts used by task cameras."""
        return {
            name: spec
            for name, spec in super().supported_output_types().items()
            if name in ("rgb", "rgba", "depth", "distance_to_image_plane", "semantic_segmentation")
        }


@configclass
class NewtonCameraBackendCfg(NewtonBackendCfg):
    """Own a render-only Newton model without constructing a Newton solver."""

    class_type: str = "simscale.rendering.newton:NewtonCameraBackend"
