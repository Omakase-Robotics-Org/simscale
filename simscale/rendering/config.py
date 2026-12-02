"""Isaac Lab output contract for the OVRTX cameras used by SimScale."""

from isaaclab.renderers.renderer_cfg import RendererCfg
from isaaclab.utils import configclass
from isaaclab_ov.renderers import OVRTXRendererCfg

from .profiles import OVRTX_PROFILES
from .settings import OVRTX_ANTIALIASING_MODES, OVRTX_PRODUCT_LAYOUTS


@configclass
class PhysxOvrtxCfg(RendererCfg):
    """Render PhysX task observations in a separate native OVRTX runtime."""

    class_type: str = "simscale.rendering.ovrtx:PhysxOvrtxRenderer"
    renderer_type: str = "ovrtx"
    colorize_semantic_segmentation: bool = False
    profile: str = "balanced"
    antialiasing: str | None = None
    product_layout: str = "auto"

    def __post_init__(self):
        """Validate the image settings before allocating native camera resources."""
        if self.colorize_semantic_segmentation:
            raise ValueError("SimScale background masks require integer semantic IDs.")
        if self.antialiasing not in (None, *OVRTX_ANTIALIASING_MODES):
            raise ValueError(f"Unsupported camera antialiasing mode: {self.antialiasing!r}")
        if self.profile not in OVRTX_PROFILES:
            raise ValueError(f"Unknown OVRTX profile {self.profile!r}. Choose from {tuple(OVRTX_PROFILES)}.")
        if self.product_layout not in OVRTX_PRODUCT_LAYOUTS:
            raise ValueError("OVRTX product_layout must be 'auto', 'combined' or 'separate'.")

    def supported_output_types(self):
        """Return the RGB, depth and semantic image layouts exposed by task cameras."""
        layouts = OVRTXRendererCfg(colorize_semantic_segmentation=False).supported_output_types()
        return {
            k: v
            for k, v in layouts.items()
            if k in ("rgb", "rgba", "depth", "distance_to_image_plane", "semantic_segmentation")
        }
