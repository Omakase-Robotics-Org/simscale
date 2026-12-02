"""Camera options shared by simulation sessions and environment factories.

Renderer imports are deferred until a scene requests its camera configuration.
"""

from argparse import SUPPRESS, ArgumentParser, Namespace
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .profiles import OVRTX_PROFILES

if TYPE_CHECKING:
    from isaaclab.renderers.renderer_cfg import RendererCfg

CAMERA_RENDERERS = ("ovrtx", "newton_warp", "newton_optix", "isaac_rtx")
RENDER_PROFILES = tuple(OVRTX_PROFILES)
OVRTX_PRODUCT_LAYOUTS = ("auto", "combined", "separate")
OVRTX_ANTIALIASING_MODES = ("Off", "FXAA", "TAA", "DLSS", "DLAA")


@dataclass(frozen=True)
class CameraSettings:
    """Defaults inherited by cameras created within one simulation session.

    Explicit environment arguments override these values. Profiles control camera
    appearance only; task physics and controller settings are configured separately.
    """

    camera_renderer: str = "ovrtx"
    render_profile: str = "balanced"
    ovrtx_product_layout: str = "auto"
    ovrtx_antialiasing: str | None = None

    def __post_init__(self) -> None:
        choices = {
            "camera_renderer": CAMERA_RENDERERS,
            "render_profile": RENDER_PROFILES,
            "ovrtx_product_layout": OVRTX_PRODUCT_LAYOUTS,
            "ovrtx_antialiasing": (None, *OVRTX_ANTIALIASING_MODES),
        }
        for name, allowed in choices.items():
            value = getattr(self, name)
            if value not in allowed:
                raise ValueError(f"Invalid {name}: {value!r}. Choose from {tuple(allowed)}.")

    def make_renderer_cfg(self, antialiasing: str | None = None) -> "RendererCfg":
        """Build the renderer configuration for an Isaac Lab camera sensor.

        OVRTX and Newton use the selected image profile. Isaac RTX uses its Kit
        settings. An explicit antialiasing mode applies to OVRTX and Isaac RTX.
        """
        if self.camera_renderer == "ovrtx":
            from .config import PhysxOvrtxCfg

            return PhysxOvrtxCfg(
                profile=self.render_profile,
                product_layout=self.ovrtx_product_layout,
                antialiasing=self.ovrtx_antialiasing if antialiasing is None else antialiasing,
            )
        if self.camera_renderer == "isaac_rtx":
            from isaaclab_physx.renderers import IsaacRtxRendererCfg

            cfg = IsaacRtxRendererCfg()
            if antialiasing is not None:
                cfg.global_settings.antialiasing_mode = antialiasing
            return cfg

        from .newton_config import NewtonCameraCfg

        return NewtonCameraCfg(renderer_type=self.camera_renderer, profile=self.render_profile)

    @classmethod
    def from_namespace(cls, args: Namespace) -> "CameraSettings":
        """Resolve camera arguments against the current session's defaults."""
        defaults = get_camera_settings()
        renderer = getattr(args, "camera_renderer", defaults.camera_renderer)
        profile = getattr(args, "render_profile", None)
        if profile is None:
            if renderer == "ovrtx":
                profile = getattr(args, "ovrtx_profile", None)
            elif renderer in ("newton_warp", "newton_optix"):
                profile = getattr(args, "newton_profile", None)
        return cls(
            camera_renderer=renderer,
            render_profile=defaults.render_profile if profile is None else profile,
            ovrtx_product_layout=getattr(args, "ovrtx_product_layout", defaults.ovrtx_product_layout),
            ovrtx_antialiasing=getattr(args, "ovrtx_antialiasing", defaults.ovrtx_antialiasing),
        )


_camera_settings = ContextVar("simscale_camera_settings", default=CameraSettings())


def get_camera_settings() -> CameraSettings:
    """Return the immutable defaults for the current simulation context."""
    return _camera_settings.get()


@contextmanager
def use_camera_settings(settings: CameraSettings) -> Iterator[CameraSettings]:
    """Apply camera defaults until the session exits, including failed startup."""
    token = _camera_settings.set(settings)
    try:
        yield settings
    finally:
        _camera_settings.reset(token)


def add_camera_resolution_args(parser: ArgumentParser) -> None:
    """Allow individual overrides of the task's render and recording resolution."""
    group = parser.add_argument_group("camera resolution")
    group.add_argument(
        "--camera_width", type=int, help="Override the task's sensor width in pixels (global default 320)."
    )
    group.add_argument(
        "--camera_height", type=int, help="Override the task's sensor height in pixels (global default 240)."
    )
    group.add_argument(
        "--image_downsample_factor",
        type=int,
        help="Divide each recorded image dimension by this factor (global default 1, native resolution).",
    )


def add_camera_args(parser: ArgumentParser) -> None:
    """Add renderer selection and appearance options to a simulation command."""
    defaults = get_camera_settings()
    group = parser.add_argument_group("camera rendering")
    group.add_argument(
        "--camera_renderer",
        choices=CAMERA_RENDERERS,
        default=defaults.camera_renderer,
        help="Camera observation backend (default: ovrtx). Newton cameras require the optional runtime.",
    )
    group.add_argument(
        "--render_profile",
        choices=RENDER_PROFILES,
        help="Image profile for OVRTX and Newton cameras (default: balanced).",
    )
    # Keep existing commands with separate backend settings working.
    group.add_argument(
        "--ovrtx_profile",
        choices=RENDER_PROFILES,
        help=SUPPRESS,
    )
    group.add_argument(
        "--ovrtx_product_layout",
        choices=OVRTX_PRODUCT_LAYOUTS,
        default=defaults.ovrtx_product_layout,
        help="Camera batching; auto and combined batch compatible sensors, otherwise use separate products.",
    )
    group.add_argument(
        "--ovrtx_antialiasing",
        choices=OVRTX_ANTIALIASING_MODES,
        default=defaults.ovrtx_antialiasing,
        help="Optional antialiasing override; omit to use the OVRTX default.",
    )
    group.add_argument(
        "--newton_profile",
        choices=RENDER_PROFILES,
        help=SUPPRESS,
    )
