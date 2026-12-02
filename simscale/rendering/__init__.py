"""Select task camera renderers independently of the physics backend.

Native renderer imports are deferred until camera construction. Importing this
package is safe before launching the simulation runtime.
"""

from dataclasses import replace

from .settings import (
    CameraSettings,
    add_camera_args,
    get_camera_settings,
    use_camera_settings,
)

__all__ = ["CameraSettings", "add_camera_args", "camera_config", "get_camera_settings", "use_camera_settings"]


def camera_config(
    name: str | None = None,
    antialiasing: str | None = None,
    *,
    render_profile: str | None = None,
    product_layout: str | None = None,
):
    """Build a renderer configuration with optional overrides of the session settings."""
    settings = get_camera_settings()
    return replace(
        settings,
        camera_renderer=settings.camera_renderer if name is None else name,
        render_profile=settings.render_profile if render_profile is None else render_profile,
        ovrtx_product_layout=settings.ovrtx_product_layout if product_layout is None else product_layout,
    ).make_renderer_cfg(antialiasing)
