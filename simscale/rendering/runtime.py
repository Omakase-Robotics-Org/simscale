"""Compatibility checks for optional camera dependencies after Kit startup."""

NEWTON_RUNTIME_HELP = (
    "Newton cameras need the optional runtime. See 'Camera backends and optional Newton runtime' "
    "in the README for the uv setup command."
)


def prepare_newton_runtime(renderer: str) -> None:
    """Prepare the pinned Newton runtime without importing renderer implementations.

    Call after Kit has loaded USD. Importing Newton before Kit can load conflicting
    native USD libraries. Isaac Lab 3.0 also imports a removed actuator alias when
    the optional Newton environment is active, even for PhysX tasks.

    Args:
        renderer (str): Selected camera backend.

    Raises:
        RuntimeError: If a selected Newton camera dependency is unavailable.
    """
    try:
        import newton
        import newton.actuators as actuators
    except ImportError as exc:
        if renderer in ("newton_warp", "newton_optix"):
            raise RuntimeError(NEWTON_RUNTIME_HELP) from exc
        return

    if not hasattr(actuators, "Clamping") and hasattr(actuators, "ClampingBase"):
        actuators.Clamping = actuators.ClampingBase
    if renderer not in ("newton_warp", "newton_optix"):
        return
    if not hasattr(newton.sensors, "SensorCamera"):
        raise RuntimeError(NEWTON_RUNTIME_HELP)
    if renderer == "newton_optix":
        try:
            import warp_optix  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Newton OptiX requires warp-optix, pyoptix, and an NVIDIA R590 or newer driver. "
                f"{NEWTON_RUNTIME_HELP}"
            ) from exc
