"""Start the Isaac Sim PhysX runtime used by SimScale tasks and their cameras."""

import sys
from argparse import ArgumentParser, Namespace
from contextlib import ExitStack

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_physx.physics import PhysxCfg

from simscale.rendering import CameraSettings, add_camera_args, use_camera_settings


def add_simulation_args(parser: ArgumentParser) -> None:
    """Add device, viewport and offscreen camera options to a command-line parser."""
    parser.add_argument("--headless", action="store_true", help="Run without a Kit viewport.")
    parser.add_argument("--enable_cameras", action="store_true", help="Enable offscreen camera capture.")
    add_camera_args(parser)
    add_launcher_args(parser)


# USD schemas register when Kit starts, so the lens schema extension cannot be enabled
# later, when a camera with OpenCV lens distortion is spawned.
LENS_SCHEMA_EXTENSION = "omni.usd.schema.omni_lens_distortion"


def _with_lens_schema(kit_args: str) -> str:
    """Kit arguments with the OpenCV lens schema extension enabled."""
    if LENS_SCHEMA_EXTENSION in kit_args.split():
        return kit_args
    return f"{kit_args} --enable {LENS_SCHEMA_EXTENSION}".strip()


class _SimulationSession:
    """Own the runtime context for one command-line or policy session."""

    def __init__(self, args: Namespace):
        with ExitStack() as startup:
            settings = startup.enter_context(use_camera_settings(CameraSettings.from_namespace(args)))
            kit_args = Namespace(**vars(args))
            kit_args.kit_args = _with_lens_schema(getattr(kit_args, "kit_args", "") or "")
            if settings.camera_renderer != "isaac_rtx":
                kit_args.enable_cameras = False
            startup.enter_context(launch_simulation(PhysxCfg(), kit_args))
            from simscale.rendering.runtime import prepare_newton_runtime

            prepare_newton_runtime(settings.camera_renderer)
            from omni.kit.app import get_app

            self._app = get_app()
            self._runtime = startup.pop_all()

    def is_running(self) -> bool:
        """Return whether Kit is still processing simulation events."""
        return self._app.is_running()

    def close(self, exit_code: int | None = None) -> None:
        """Shut down Kit and propagate a failed command's exit code to the shell."""
        if exit_code is None:
            error = sys.exception()
            exit_code = 130 if isinstance(error, KeyboardInterrupt) else int(error is not None)
        if exit_code:
            self._runtime.__exit__(SystemExit, SystemExit(exit_code), None)
        else:
            self._runtime.close()


def launch_app(args: Namespace) -> _SimulationSession:
    """Start PhysX before importing tasks and return a session to close after use.

    Camera settings depend on the assets recorded in each dataset. Pass
    --enable_cameras when the workflow will construct offscreen camera sensors.
    """
    if args.visualizer is None:
        args.visualizer = [] if args.headless else ["kit"]
    return _SimulationSession(args)
