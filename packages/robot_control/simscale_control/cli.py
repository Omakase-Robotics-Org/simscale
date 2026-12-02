"""Minimal tools for YAM dynamics alignment and teleoperation in simulation."""

import argparse
import json
import sys

from .config import RobotConfig
from .terminal import show_config


def _configuration_args(parser, *, suppress_defaults=False):
    default = argparse.SUPPRESS if suppress_defaults else None
    parser.add_argument("--config", default=default,
                        help="Controller JSON; falls back to SIMSCALE_ROBOT_CONFIG, then bundled yam.json")
    parser.add_argument("--mjcf", default=default, help="Override the follower dynamics model")


def _recording_args(parser):
    """Add options for recording sinusoidal motion on one arm."""
    parser.add_argument("--channel", help="Verified CAN interface for this arm")
    parser.add_argument("--side", choices=("left", "right"), help="Arm label stored with the recording")
    parser.add_argument("--execute", action="store_true", help="Connect to CAN and enable motors after the countdown; first Enter moves to the raised pose, second Enter starts recording")
    parser.add_argument("--duration", type=float, default=12.0, help="Recording duration in seconds")
    parser.add_argument("--hz", type=float, default=100, help="Recording sample rate in Hz")
    parser.add_argument("--max-error", type=float, default=0.3, help="Abort above this tracking error (rad)")
    parser.add_argument("--countdown", type=int, default=3, help="Preparation time before opening CAN and enabling motors (seconds)")
    parser.add_argument("--output", required=True, help="New NPZ file; a readable .summary.json is also written")
    parser.add_argument("--center", type=float, nargs=6,
                        default=[0.0, 1.0471975512, 1.0471975512, 0.0, 0.0, 0.0],
                        help="Raised pose to move to before recording (six joint angles in radians)")
    parser.add_argument("--raise-duration", type=float, default=4.0,
                        help="Seconds to move from the current pose to the raised pose")
    parser.add_argument("--amplitude", type=float, default=0.15)
    parser.add_argument("--start-hz", type=float, default=0.3)
    parser.add_argument("--end-hz", type=float, default=2.0)
    parser.add_argument("--ramp", type=float, default=1.0)
    parser.add_argument("--max-velocity", type=float, default=2.0)
    parser.add_argument("--joints", type=int, nargs="+", choices=range(1, 7), default=list(range(1, 7)))


def build_parser() -> argparse.ArgumentParser:
    """Build a CLI without importing CAN drivers or simulator dependencies."""
    parser = argparse.ArgumentParser(description=__doc__)
    _configuration_args(parser)
    parser.add_argument("--debug", action="store_true", help="Show a traceback on errors")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Display controller settings and payload model")
    inspect.add_argument("--json", action="store_true", help="Print machine-readable model metadata")
    leader = commands.add_parser("leader", help="Drive simulation with teaching handles and their four buttons")
    leader.add_argument("--address", default="localhost:11333",
                        help="Simulation follower host and port (default: %(default)s)")
    leader.add_argument("--left-channel", help="Left teaching-handle CAN channel; required with --execute")
    leader.add_argument("--right-channel", help="Right teaching-handle CAN channel; required with --execute")
    leader.add_argument("--hz", type=float, default=50,
                        help="Target polling rate for both teaching handles in Hz (default: %(default)s)")
    leader.add_argument("--execute", action="store_true", help="Enable physical leader motors")
    gravity = commands.add_parser("gravity-comp", help="Check gravity compensation with arm kp=kd=0")
    gravity.add_argument("--channel", help="Verified CAN interface for this arm")
    gravity.add_argument("--execute", action="store_true", help="Enable gravity compensation until Ctrl-C")
    _recording_args(commands.add_parser("record-sinusoid", help="Record sinusoidal motion for simulation gain fitting"))
    for name, command in commands.choices.items():
        # Follower configuration applies to gravity checks and motion recording.
        if name != "leader":
            _configuration_args(command, suppress_defaults=True)
    return parser


def dispatch(args) -> None:
    """Run a hardware-free preview or an explicit hardware operation."""
    if args.command == "leader":
        if args.config or args.mjcf:
            raise ValueError("Leader teleoperation uses the i2rt teaching-handle model; omit follower --config and --mjcf")
        from .leader import run_leader

        run_leader(args)
        return
    config = RobotConfig.load(args.config, args.mjcf)
    if args.command == "inspect":
        from .robot import dynamics

        model = dynamics(config.mjcf)
        if args.json:
            print(json.dumps(dict(**config.metadata(), arm_joint_limits=model.joint_limits[:6].tolist()), indent=2))
        else:
            show_config(config)
            print(f"Model loaded successfully. i2rt revision: {config.metadata()['i2rt_revision'][:7]}")
    elif args.command == "gravity-comp":
        from .gravity import run_gravity_comp

        run_gravity_comp(args, config)
    else:
        from .recording import record

        record(args, config)


def main() -> None:
    """Render expected user errors concisely while retaining an opt-in debug trace."""
    args = build_parser().parse_args()
    try:
        dispatch(args)
    except KeyboardInterrupt:
        if args.command != "leader":
            print("\nStopped by operator.", file=sys.stderr)
        raise SystemExit(130) from None
    except (ValueError, OSError, RuntimeError) as error:
        if args.debug:
            raise
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(2) from None
