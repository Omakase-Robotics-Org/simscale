r"""Drive the simulated YAM arms with a calibrated JoyLo leader.

Start the simulation follower first. With recording enabled, X starts or
saves a demonstration and HOME discards the current attempt and resets the task.

    uv run --project packages/joylo --locked packages/joylo/scripts/launch_joylo.py \
        --joylo_port /dev/ttyUSB0 \
        --joint_config packages/joylo/configs/joint_config_yam_gello.yaml \
        --enable_recording
"""

import argparse
import sys
import time
from pathlib import Path

from joylo.agents import YAMGelloAgent, JoyConAgent
from joylo.follower_client import DEFAULT_PORT, BimanualFollowerClient
from joylo.teleop_controller import JoyLoTeleopController
from joylo.terminal_ui import print_controls


def main():
    """Initialize JoyLo hardware, connect to the follower, and run the teleoperation loop."""
    parser = argparse.ArgumentParser(description="JoyLo Teleoperation for YAM Bimanual Setup")

    # JoyLo hardware configuration
    parser.add_argument("--joylo_port", type=str, required=True,
                        help="Serial port for JoyLo connection (e.g., /dev/ttyUSB0)")
    parser.add_argument("--joint_config", type=str, required=True,
                        help="Path to joint configuration YAML file")

    # Follower connection configuration
    parser.add_argument("--server_host", type=str, default="127.0.0.1",
                        help="Host address for follower RPC server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help="Port for bimanual follower RPC server")

    # Control configuration
    parser.add_argument("--control_frequency", type=float, default=100.0,
                        help="Target JoyLo polling rate in Hz (default: %(default)s)")
    parser.add_argument("--enable_recording", action="store_true", default=False,
                        help="Enable trajectory recording")

    args = parser.parse_args()

    joint_config_path = Path(args.joint_config)
    if not joint_config_path.exists():
        print(f"[ERROR] Joint config file not found: {args.joint_config}")
        print(f"[INFO] Please run the JoyLo calibration script first to generate this file")
        sys.exit(1)

    arm_agent = YAMGelloAgent(
        port=args.joylo_port,
        joint_config_file=args.joint_config,
        num_motors=12,  # 6 per arm
    )

    joycon_agent = JoyConAgent()

    arm_agent.start()

    follower = BimanualFollowerClient(host=args.server_host, port=args.port)
    dofs = follower.num_dofs()
    if dofs != 14:
        raise ValueError("Expected a 14-DOF bimanual simulator")

    controller = JoyLoTeleopController(
        arm_agent=arm_agent,
        joycon_agent=joycon_agent,
        follower=follower,
        enable_recording=args.enable_recording,
        control_frequency=args.control_frequency,
    )

    print_controls()

    try:
        while not controller.exit_requested:
            tick_start = time.monotonic()
            controller.handle_button_presses()
            controller.run_teleoperation_step()

            remaining = controller.control_dt - (time.monotonic() - tick_start)
            if remaining > 0:
                time.sleep(remaining)

    except KeyboardInterrupt:
        pass

    finally:
        controller.cleanup()


if __name__ == "__main__":
    main()
