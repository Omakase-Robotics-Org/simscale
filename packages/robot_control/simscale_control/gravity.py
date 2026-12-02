"""Run manual pose checks with gravity compensation and zero arm gains."""

from dataclasses import replace
import time

import numpy as np

from .robot import check_health, connect_arm
from .terminal import countdown


def run_gravity_comp(args, config) -> None:
    """Apply the configured gravity factors until interrupted by the operator.

    Args:
        args (argparse.Namespace): CAN channel and hardware execution selection.
        config (RobotConfig): Gravity factors and robot model loaded from JSON.
    """
    if args.execute and not args.channel:
        raise ValueError("Gravity compensation requires --channel")
    print(f"Configuration: {config.source}")
    print("Gravity factors (joint1..joint6): " + ", ".join(f"{value:g}" for value in config.gravity_compensation))
    print("Arm kp=kd=0. Move the arm to different poses and release gently to check for sagging or rising.")
    print("Support the arm before Ctrl-C. Stop, edit gravity_compensation in the JSON file, and rerun to adjust.")
    if not args.execute:
        print("Preview only. Add --execute to enable gravity compensation.")
        return
    countdown(3)
    # Install zero arm gains before i2rt starts its control loop.
    floating = replace(config, kp=np.zeros(6), kd=np.zeros(6))
    with connect_arm(args.channel, floating) as robot:
        print("Gravity compensation is active. Press Ctrl-C to stop.", flush=True)
        while True:
            check_health(robot)
            time.sleep(0.1)
