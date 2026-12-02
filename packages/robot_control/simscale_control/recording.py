"""Bounded hardware excitation with explicit timestamp and model provenance."""

import json
from pathlib import Path
import select
import sys
import time

import numpy as np

from .calibration import chirp, validate_trajectory
from .robot import check_health, connect_arm, dynamics
from .terminal import Progress, countdown, show_plan, show_recording, summarize_recording


def wait_for_enter(robot, prompt: str) -> None:
    """Wait for operator confirmation while monitoring the controller connection."""
    print(prompt, end="", flush=True)
    while True:
        check_health(robot)
        if select.select([sys.stdin], [], [], 0.1)[0]:
            if not sys.stdin.readline():
                raise RuntimeError("Terminal input closed; stopping motion")
            return


def move_to_center(robot, initial, center, args, limits) -> None:
    """Move to the recording pose at 50 Hz, holding the gripper opening.

    Args:
        robot: Connected i2rt robot.
        initial (np.ndarray): Six initial arm angles and normalized gripper opening.
        center (np.ndarray): Six target arm angles in radians.
        args (argparse.Namespace): Raise duration and motion limits.
        limits (np.ndarray): Arm joint limits of shape (6, 2).
    """
    if initial.shape != (7,) or not np.isfinite(initial).all():
        raise RuntimeError("Invalid initial joint feedback")
    steps = max(1, int(np.ceil(args.raise_duration * 50)))
    fractions = np.linspace(0, 1, steps + 1)
    path = initial[:6] + fractions[:, None] * (center - initial[:6])
    # An arm may start at a joint limit; the sinusoid itself uses a keep-out margin.
    validate_trajectory(path, limits, steps / args.raise_duration, args.max_velocity, margin=0)
    print("Current pose (deg): " + ", ".join(f"{angle:.1f}" for angle in np.degrees(initial[:6])))
    wait_for_enter(robot, "Clear the path to the raised pose. Press Enter to MOVE; Ctrl-C cancels: ")
    print(f"Moving to the raised pose over {args.raise_duration:g} s...", flush=True)
    start = deadline = time.monotonic()
    while True:
        time.sleep(max(0, deadline - time.monotonic()))
        now = time.monotonic()
        if now - deadline > 0.1:
            raise RuntimeError("Host loop missed its deadline while raising the arm")
        fraction = min(1.0, (now - start) / args.raise_duration)
        target = initial[:6] + fraction * (center - initial[:6])
        check_health(robot)
        measured = np.asarray(robot.get_joint_pos())[:6]
        if measured.shape != (6,) or not np.isfinite(measured).all():
            raise RuntimeError("Invalid joint feedback while raising the arm")
        if np.max(np.abs(measured - target)) > args.max_error:
            raise RuntimeError("Tracking error exceeds --max-error while raising the arm")
        robot.command_joint_pos(np.r_[target, initial[6]])
        if fraction == 1.0:
            break
        deadline += 0.02
    wait_for_enter(robot, "Check that the arm is raised and has room to move. Press Enter to RECORD: ")
    measured = np.asarray(robot.get_joint_pos())[:6]
    if measured.shape != (6,) or not np.isfinite(measured).all() or np.max(np.abs(measured - center)) > 0.05:
        raise RuntimeError("Arm has not reached the raised pose within 0.05 rad; stopping before recording")


def record(args, config) -> dict | None:
    """Raise the arm, then record sinusoidal motion after hardware opt-in.

    State is cached by i2rt; host read/dispatch timestamps do not measure motor
    acquisition or command application time. Partial recordings are labeled.
    """
    output = Path(args.output)
    summary_path = output.with_suffix(".summary.json")
    for path in (output, summary_path):
        if path.exists():
            raise FileExistsError(f"{path} already exists; choose a new output filename")
    model = dynamics(config.mjcf)
    duration = args.duration
    values = [duration, args.raise_duration, args.hz, args.max_error]
    if not np.isfinite(values).all() or min(values) <= 0:
        raise ValueError("Recording/raise duration, sample rate, and maximum tracking error must be positive")
    wait_seconds = getattr(args, "countdown", 3)
    if wait_seconds < 0:
        raise ValueError("Countdown must be nonnegative")
    kp, kd = config.kp, config.kd
    if args.hz < 10 * max(args.start_hz, args.end_hz):
        raise ValueError("Record at least ten samples per highest-frequency cycle")
    center = np.asarray(args.center, dtype=float)
    preview = chirp(np.linspace(0, duration, int(duration * args.hz) + 1),
                    center, args.amplitude, args.start_hz, args.end_hz,
                    duration, args.ramp, np.array(args.joints) - 1)
    validate_trajectory(preview, model.joint_limits[:6], args.hz, args.max_velocity)
    show_plan(args, config)
    if not args.execute:
        print("\nPreview passed. No motors connected and no recording written.")
        print("Add --execute with --channel and --side to run this procedure.")
        return
    if not args.channel or args.side is None:
        raise ValueError("Hardware recording requires --channel and --side")
    if not sys.stdin.isatty():
        raise ValueError("Hardware recording requires an interactive terminal for motion confirmation")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    gripper_limits = None
    complete = False
    error = None
    summary = None
    progress = Progress(duration)
    countdown(wait_seconds)
    try:
        with connect_arm(args.channel, config) as robot:
            gripper_limits = getattr(robot, "_gripper_limits", None)
            if gripper_limits is not None:
                gripper_limits = np.asarray(gripper_limits).tolist()
            initial = np.asarray(robot.get_joint_pos()).copy()
            robot.update_kp_kd(np.r_[kp, 20.0], np.r_[kd, 0.5])
            move_to_center(robot, initial, center, args, model.joint_limits[:6])
            print("Recording sinusoidal motion...", flush=True)
            start = time.monotonic()
            deadline = start
            while True:
                time.sleep(max(0, deadline - time.monotonic()))
                now = time.monotonic()
                if now - deadline > max(0.1, 3 / args.hz):
                    raise RuntimeError("Host recording loop missed its deadline; stopping excitation")
                elapsed = now - start
                if elapsed > duration:
                    break
                check_health(robot)
                read_start = time.monotonic() - start
                observation = robot.get_observations()
                q = np.asarray(observation["joint_pos"])[:6].copy()
                qd = np.asarray(observation["joint_vel"])[:6].copy()
                read_end = time.monotonic() - start
                if not np.isfinite(np.r_[q, qd]).all():
                    raise RuntimeError("Nonfinite hardware feedback")
                target = chirp([elapsed], center, args.amplitude, args.start_hz, args.end_hz,
                               duration, args.ramp, np.array(args.joints) - 1)[0]
                if np.max(np.abs(q - target)) > args.max_error:
                    raise RuntimeError("Measured displacement exceeds --max-error")
                dispatch = time.monotonic() - start
                robot.command_joint_pos(np.r_[target, initial[6]])
                dispatch_end = time.monotonic() - start
                g = model.compute_inverse_dynamics(q, np.zeros(6), np.zeros(6)).copy()
                rows.append((dispatch, q, qd, target, read_start, read_end, dispatch_end, g))
                progress.update(elapsed, len(rows), float(np.max(np.abs(q - target))))
                deadline += 1 / args.hz
            complete = True
    except BaseException as failure:
        error = "Interrupted by operator" if isinstance(failure, KeyboardInterrupt) else str(failure)
        raise
    finally:
        progress.close()
        if rows:
            columns = list(zip(*rows))
            data = dict(zip(("t", "q", "qd", "q_des", "t_read_start", "t_read_end", "t_dispatch_end", "model_gravity"),
                            (np.asarray(column) for column in columns)))
            metadata = config.metadata()
            data.update(kp=kp, kd=kd, gravity_compensation=config.gravity_compensation,
                        side=args.side, kind="chirp", center=center, complete=complete, settle_seconds=0.0,
                        mjcf_sha256=metadata["mjcf_sha256"], i2rt_revision=metadata["i2rt_revision"],
                        metadata_json=json.dumps(dict(configuration=metadata, arguments=vars(args), gripper_limits=gripper_limits,
                            timing="Host monotonic dispatch and cached-state receipt; acquisition/application times unknown.")))
            with output.open("xb") as stream:
                np.savez_compressed(stream, **data)
            summary = summarize_recording(data, output, error)
            summary["gripper_limits"] = gripper_limits
            with summary_path.open("x") as stream:
                json.dump(summary, stream, indent=2, allow_nan=False)
                stream.write("\n")
            show_recording(summary, summary_path)
    return summary
