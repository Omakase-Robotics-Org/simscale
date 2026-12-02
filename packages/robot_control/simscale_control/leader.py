"""Drive a simulated bimanual YAM from two i2rt teaching handles over RPC."""

from contextlib import ExitStack
from dataclasses import dataclass
import time

import numpy as np
from simscale_teleop import YAM_CONTROLS, ProgressPoller, TeleopFeedback

from .robot import check_health, connect_arm


@dataclass(frozen=True)
class LeaderReading:
    """One arm's joint angles in radians, handle opening (0 closed to 1 open), and top/bottom buttons."""

    joints: np.ndarray
    opening: float
    buttons: tuple[bool, bool]


def read_leader(robot) -> LeaderReading:
    """Read joint and handle feedback through the public i2rt encoder API."""
    check_health(robot)
    q = np.asarray(robot.get_observations()["joint_pos"]).copy()
    encoders = robot.motor_chain.get_same_bus_device_states()
    if not encoders:
        raise RuntimeError("Teaching-handle encoder has no feedback")
    opening = 1.0 - float(encoders[0].position)
    buttons = np.asarray(encoders[0].io_inputs, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all() or not np.isfinite(opening):
        raise RuntimeError("Invalid leader feedback")
    if buttons.shape != (2,) or not np.isin(buttons, (0, 1)).all():
        raise RuntimeError("Expected two valid teaching-handle button states")
    return LeaderReading(q, float(np.clip(opening, 0, 1)), tuple(bool(value) for value in buttons))


def map_leader(q, opening, offset, closed, opened) -> np.ndarray:
    """Return six joint targets in radians and one finger target in meters for a single arm."""
    return np.r_[np.asarray(q) + offset, closed + opening * (opened - closed)]


class LeaderSession:
    """Map four handle buttons to simulator synchronization and recording.

    Sync computes a joint offset for each arm so following begins at its
    current simulated joint angles. Each gripper tracks its handle opening
    directly. Saving or discarding pauses following until the next sync.

    Args:
        client: Portal client connected to the simulation follower.
        grippers: Closed and open finger positions in meters, keyed by arm.
    """

    _actions = {("left", 0): "sync", ("left", 1): "discard",
                ("right", 0): "record", ("right", 1): "save"}

    def __init__(self, client, grippers):
        self.client = client
        self.grippers = grippers
        self.following = False
        self.recording = bool(client.is_recording().result(timeout=5))
        self.feedback = TeleopFeedback(YAM_CONTROLS)
        self.feedback.recording = self.recording
        self.progress = ProgressPoller(client.get_task_info, self.feedback)
        self._previous = None
        self._offsets = {}
        self._target = None
        self._pending_motion = None
        self._motion_deadline = 0.0

    def _handle(self, action, readings):
        """Apply one button press without restarting an active recording."""
        if action == "sync":
            if self.recording:
                self.feedback.warning("Save or discard the recording before synchronizing.")
                return
            target = np.asarray(self.client.get_joint_pos().result(timeout=2), dtype=float)
            if target.shape != (14,) or not np.isfinite(target).all():
                raise RuntimeError("Expected 14 finite simulator joint positions")
            self._target = target.copy()
            for side, start in (("left", 0), ("right", 7)):
                self._offsets[side] = target[start:start + 6] - readings[side].joints
            self.following = True
            self.feedback.following()
        elif action == "record":
            if self.recording:
                self.feedback.warning("Recording is already in progress.")
            elif not self.following:
                self.feedback.ready(synchronized=False)
            elif self.client.start_recording().result(timeout=15):
                self.recording = True
                self.progress.invalidate()
                self.feedback.started()
            else:
                self.feedback.warning("Recording did not start; check the simulator's recorder.")
        elif action == "save":
            if not self.recording:
                self.feedback.warning("No recording to save.")
            elif self.client.save_trajectory().result(timeout=15):
                self.recording = self.following = False
                self.progress.invalidate()
                self.feedback.finished(saved=True)
                self._report_collection_progress(self.client.get_task_info().result(timeout=5))
            else:
                self.feedback.warning("Recording was not saved; check the simulator and retry.")
        elif action == "discard":
            task_info = self.client.reset_task().result(timeout=15)
            self.recording = self.following = False
            self.progress.invalidate()
            self.feedback.finished(saved=False)
            self._report_collection_progress(task_info)

    def _report_collection_progress(self, task_info):
        """Prompt for synchronization only when another demonstration is needed."""
        self.feedback.update(task_info)
        if not self.feedback.complete:
            self.feedback.ready(synchronized=False)

    def step(self, readings: dict[str, LeaderReading]) -> None:
        """Process one reading per arm and send the newest target while following.

        Release all buttons to arm the controls at startup. A single rising
        edge triggers a command. Multiple rising edges in one poll are ignored.
        """
        self.progress.tick()
        if self.feedback.complete:
            return
        buttons = {key: readings[key[0]].buttons[key[1]] for key in self._actions}
        if self._previous is None:
            if not any(buttons.values()):
                self._previous = buttons
            return
        pressed = [self._actions[key] for key, down in buttons.items()
                   if down and not self._previous[key]]
        self._previous = buttons
        # A motion reply confirms receipt. While a target is pending, keep
        # sampling the handles. Button commands wait for the reply so an older
        # target cannot arrive after a save or discard resets the arms.
        if self._pending_motion is not None:
            remaining = self._motion_deadline - time.monotonic()
            if self._pending_motion.done() or len(pressed) == 1 or remaining <= 0:
                self._pending_motion.result(timeout=max(0.0, remaining))
                self._pending_motion = None
        if len(pressed) == 1:
            self._handle(pressed[0], readings)
        elif pressed:
            self.feedback.warning("Press one control button at a time.")
        if self.following and self._pending_motion is None:
            for side, start in (("left", 0), ("right", 7)):
                reading = readings[side]
                self._target[start:start + 7] = map_leader(
                    reading.joints, reading.opening, self._offsets[side], *self.grippers[side]
                )
            self._pending_motion = self.client.command_bimanual_joint_pos(self._target.copy())
            self._motion_deadline = time.monotonic() + 2.0


def run_leader(args) -> None:
    """Stream two gravity-supported leaders with their four handle buttons."""
    if not args.execute:
        print("Preview: no CAN buses opened. Add --execute to enable the specified leaders.")
        return
    if not args.left_channel or not args.right_channel:
        raise ValueError("Specify both --left-channel and --right-channel for the four handle buttons")
    if args.left_channel == args.right_channel:
        raise ValueError("Each leader must use a distinct CAN channel")
    if not np.isfinite(args.hz) or args.hz <= 0:
        raise ValueError("--hz must be positive")
    import portal

    print(f"[TELEOP] Connecting to simulator at {args.address}.")
    client = portal.Client(args.address)
    try:
        if client.num_dofs().result(timeout=5) != 14:
            raise ValueError("Expected a 14-DOF bimanual simulator")
        grippers = client.get_gripper_limits().result(timeout=5)
        with ExitStack() as stack:
            leaders = {}
            print(f"[TELEOP] Connecting YAM leaders on {args.left_channel} and {args.right_channel}.")
            for side in ("left", "right"):
                channel = getattr(args, f"{side}_channel")
                leaders[side] = stack.enter_context(connect_arm(channel, leader=True))
            time.sleep(0.1)
            session = LeaderSession(client, grippers)
            session.feedback.show_controls()
            print("[CONTROLS] Grippers: squeeze the handles to close; release to open.")
            print("[CONTROLS] Release all buttons before the first sync.")
            print("[TELEOP] Support the leaders when collection ends; their motors will turn off.")
            while not session.feedback.complete:
                started = time.monotonic()
                readings = {side: read_leader(robot) for side, robot in leaders.items()}
                session.step(readings)
                time.sleep(max(0, 1 / args.hz - (time.monotonic() - started)))
    finally:
        client.close()
        print("[TELEOP] Stopped.")
