"""Map JoyLo hardware input to the simulator's joint and recording APIs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from simscale_teleop import JOYLO_CONTROLS, ProgressPoller, TeleopFeedback

if TYPE_CHECKING:
    from joylo.agents import YAMGelloAgent, JoyConAgent
    from joylo.follower_client import BimanualFollowerClient


class JoyLoTeleopController:
    """Control simulation using Dynamixel leader joints and JoyCon buttons.

    Args:
        arm_agent (YAMGelloAgent): Calibrated bimanual joint reader.
        joycon_agent (JoyConAgent): Gripper and button reader.
        follower (BimanualFollowerClient): Simulator RPC client.
        enable_recording (bool): Whether recording buttons are enabled.
        control_frequency (float): Target leader polling rate in Hz.
    """

    def __init__(self, arm_agent: YAMGelloAgent, joycon_agent: JoyConAgent,
                 follower: BimanualFollowerClient, enable_recording: bool = False,
                 control_frequency: float = 100.0):
        self.arm_agent = arm_agent
        self.joycon_agent = joycon_agent
        self.follower = follower
        self.enable_recording = enable_recording
        self.control_dt = 1.0 / control_frequency
        self.recording_active = False
        self.x_button_action = "start"
        self.sync_required = True
        self.prev_button_states = {}
        self.exit_requested = False
        self.feedback = TeleopFeedback(JOYLO_CONTROLS)
        self.progress = ProgressPoller(follower.request_task_info, self.feedback)

    def run_teleoperation_step(self):
        """Send the current joint targets and display any available task progress."""
        self.progress.tick()
        if self.feedback.complete:
            self.exit_requested = True
            return
        if self.sync_required:
            self.sync_required = False
            self.feedback.ready()
            return
        joints = self.arm_agent.get_joints()
        left_gripper, right_gripper = self.joycon_agent.get_gripper_commands()
        self.follower.command_bimanual_joint_pos(
            np.r_[joints[:6], left_gripper, joints[6:12], right_gripper]
        )

    def handle_button_presses(self):
        """Process recording buttons once per press, respecting JoyCon cooldowns."""
        self.joycon_agent.update_button_cooldowns()
        states = self.joycon_agent.get_button_states()
        for button, pressed in states.items():
            if button not in ("x", "home"):
                continue
            if pressed and not self.prev_button_states.get(button, False):
                if self.joycon_agent.is_button_ready(button):
                    self._handle_button_press(button)
                    self.joycon_agent.set_button_cooldown(button)
        self.prev_button_states = states.copy()

    def _handle_button_press(self, button_name: str):
        """Dispatch a recording action from the device's button mapping."""
        if not self.enable_recording:
            return
        if button_name == "x":
            self._handle_x_button()
        elif button_name == "home":
            self._handle_home_button()

    def _handle_x_button(self):
        """Toggle recording, updating local state only after server confirmation."""
        if self.x_button_action == "start":
            if self.follower.start_recording():
                self.recording_active = True
                self.x_button_action = "save"
                self.progress.invalidate()
                self.feedback.started()
            else:
                self.feedback.warning("Failed to start recording")
        elif self.follower.save_trajectory():
            self.recording_active = False
            self.x_button_action = "start"
            self.joycon_agent.reset_grippers()
            self.progress.invalidate()
            self.feedback.finished(saved=True)
        else:
            self.feedback.warning("Failed to save trajectory")

    def _handle_home_button(self):
        """Discard the attempt and reset the task without advancing its pose schedule."""
        task_info = self.follower.reset_task()
        self.joycon_agent.reset_grippers()
        self.recording_active = False
        self.x_button_action = "start"
        self.progress.invalidate()
        self.feedback.finished(saved=False)
        self.feedback.update(task_info)
        self.exit_requested = self.feedback.complete

    def cleanup(self):
        """Close the simulator recorder and report the end of teleoperation."""
        if self.enable_recording:
            self.follower.close_data_collector()
        print("[INFO] JoyLo controller cleanup complete")
