"""MimicGen-compatible environment for the HangMugOnTree bimanual task.

Implements the required MimicGen API (get_robot_eef_pose, target_eef_pose_to_action,
action_to_target_eef_pose, actions_to_gripper_actions, get_object_poses,
get_subtask_term_signals) on top of HangMugOnTreeManager.  Subtask termination
signals are latched and sequentially gated across the explicit bimanual phases:
left_grasping -> mug_transported -> right_handover_motion_started ->
both_grasping -> left_released -> handover_done -> right_retreat_started ->
left_tree_motion_started -> right_motion_started -> mug_hung.
"""

import gymnasium as gym
import torch
from simscale.utils.physics_events import resolve_env_ids
from collections.abc import Sequence

import isaaclab.utils.math as PoseUtils

import simscale.utils.mimic_patches as mimic_utils
from simscale.envs.mimic.yam_mimic_env import YamMimicEnv

from simscale.envs.tasks.hang_mug_on_tree_manager import HangMugOnTreeManager
from simscale.envs.tasks.yam_bimanual_env import make_mimic_env
from simscale.robot.yam import ROBOT
from .hang_mug_on_tree_mimic_env_cfg import HangMugOnTreeMimicEnvCfg


MIMIC_TASK_ID = "HangMugOnTree-Mimic-v0"


def make_hang_mug_on_tree_mimic_env(**kwargs):
    """Build the mug Mimic task and align its tree-approach source offset."""
    cfg = kwargs.get("cfg")
    if cfg is not None:
        kwargs.pop("check_gripper_release_for_hang", None)
        kwargs["configure_prebuilt"] = cfg.configure_resolved_task_config
    return make_mimic_env(MIMIC_TASK_ID, HangMugOnTreeMimicEnvCfg, HangMugOnTreeMimicEnv, **kwargs)


class HangMugOnTreeMimicEnv(HangMugOnTreeManager, YamMimicEnv):
    """MimicGen-compatible environment for the HangMugOnTree task.

    Inherits task logic from HangMugOnTreeManager and the MimicGen interface
    from ManagerBasedRLMimicEnv.  All subtask termination signals are latched
    (once True, stay True until reset) and sequentially gated.
    """

    def __init__(self, cfg, **kwargs):
        """Initialize the bimanual mimic environment."""
        signals = cfg.task_settings("mimic_signals", required=(
            "right_handover_motion_started_window_frames", "right_handover_motion_started_delta_m",
            "right_retreat_started_window_frames", "right_retreat_started_delta_m",
            "left_tree_motion_started_window_frames", "left_tree_motion_started_delta_m",
            "right_motion_started_window_frames", "right_motion_started_delta_m",
            "post_hang_arm_away_delay",
        ))
        self._right_handover_window_frames = int(signals["right_handover_motion_started_window_frames"])
        self._right_handover_delta_m = float(signals["right_handover_motion_started_delta_m"])
        self._right_retreat_window_frames = int(signals["right_retreat_started_window_frames"])
        self._right_retreat_delta_m = float(signals["right_retreat_started_delta_m"])
        self._left_tree_window_frames = int(signals["left_tree_motion_started_window_frames"])
        self._left_tree_delta_m = float(signals["left_tree_motion_started_delta_m"])
        self._right_motion_window_frames = int(signals["right_motion_started_window_frames"])
        self._right_motion_delta_m = float(signals["right_motion_started_delta_m"])
        self._post_hang_arm_away_delay = int(signals["post_hang_arm_away_delay"])
        for name, value in signals.items():
            if name.endswith("window_frames") and (value < 2 or int(value) != value):
                raise ValueError(f"{name} must be an integer >= 2")
            if name.endswith("delta_m") and value <= 0:
                raise ValueError(f"{name} must be > 0")
        if self._post_hang_arm_away_delay < 0:
            raise ValueError("post_hang_arm_away_delay must be >= 0")
        mimic_utils.hold_sequential_constraint_at_zero()
        mimic_utils.enable_endpoint_only_subtasks()
        mimic_utils.enable_source_joint_subtasks()
        mimic_utils.enable_current_eef_interpolation_subtasks()
        mimic_utils.enable_nearest_higher_start_subtasks()
        # L0 is intentionally fixed/world-frame, but source demonstrations vary
        # with the mug pose. Select the episode-wide source by the current mug so
        # the subsequent mug-relative approach keeps the intended pose schedule.
        mimic_utils.select_first_subtask_by_object(
            anchor_object="mug",
            nn_k=1,
            pos_weight=1.0,
            rot_weight=3.0,
        )

        # Latch state tensors (None until after super().__init__ allocates num_envs).
        self._subtask_latch_left_grasping = None
        self._subtask_latch_mug_transported = None
        self._subtask_latch_right_handover_motion_started = None
        self._subtask_latch_both_grasping = None
        self._subtask_latch_left_released = None
        self._subtask_latch_handover_done = None
        self._subtask_latch_right_retreat_started = None
        self._subtask_latch_left_tree_motion_started = None
        self._subtask_latch_right_rest_gate_done = None
        self._subtask_latch_right_motion_started = None
        self._subtask_latch_left_tree_approach_gate_done = None
        self._subtask_latch_mug_hung = None
        self._subtask_latch_post_hang_arm_away_done = None
        self._subtask_latch_post_hang_gate_done = None
        self._steps_since_mug_hung = None

        # Each motion detector owns a rolling link_6 history and a gate-open latch.
        # Histories are seeded when the preceding phase first completes, preventing
        # motion from an earlier phase from leaking into a later signal.
        self._right_handover_xyz_history = None
        self._right_retreat_xyz_history = None
        self._left_tree_xyz_history = None
        self._right_tree_xyz_history = None
        self._right_tree_joint2_history = None
        self._right_handover_gate_was_open = None
        self._right_retreat_gate_was_open = None
        self._left_tree_gate_was_open = None
        self._right_tree_gate_was_open = None

        super().__init__(cfg, **kwargs)

        self._subtask_latch_left_grasping = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._subtask_latch_mug_transported = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._subtask_latch_right_handover_motion_started = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._subtask_latch_both_grasping = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._subtask_latch_left_released = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._subtask_latch_handover_done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._subtask_latch_right_retreat_started = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._subtask_latch_left_tree_motion_started = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._subtask_latch_right_rest_gate_done = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._subtask_latch_right_motion_started = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._subtask_latch_left_tree_approach_gate_done = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._subtask_latch_mug_hung = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._subtask_latch_post_hang_arm_away_done = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._subtask_latch_post_hang_gate_done = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._steps_since_mug_hung = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )

        self._right_handover_xyz_history = torch.zeros(
            self.num_envs, self._right_handover_window_frames, 3,
            device=self.device, dtype=torch.float32,
        )
        self._right_retreat_xyz_history = torch.zeros(
            self.num_envs, self._right_retreat_window_frames, 3,
            device=self.device, dtype=torch.float32,
        )
        self._left_tree_xyz_history = torch.zeros(
            self.num_envs, self._left_tree_window_frames, 3,
            device=self.device, dtype=torch.float32,
        )
        self._right_tree_xyz_history = torch.zeros(
            self.num_envs, self._right_motion_window_frames, 3,
            device=self.device, dtype=torch.float32,
        )
        self._right_tree_joint2_history = torch.zeros(
            self.num_envs, self._right_motion_window_frames,
            device=self.device, dtype=torch.float32,
        )
        self._right_handover_gate_was_open = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._right_retreat_gate_was_open = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._left_tree_gate_was_open = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._right_tree_gate_was_open = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        print("[INFO] HangMugOnTreeMimicEnv initialized (using J-PARSE IK)")
        print("[INFO] - Subtask signals: left_grasping -> mug_transported -> "
              "right_handover_motion_started -> both_grasping -> left_released -> "
              "handover_done -> right_retreat_started -> left_tree_motion_started -> "
              "right_rest_gate_done -> right_motion_started -> "
              "left_tree_approach_gate_done -> mug_hung -> post_hang_arm_away_done -> "
              "post_hang_gate_done")
        print(f"[INFO] - right_handover_motion_started: right link_6 Euclidean displacement "
              f">= {self._right_handover_delta_m:.3f} m over "
              f"{self._right_handover_window_frames} frames, armed after mug_transported")
        print(f"[INFO] - right_retreat_started: right link_6 Euclidean displacement "
              f">= {self._right_retreat_delta_m:.3f} m over "
              f"{self._right_retreat_window_frames} frames, armed after handover_done")
        print(f"[INFO] - left_tree_motion_started: left link_6 Euclidean displacement "
              f">= {self._left_tree_delta_m:.3f} m over "
              f"{self._left_tree_window_frames} frames, armed after right_retreat_started")
        print(f"[INFO] - right_motion_started: right link_6 forward (+X) displacement "
              f">= {self._right_motion_delta_m:.3f} m and positive joint2 delta over "
              f"{self._right_motion_window_frames} frames, armed after left_tree_motion_started")

    def reset_subtask_latch_states(self, env_ids: Sequence[int] | None = None):
        """Reset subtask latch states and step counters for the specified environments.

        Args:
            env_ids (Sequence[int] | None): Environment indices to reset. None resets all.
        """
        if env_ids is None:
            self._subtask_latch_left_grasping.fill_(False)
            self._subtask_latch_mug_transported.fill_(False)
            self._subtask_latch_right_handover_motion_started.fill_(False)
            self._subtask_latch_both_grasping.fill_(False)
            self._subtask_latch_left_released.fill_(False)
            self._subtask_latch_handover_done.fill_(False)
            self._subtask_latch_right_retreat_started.fill_(False)
            self._subtask_latch_left_tree_motion_started.fill_(False)
            self._subtask_latch_right_rest_gate_done.fill_(False)
            self._subtask_latch_right_motion_started.fill_(False)
            self._subtask_latch_left_tree_approach_gate_done.fill_(False)
            self._subtask_latch_mug_hung.fill_(False)
            self._subtask_latch_post_hang_arm_away_done.fill_(False)
            self._subtask_latch_post_hang_gate_done.fill_(False)
            self._steps_since_mug_hung.fill_(0)
            self._right_handover_xyz_history.fill_(0)
            self._right_retreat_xyz_history.fill_(0)
            self._left_tree_xyz_history.fill_(0)
            self._right_tree_xyz_history.fill_(0)
            self._right_tree_joint2_history.fill_(0)
            self._right_handover_gate_was_open.fill_(False)
            self._right_retreat_gate_was_open.fill_(False)
            self._left_tree_gate_was_open.fill_(False)
            self._right_tree_gate_was_open.fill_(False)
        else:
            env_ids = resolve_env_ids(self, env_ids)
            self._subtask_latch_left_grasping[env_ids] = False
            self._subtask_latch_mug_transported[env_ids] = False
            self._subtask_latch_right_handover_motion_started[env_ids] = False
            self._subtask_latch_both_grasping[env_ids] = False
            self._subtask_latch_left_released[env_ids] = False
            self._subtask_latch_handover_done[env_ids] = False
            self._subtask_latch_right_retreat_started[env_ids] = False
            self._subtask_latch_left_tree_motion_started[env_ids] = False
            self._subtask_latch_right_rest_gate_done[env_ids] = False
            self._subtask_latch_right_motion_started[env_ids] = False
            self._subtask_latch_left_tree_approach_gate_done[env_ids] = False
            self._subtask_latch_mug_hung[env_ids] = False
            self._subtask_latch_post_hang_arm_away_done[env_ids] = False
            self._subtask_latch_post_hang_gate_done[env_ids] = False
            self._steps_since_mug_hung[env_ids] = 0
            self._right_handover_xyz_history[env_ids] = 0
            self._right_retreat_xyz_history[env_ids] = 0
            self._left_tree_xyz_history[env_ids] = 0
            self._right_tree_xyz_history[env_ids] = 0
            self._right_tree_joint2_history[env_ids] = 0
            self._right_handover_gate_was_open[env_ids] = False
            self._right_retreat_gate_was_open[env_ids] = False
            self._left_tree_gate_was_open[env_ids] = False
            self._right_tree_gate_was_open[env_ids] = False

    def _reset_idx(self, env_ids: Sequence[int]):
        """Reset environments and clear latch states."""
        super()._reset_idx(env_ids)
        self.reset_subtask_latch_states(env_ids)

    def get_subtask_term_signals(self) -> dict[str, torch.Tensor]:
        """Return latched signals for the explicit sequential source protocol.

        Each motion detector is armed only after the preceding phase latched and
        compares link_6 displacement over its own rolling window. This makes the
        source frames used as exact joint targets unambiguous and prevents motion
        from an earlier phase from triggering a later signal.
        """
        prev_left_grasping = self._subtask_latch_left_grasping.clone()
        prev_mug_transported = self._subtask_latch_mug_transported.clone()
        prev_right_handover_motion_started = (
            self._subtask_latch_right_handover_motion_started.clone()
        )
        prev_both_grasping = self._subtask_latch_both_grasping.clone()
        prev_left_released = self._subtask_latch_left_released.clone()
        prev_handover_done = self._subtask_latch_handover_done.clone()
        prev_right_retreat_started = self._subtask_latch_right_retreat_started.clone()
        prev_left_tree_motion_started = self._subtask_latch_left_tree_motion_started.clone()
        prev_right_motion_started = self._subtask_latch_right_motion_started.clone()
        prev_mug_hung = self._subtask_latch_mug_hung.clone()
        prev_post_hang_arm_away_done = self._subtask_latch_post_hang_arm_away_done.clone()

        self._steps_since_mug_hung[prev_mug_hung] += 1

        left_arm = self.scene["left_arm"]
        right_arm = self.scene["right_arm"]
        left_link6_idx = left_arm.body_names.index("link_6")
        right_link6_idx = right_arm.body_names.index("link_6")
        left_xyz = left_arm.data.body_pos_w.torch[:, left_link6_idx, :3]
        right_xyz = right_arm.data.body_pos_w.torch[:, right_link6_idx, :3]

        right_handover_gate_just_opened = (
            prev_mug_transported & ~self._right_handover_gate_was_open
        )
        right_handover_delta = self._update_xyz_motion_history(
            self._right_handover_xyz_history, right_xyz, right_handover_gate_just_opened
        )
        self._right_handover_gate_was_open |= prev_mug_transported

        right_retreat_gate_just_opened = (
            prev_handover_done & ~self._right_retreat_gate_was_open
        )
        right_retreat_delta = self._update_xyz_motion_history(
            self._right_retreat_xyz_history, right_xyz, right_retreat_gate_just_opened
        )
        self._right_retreat_gate_was_open |= prev_handover_done

        left_tree_gate_just_opened = (
            prev_right_retreat_started & ~self._left_tree_gate_was_open
        )
        left_tree_delta = self._update_xyz_motion_history(
            self._left_tree_xyz_history, left_xyz, left_tree_gate_just_opened
        )
        self._left_tree_gate_was_open |= prev_right_retreat_started

        right_tree_gate_just_opened = (
            prev_left_tree_motion_started & ~self._right_tree_gate_was_open
        )
        right_tree_delta = self._update_xyz_motion_history(
            self._right_tree_xyz_history, right_xyz, right_tree_gate_just_opened
        )
        joint2_idx = right_arm.joint_names.index("joint2")
        right_joint2 = right_arm.data.joint_pos.torch[:, joint2_idx]
        if right_tree_gate_just_opened.any():
            self._right_tree_joint2_history[right_tree_gate_just_opened] = (
                right_joint2[right_tree_gate_just_opened]
                .unsqueeze(1)
                .expand(-1, self._right_motion_window_frames)
            )
        oldest_right_joint2 = self._right_tree_joint2_history[:, 0].clone()
        self._right_tree_joint2_history[:, :-1] = (
            self._right_tree_joint2_history[:, 1:].clone()
        )
        self._right_tree_joint2_history[:, -1] = right_joint2
        self._right_tree_gate_was_open |= prev_left_tree_motion_started

        left_grasping_raw, right_grasping_raw = self.robot.is_grasping(
            normal_force_thresh=0.1, env_ids=None,
        )
        mug_transported_raw = self._check_mug_transported_raw()
        right_handover_motion_started_raw = (
            torch.linalg.norm(right_handover_delta, dim=-1)
            >= self._right_handover_delta_m
        )
        both_grasping_raw = left_grasping_raw & right_grasping_raw
        left_released_raw = self._check_left_released_raw()
        handover_done_raw = self._check_handover_done_raw()
        right_retreat_started_raw = (
            torch.linalg.norm(right_retreat_delta, dim=-1)
            >= self._right_retreat_delta_m
        )
        left_tree_motion_started_raw = (
            torch.linalg.norm(left_tree_delta, dim=-1) >= self._left_tree_delta_m
        )
        right_motion_started_raw = (
            (right_tree_delta[:, 0] >= self._right_motion_delta_m)
            & ((right_joint2 - oldest_right_joint2) > 0.0)
        )
        mug_hung_raw = self._check_mug_hung_raw()

        left_grasping_current = left_grasping_raw
        mug_transported_current = mug_transported_raw & prev_left_grasping
        right_handover_motion_started_current = (
            right_handover_motion_started_raw
            & prev_mug_transported
            & ~prev_right_handover_motion_started
        )
        both_grasping_current = both_grasping_raw & prev_right_handover_motion_started
        left_released_current = left_released_raw & prev_both_grasping
        handover_done_current = handover_done_raw & prev_left_released
        right_retreat_started_current = (
            right_retreat_started_raw & prev_handover_done & ~prev_right_retreat_started
        )
        left_tree_motion_started_current = (
            left_tree_motion_started_raw
            & prev_right_retreat_started
            & ~prev_left_tree_motion_started
        )
        right_rest_gate_done_current = (
            prev_left_tree_motion_started & ~self._subtask_latch_right_rest_gate_done
        )
        right_motion_started_current = (
            right_motion_started_raw
            & prev_left_tree_motion_started
            & ~prev_right_motion_started
        )
        left_tree_approach_gate_done_current = (
            prev_right_motion_started
            & ~self._subtask_latch_left_tree_approach_gate_done
        )
        mug_hung_current = mug_hung_raw & prev_right_motion_started
        post_hang_arm_away_done_current = (
            (self._steps_since_mug_hung >= self._post_hang_arm_away_delay)
            & prev_mug_hung
            & ~self._subtask_latch_post_hang_arm_away_done
        )
        post_hang_gate_done_current = (
            prev_post_hang_arm_away_done & ~self._subtask_latch_post_hang_gate_done
        )

        self._subtask_latch_left_grasping |= left_grasping_current
        self._subtask_latch_mug_transported |= mug_transported_current
        self._subtask_latch_right_handover_motion_started |= (
            right_handover_motion_started_current
        )
        self._subtask_latch_both_grasping |= both_grasping_current
        self._subtask_latch_left_released |= left_released_current
        self._subtask_latch_handover_done |= handover_done_current
        self._subtask_latch_right_retreat_started |= right_retreat_started_current
        self._subtask_latch_left_tree_motion_started |= left_tree_motion_started_current
        self._subtask_latch_right_rest_gate_done |= right_rest_gate_done_current
        self._subtask_latch_right_motion_started |= right_motion_started_current
        self._subtask_latch_left_tree_approach_gate_done |= (
            left_tree_approach_gate_done_current
        )
        self._subtask_latch_mug_hung |= mug_hung_current
        self._subtask_latch_post_hang_arm_away_done |= post_hang_arm_away_done_current
        self._subtask_latch_post_hang_gate_done |= post_hang_gate_done_current

        return {
            "left_grasping": self._subtask_latch_left_grasping.clone(),
            "mug_transported": self._subtask_latch_mug_transported.clone(),
            "right_handover_motion_started": (
                self._subtask_latch_right_handover_motion_started.clone()
            ),
            "both_grasping": self._subtask_latch_both_grasping.clone(),
            "left_released": self._subtask_latch_left_released.clone(),
            "handover_done": self._subtask_latch_handover_done.clone(),
            "right_retreat_started": self._subtask_latch_right_retreat_started.clone(),
            "left_tree_motion_started": self._subtask_latch_left_tree_motion_started.clone(),
            "right_rest_gate_done": self._subtask_latch_right_rest_gate_done.clone(),
            "right_motion_started": self._subtask_latch_right_motion_started.clone(),
            "left_tree_approach_gate_done": (
                self._subtask_latch_left_tree_approach_gate_done.clone()
            ),
            "mug_hung": self._subtask_latch_mug_hung.clone(),
            "post_hang_arm_away_done": (
                self._subtask_latch_post_hang_arm_away_done.clone()
            ),
            "post_hang_gate_done": self._subtask_latch_post_hang_gate_done.clone(),
        }

    @staticmethod
    def _update_xyz_motion_history(
        history: torch.Tensor,
        current_xyz: torch.Tensor,
        gate_just_opened: torch.Tensor,
    ) -> torch.Tensor:
        """Seed/advance one rolling XYZ history and return current-minus-oldest."""
        if gate_just_opened.any():
            history[gate_just_opened] = (
                current_xyz[gate_just_opened]
                .unsqueeze(1)
                .expand(-1, history.shape[1], -1)
            )
        oldest_xyz = history[:, 0, :].clone()
        history[:, :-1, :] = history[:, 1:, :].clone()
        history[:, -1, :] = current_xyz
        return current_xyz - oldest_xyz

    def _check_mug_transported_raw(self) -> torch.Tensor:
        """Return True when the mug is lifted >5 cm above its initial resting height.

        No horizontal distance check is applied; L2 performs the exact joint-space
        transition to the demonstrated handover pose, keeping L1 as grasp+lift only.

        Returns:
            torch.Tensor: bool, shape (num_envs,).
        """
        mug = self.scene["mug"]
        mug_z = mug.data.root_pos_w.torch[:, 2]
        lifted = (mug_z - self.mug_init_z) > 0.05
        return lifted

    def _check_left_released_raw(self) -> torch.Tensor:
        """Return True when the right arm is grasping, left is not, and mug is elevated.

        Returns:
            torch.Tensor: bool, shape (num_envs,).
        """
        left_grasping, right_grasping = self.robot.is_grasping(
            normal_force_thresh=0.1, env_ids=None,
        )

        mug = self.scene["mug"]
        mug_z = mug.data.root_pos_w.torch[:, 2]
        elevated = (mug_z - self.mug_init_z) > 0.05

        return right_grasping & (~left_grasping) & elevated

    def _check_handover_done_raw(self) -> torch.Tensor:
        """Return True when the handover is complete and the left EEF has cleared the mug.

        Extends left_released by requiring left ``link_6`` to be > 16 cm from the mug, ensuring the
        left arm's retraction stays inside the handover subtask (L3) rather than leaking into L4.

        Returns:
            torch.Tensor: bool, shape (num_envs,).
        """
        left_grasping, right_grasping = self.robot.is_grasping(
            normal_force_thresh=0.1, env_ids=None,
        )

        mug = self.scene["mug"]
        mug_pos = mug.data.root_pos_w.torch
        mug_z = mug_pos[:, 2]
        elevated = (mug_z - self.mug_init_z) > 0.05

        left_arm = self.scene["left_arm"]
        left_eef_idx = self._get_eef_body_idx(left_arm, "left_arm")
        left_eef_pos = left_arm.data.body_pos_w.torch[:, left_eef_idx, :]
        left_eef_dist = torch.norm(left_eef_pos - mug_pos, dim=-1)
        left_clear = left_eef_dist > 0.16

        return right_grasping & (~left_grasping) & elevated & left_clear

    def _check_mug_hung_raw(self) -> torch.Tensor:
        """Return True when the mug is on the tree and the right arm has released.

        Criteria: mug XY within hang_xy_tolerance of tree XY, mug above table resting height, right arm not grasping.

        Returns:
            torch.Tensor: bool, shape (num_envs,).
        """
        mug = self.scene["mug"]
        mug_tree = self.scene["mug_tree"]

        mug_pos = mug.data.root_pos_w.torch
        tree_pos = mug_tree.data.root_pos_w.torch

        xy_dist = torch.norm(mug_pos[:, :2] - tree_pos[:, :2], dim=-1)
        xy_aligned = xy_dist < self.hang_xy_tolerance

        from simscale.robot.yam import ROBOT
        min_z = ROBOT.table_position[2] + self.mug_height / 2.0 + 0.05
        elevated = mug_pos[:, 2] > min_z

        _, right_grasping = self.robot.is_grasping(
            normal_force_thresh=0.1, env_ids=None,
        )

        return xy_aligned & elevated & (~right_grasping)

    def get_object_poses(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        """Get poses of all relevant objects for MimicGen data generation.

        Object poses (mug, mug_tree) are returned in the world frame, so they include
        each environment's origin offset. This is what makes object-relative subtask
        transforms re-anchor correctly per environment in multi-env generation.

        Includes a "fixed_ref" pseudo-object positioned at each environment's origin
        (identity rotation). Subtasks with object_ref="fixed_ref" are object-
        independent ("absolute"): their source trajectory is re-anchored to the
        environment origin rather than a moving object. Anchoring at the env origin
        (instead of the world origin) is essential for num_envs > 1 -- otherwise the
        source demo's world-frame poses (collected at env 0) would be replayed
        verbatim in every environment, sending arms toward env 0's coordinates. For a
        single environment the origin is (0, 0, 0), so this reduces to the identity
        pose and matches single-env behavior exactly.

        Args:
            env_ids (Sequence[int] | None): Environment indices. None returns all envs.

        Returns:
            dict[str, torch.Tensor]: Maps object name (incl. ``"fixed_ref"``) -> pose,
                float tensor of shape (N, 4, 4).
        """
        if env_ids is None:
            env_ids = slice(None)

        object_poses = {}

        for obj_name in ["mug", "mug_tree"]:
            obj = self.scene[obj_name]

            if isinstance(env_ids, slice):
                obj_pos = obj.data.root_pos_w.torch
                obj_quat = obj.data.root_quat_w.torch
            else:
                obj_pos = obj.data.root_pos_w.torch[env_ids]
                obj_quat = obj.data.root_quat_w.torch[env_ids]

            object_poses[obj_name] = PoseUtils.make_pose(
                obj_pos,
                PoseUtils.matrix_from_quat(obj_quat),
            )

        # "fixed_ref" anchors absolute (object-independent) subtasks at the per-env
        # origin: translation = env origin, identity rotation. With src_fixed_ref also
        # at the (zero) collection origin, the transform delta is a pure translation by
        # this env's origin, re-anchoring world-frame source trajectories per env.
        origins = self.scene.env_origins if isinstance(env_ids, slice) else self.scene.env_origins[env_ids]
        n = origins.shape[0]
        identity_rot = torch.eye(3, device=self.device).unsqueeze(0).expand(n, -1, -1)
        object_poses["fixed_ref"] = PoseUtils.make_pose(origins, identity_rot)

        return object_poses


gym.register(
    id=MIMIC_TASK_ID,
    entry_point=make_hang_mug_on_tree_mimic_env,
    disable_env_checker=True,
)
