"""MimicGen-compatible environment for the PutChargerInDrawer bimanual task.

The left arm grasps a charger and places it into a cabinet drawer; the right
arm opens and closes the drawer. Signal sequence:
  left_grasping -> charger_lifted -> post_lift_source_boundary ->
  right_motion_started ->
  drawer_opened -> left_placement_motion_started -> charger_in_drawer_xy ->
  left_gripper_released -> left_post_release_replay_done ->
  charger_placed -> drawer_closing_started -> drawer_closed ->
  right_gripper_released -> right_post_release_replay_done

Each signal is latched and gated by the previous stage. ``right_motion_started``
uses a rolling right-link_6 displacement check armed after charger lift. Left-arm
motion does not participate in this signal.
"""

from collections.abc import Sequence

import gymnasium as gym
import torch
from simscale.utils.physics_events import resolve_env_ids

import isaaclab.utils.math as PoseUtils

import simscale.utils.mimic_patches as mimic_utils
from simscale.envs.mimic.yam_mimic_env import YamMimicEnv
from simscale.robot.yam import YamActionLayout

from simscale.envs.tasks.put_charger_in_drawer_manager import PutChargerInDrawerManager

from simscale.envs.tasks.yam_bimanual_env import make_mimic_env
from .put_charger_in_drawer_mimic_env_cfg import PutChargerInDrawerMimicEnvCfg


MIMIC_TASK_ID = "PutChargerInDrawer-Mimic-v0"


def make_put_charger_in_drawer_mimic_env(**kwargs):
    """Build the drawer Mimic task from task settings or a caller-supplied config."""
    return make_mimic_env(MIMIC_TASK_ID, PutChargerInDrawerMimicEnvCfg, PutChargerInDrawerMimicEnv, **kwargs)


class PutChargerInDrawerMimicEnv(PutChargerInDrawerManager, YamMimicEnv):
    """MimicGen-compatible environment for PutChargerInDrawer.

    Combines task logic from ``PutChargerInDrawerManager`` with the MimicGen
    interface from ``ManagerBasedRLMimicEnv``. Source-demo selection for the
    first subtask is redirected to nearest-neighbor by cabinet pose
    so the selected demo matches the generated episode's cabinet position.
    """

    def __init__(self, cfg, **kwargs):
        """Initialize the bimanual mimic environment and its subtask latch tensors."""
        required_signal_keys = {
            "charger_lift_threshold_m",
            "right_motion_started_window_frames",
            "right_motion_started_delta_m",
            "left_placement_motion_delta_m",
            "left_gripper_release_delta_rad",
            "left_post_release_replay_steps",
            "drawer_closing_started_window_frames",
            "drawer_closing_started_delta_m",
            "right_gripper_release_delta_rad",
            "right_post_release_replay_steps",
        }
        signals = cfg.task_settings("mimic_signals", required=required_signal_keys)
        self._charger_lift_threshold_m = float(signals["charger_lift_threshold_m"])
        self._right_motion_window_frames = int(
            signals["right_motion_started_window_frames"]
        )
        self._right_motion_delta_m = float(signals["right_motion_started_delta_m"])
        self._left_placement_motion_delta_m = float(
            signals["left_placement_motion_delta_m"]
        )
        self._left_gripper_release_delta_rad = float(
            signals["left_gripper_release_delta_rad"]
        )
        self._left_post_release_replay_steps = int(
            signals["left_post_release_replay_steps"]
        )
        self._drawer_closing_window_frames = int(
            signals["drawer_closing_started_window_frames"]
        )
        self._drawer_closing_delta_m = float(
            signals["drawer_closing_started_delta_m"]
        )
        self._right_gripper_release_delta_rad = float(
            signals["right_gripper_release_delta_rad"]
        )
        self._right_post_release_replay_steps = int(
            signals["right_post_release_replay_steps"]
        )
        if self._right_motion_window_frames < 2:
            raise ValueError("right_motion_started_window_frames must be >= 2")
        if self._left_gripper_release_delta_rad <= 0.0:
            raise ValueError("left_gripper_release_delta_rad must be > 0")
        if self._left_post_release_replay_steps < 1:
            raise ValueError("left_post_release_replay_steps must be >= 1")
        if self._drawer_closing_window_frames < 2:
            raise ValueError("drawer_closing_started_window_frames must be >= 2")
        if self._drawer_closing_delta_m <= 0.0:
            raise ValueError("drawer_closing_started_delta_m must be > 0")
        if self._right_gripper_release_delta_rad <= 0.0:
            raise ValueError("right_gripper_release_delta_rad must be > 0")
        if self._right_post_release_replay_steps < 1:
            raise ValueError("right_post_release_replay_steps must be >= 1")
        if self._left_placement_motion_delta_m <= 0.0:
            raise ValueError("left_placement_motion_delta_m must be > 0")

        mimic_utils.hold_sequential_constraint_at_zero()
        mimic_utils.enable_endpoint_only_subtasks()
        mimic_utils.enable_source_joint_subtasks()
        mimic_utils.enable_current_eef_interpolation_subtasks()
        mimic_utils.enable_coordinated_forward_start_subtasks()
        # Select the episode-wide source by the cabinet pose. The three scheduled source
        # demos share a centered position and span the cabinet yaw range.
        mimic_utils.select_first_subtask_by_object(
            anchor_object="cabinet",
            nn_k=1,
            pos_weight=1.0,
            rot_weight=3.0,
        )

        # Latch tensors declared None before super().__init__; populated after.
        self._subtask_latch_left_grasping = None
        self._subtask_latch_charger_lifted = None
        self._subtask_latch_post_lift_source_boundary = None
        self._subtask_latch_right_motion_started = None
        self._subtask_latch_drawer_opened = None
        self._subtask_latch_left_placement_motion_started = None
        self._subtask_latch_charger_in_drawer_xy = None
        self._subtask_latch_left_gripper_released = None
        self._subtask_latch_left_post_release_replay_done = None
        self._subtask_latch_charger_placed = None
        self._subtask_latch_drawer_closing_started = None
        self._subtask_latch_drawer_closed = None
        self._subtask_latch_right_gripper_released = None
        self._subtask_latch_right_post_release_replay_done = None

        # The rolling right link_6 history is seeded on the first post-reset signal
        # call because body_pos_w is stale during reset. It is reseeded when the
        # charger-lift gate opens so pre-pickup motion cannot trigger the detector.
        self._right_eef_xyz_history = None
        self._right_motion_buffer_needs_seed = None
        self._right_motion_gate_was_open = None
        self._steps_since_charger_lifted = None
        self._left_placement_reference_xyz = None
        self._left_placement_reference_needs_seed = None
        self._steps_since_left_gripper_released = None
        self._drawer_joint_pos_history = None
        self._drawer_closing_buffer_needs_seed = None
        self._drawer_closing_gate_was_open = None
        self._steps_since_right_gripper_released = None

        super().__init__(cfg, **kwargs)

        n = self.num_envs
        d = self.device
        self._subtask_latch_left_grasping = torch.zeros(n, dtype=torch.bool, device=d)
        self._subtask_latch_charger_lifted = torch.zeros(n, dtype=torch.bool, device=d)
        self._subtask_latch_post_lift_source_boundary = torch.zeros(
            n, dtype=torch.bool, device=d
        )
        self._subtask_latch_right_motion_started = torch.zeros(n, dtype=torch.bool, device=d)
        self._subtask_latch_drawer_opened = torch.zeros(n, dtype=torch.bool, device=d)
        self._subtask_latch_left_placement_motion_started = torch.zeros(
            n, dtype=torch.bool, device=d
        )
        self._subtask_latch_charger_in_drawer_xy = torch.zeros(n, dtype=torch.bool, device=d)
        self._subtask_latch_left_gripper_released = torch.zeros(
            n, dtype=torch.bool, device=d
        )
        self._subtask_latch_left_post_release_replay_done = torch.zeros(
            n, dtype=torch.bool, device=d
        )
        self._subtask_latch_charger_placed = torch.zeros(n, dtype=torch.bool, device=d)
        self._subtask_latch_drawer_closing_started = torch.zeros(
            n, dtype=torch.bool, device=d
        )
        self._subtask_latch_drawer_closed = torch.zeros(n, dtype=torch.bool, device=d)
        self._subtask_latch_right_gripper_released = torch.zeros(
            n, dtype=torch.bool, device=d
        )
        self._subtask_latch_right_post_release_replay_done = torch.zeros(
            n, dtype=torch.bool, device=d
        )
        self._right_eef_xyz_history = torch.zeros(
            n, self._right_motion_window_frames, 3, dtype=torch.float32, device=d
        )
        self._right_motion_buffer_needs_seed = torch.ones(n, dtype=torch.bool, device=d)
        self._right_motion_gate_was_open = torch.zeros(n, dtype=torch.bool, device=d)
        self._steps_since_charger_lifted = torch.zeros(n, dtype=torch.long, device=d)
        self._left_placement_reference_xyz = torch.zeros(
            n, 3, dtype=torch.float32, device=d
        )
        self._left_placement_reference_needs_seed = torch.ones(
            n, dtype=torch.bool, device=d
        )
        self._steps_since_left_gripper_released = torch.zeros(
            n, dtype=torch.long, device=d
        )
        self._drawer_joint_pos_history = torch.zeros(
            n,
            self._drawer_closing_window_frames,
            self._drawer_joint_ids.numel(),
            dtype=torch.float32,
            device=d,
        )
        self._drawer_closing_buffer_needs_seed = torch.ones(
            n, dtype=torch.bool, device=d
        )
        self._drawer_closing_gate_was_open = torch.zeros(
            n, dtype=torch.bool, device=d
        )
        self._steps_since_right_gripper_released = torch.zeros(
            n, dtype=torch.long, device=d
        )

        print("[INFO] PutChargerInDrawerMimicEnv initialized (J-PARSE IK, Pattern Y)")
        print(
            "[INFO] - Subtask signals: left_grasping -> "
            "charger_lifted -> post_lift_source_boundary -> "
            "right_motion_started -> drawer_opened -> "
            "left_placement_motion_started -> charger_in_drawer_xy -> "
            "left_gripper_released -> left_post_release_replay_done -> "
            "charger_placed -> drawer_closing_started -> drawer_closed -> "
            "right_gripper_released -> "
            "right_post_release_replay_done"
        )
        print(
            "[INFO] - right_motion_started: right link_6 displacement >= "
            f"{self._right_motion_delta_m:.3f} m over "
            f"{self._right_motion_window_frames} frames, armed after charger_lifted"
        )
        print(
            "[INFO] - left_gripper_released: first opening command delta >= "
            f"{self._left_gripper_release_delta_rad:.4f} m, armed after drawer_opened"
        )
        print(
            "[INFO] - left_post_release_replay_done: first left-gripper opening "
            f"command + {self._left_post_release_replay_steps} source steps"
        )
        print(
            "[INFO] - left_placement_motion_started: left link_6 displacement >= "
            f"{self._left_placement_motion_delta_m:.3f} m from its drawer-open pose"
        )
        print(
            "[INFO] - drawer_closing_started: any drawer closes >= "
            f"{self._drawer_closing_delta_m:.3f} m over "
            f"{self._drawer_closing_window_frames} frames, armed after charger_placed"
        )
        print(
            "[INFO] - right_post_release_replay_done: first right-gripper opening "
            f"command + {self._right_post_release_replay_steps} source steps"
        )

    def reset_subtask_latch_states(self, env_ids: Sequence[int] | None = None):
        """Reset all subtask latch tensors and rolling XYZ buffers.

        Args:
            env_ids (Sequence[int] | None): Environment indices to reset. If None, resets all.
        """
        if env_ids is None:
            self._subtask_latch_left_grasping.fill_(False)
            self._subtask_latch_charger_lifted.fill_(False)
            self._subtask_latch_post_lift_source_boundary.fill_(False)
            self._subtask_latch_right_motion_started.fill_(False)
            self._subtask_latch_drawer_opened.fill_(False)
            self._subtask_latch_left_placement_motion_started.fill_(False)
            self._subtask_latch_charger_in_drawer_xy.fill_(False)
            self._subtask_latch_left_gripper_released.fill_(False)
            self._subtask_latch_left_post_release_replay_done.fill_(False)
            self._subtask_latch_charger_placed.fill_(False)
            self._subtask_latch_drawer_closing_started.fill_(False)
            self._subtask_latch_drawer_closed.fill_(False)
            self._subtask_latch_right_gripper_released.fill_(False)
            self._subtask_latch_right_post_release_replay_done.fill_(False)
        else:
            env_ids = resolve_env_ids(self, env_ids)
            self._subtask_latch_left_grasping[env_ids] = False
            self._subtask_latch_charger_lifted[env_ids] = False
            self._subtask_latch_post_lift_source_boundary[env_ids] = False
            self._subtask_latch_right_motion_started[env_ids] = False
            self._subtask_latch_drawer_opened[env_ids] = False
            self._subtask_latch_left_placement_motion_started[env_ids] = False
            self._subtask_latch_charger_in_drawer_xy[env_ids] = False
            self._subtask_latch_left_gripper_released[env_ids] = False
            self._subtask_latch_left_post_release_replay_done[env_ids] = False
            self._subtask_latch_charger_placed[env_ids] = False
            self._subtask_latch_drawer_closing_started[env_ids] = False
            self._subtask_latch_drawer_closed[env_ids] = False
            self._subtask_latch_right_gripper_released[env_ids] = False
            self._subtask_latch_right_post_release_replay_done[env_ids] = False

        # Defer link_6 buffer seeding to the first post-reset signal call.
        if env_ids is None:
            self._right_motion_buffer_needs_seed.fill_(True)
            self._right_motion_gate_was_open.fill_(False)
            self._steps_since_charger_lifted.fill_(0)
            self._left_placement_reference_needs_seed.fill_(True)
            self._steps_since_left_gripper_released.fill_(0)
            self._drawer_closing_buffer_needs_seed.fill_(True)
            self._drawer_closing_gate_was_open.fill_(False)
            self._steps_since_right_gripper_released.fill_(0)
        else:
            self._right_motion_buffer_needs_seed[env_ids] = True
            self._right_motion_gate_was_open[env_ids] = False
            self._steps_since_charger_lifted[env_ids] = 0
            self._left_placement_reference_needs_seed[env_ids] = True
            self._steps_since_left_gripper_released[env_ids] = 0
            self._drawer_closing_buffer_needs_seed[env_ids] = True
            self._drawer_closing_gate_was_open[env_ids] = False
            self._steps_since_right_gripper_released[env_ids] = 0

    def _reset_idx(self, env_ids: Sequence[int]):
        """Reset environments and clear latch states."""
        super()._reset_idx(env_ids)
        self.reset_subtask_latch_states(env_ids)

    def get_object_poses(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        """Return 4x4 pose matrices for charger, cabinet, and ``fixed_ref``.

        Object poses (charger, cabinet) are world-frame, so they include each env's
        origin offset (this is what re-anchors object-relative subtasks per env).
        ``fixed_ref`` is anchored at each environment's origin (identity rotation):
        subtasks with ``object_ref="fixed_ref"`` are object-independent and replay
        their source trajectory re-anchored to the env origin (a pure per-env
        translation). Anchoring at the env origin -- not the world origin -- is
        essential for num_envs > 1; for a single env the origin is (0, 0, 0), so it
        reduces to the identity pose.

        Args:
            env_ids (Sequence[int] | None): Environment indices. If None, returns all envs.

        Returns:
            dict[str, torch.Tensor]: Keys ``"charger"``, ``"cabinet"``, ``"fixed_ref"`` ->
                pose, float tensor of shape (N, 4, 4).
        """
        if env_ids is None:
            env_ids = slice(None)
        object_poses = {}
        for obj_name in ["charger", "cabinet"]:
            obj = self.scene[obj_name]
            if isinstance(env_ids, slice):
                obj_pos = obj.data.root_pos_w.torch
                obj_quat = obj.data.root_quat_w.torch
            else:
                obj_pos = obj.data.root_pos_w.torch[env_ids]
                obj_quat = obj.data.root_quat_w.torch[env_ids]
            object_poses[obj_name] = PoseUtils.make_pose(
                obj_pos, PoseUtils.matrix_from_quat(obj_quat)
            )
        # "fixed_ref" anchors object-independent subtasks at the per-env origin:
        # translation = env origin, identity rotation. With src_fixed_ref also at the
        # (zero) collection origin, the transform delta is a pure translation by this
        # env's origin, re-anchoring world-frame source trajectories per env.
        origins = (
            self.scene.env_origins
            if isinstance(env_ids, slice)
            else self.scene.env_origins[env_ids]
        )
        n = origins.shape[0]
        identity_rot = torch.eye(3, device=self.device).unsqueeze(0).expand(n, -1, -1)
        object_poses["fixed_ref"] = PoseUtils.make_pose(origins, identity_rot)
        return object_poses

    def get_subtask_term_signals(self) -> dict[str, torch.Tensor]:
        """Return latched subtask termination signals.

        Signals latch on the first valid step and are gated in task order. The
        right-motion detector is armed after charger lift and compares right link_6
        displacement across a rolling window; it does not require the left arm to
        be stationary. A separate post-drawer-open detector finds the first active
        left-arm placement frame so source wait frames can be skipped.

        Signals (raw conditions):
            left_grasping: left arm contact with the charger per grasp detector.
            charger_lifted: left_grasping AND charger Z exceeds the configured lift threshold.
            post_lift_source_boundary: one source step after charger_lifted; separates
                the generated canonical-rest transition from observation replay.
            right_motion_started: right link_6 displacement exceeds the configured
                threshold over the rolling window after charger_lifted.
            drawer_opened: max drawer joint > drawer_open_threshold_m.
            left_placement_motion_started: left link_6 has moved by the configured
                distance from its pose when drawer_opened first latched.
            charger_in_drawer_xy: left grasping AND drawer open AND charger XY in cavity footprint.
            left_gripper_released: first commanded left-gripper opening step after
                drawer_opened. The signal uses command direction rather than contact loss,
                so its timing is independent of charger/drop physics.
            left_post_release_replay_done: configured number of source steps after
                left_gripper_released.
            charger_placed: charger stably resting in drawer, left released, and previous
                charger_in_drawer_xy latched.
            drawer_closing_started: after charger placement, at least one cabinet
                prismatic joint closes by the configured distance over the rolling window.
            drawer_closed: previous drawer_closing_started latched and all drawer joints
                near zero.
            right_gripper_released: first commanded right-gripper opening step after
                drawer_closed.
            right_post_release_replay_done: configured number of source steps after
                right_gripper_released.

        Returns:
            dict[str, torch.Tensor]: Maps signal name -> latched signal,
                bool tensor of shape (num_envs,).
        """
        prev_left_grasping = self._subtask_latch_left_grasping.clone()
        prev_charger_lifted = self._subtask_latch_charger_lifted.clone()
        prev_post_lift_source_boundary = (
            self._subtask_latch_post_lift_source_boundary.clone()
        )
        prev_right_motion_started = self._subtask_latch_right_motion_started.clone()
        prev_drawer_opened = self._subtask_latch_drawer_opened.clone()
        prev_left_placement_motion_started = (
            self._subtask_latch_left_placement_motion_started.clone()
        )
        prev_charger_in_drawer_xy = self._subtask_latch_charger_in_drawer_xy.clone()
        prev_left_gripper_released = self._subtask_latch_left_gripper_released.clone()
        prev_charger_placed = self._subtask_latch_charger_placed.clone()
        prev_drawer_closing_started = (
            self._subtask_latch_drawer_closing_started.clone()
        )
        prev_drawer_closed = self._subtask_latch_drawer_closed.clone()
        prev_right_gripper_released = (
            self._subtask_latch_right_gripper_released.clone()
        )

        self._steps_since_charger_lifted[prev_charger_lifted] += 1
        self._steps_since_left_gripper_released[prev_left_gripper_released] += 1
        self._steps_since_right_gripper_released[prev_right_gripper_released] += 1

        left_grasping_charger, _ = self.robot.is_grasping()

        left_arm = self.scene["left_arm"]
        left_body_idx = left_arm.body_names.index("link_6")
        left_eef_xyz_now = left_arm.data.body_pos_w.torch[:, left_body_idx, :]

        # Update the rolling right link_6 history. Re-seeding on the first post-lift
        # frame prevents initial/reset motion from leaking into detection.
        right_arm = self.scene["right_arm"]
        right_body_idx = right_arm.body_names.index("link_6")
        right_eef_xyz_now = right_arm.data.body_pos_w.torch[:, right_body_idx, :]

        if self._right_motion_buffer_needs_seed.any():
            seed_mask = self._right_motion_buffer_needs_seed
            self._right_eef_xyz_history[seed_mask] = (
                right_eef_xyz_now[seed_mask]
                .unsqueeze(1)
                .expand(-1, self._right_motion_window_frames, -1)
            )
            self._right_motion_buffer_needs_seed = torch.zeros_like(
                self._right_motion_buffer_needs_seed
            )

        gate_just_opened = prev_charger_lifted & ~self._right_motion_gate_was_open
        if gate_just_opened.any():
            self._right_eef_xyz_history[gate_just_opened] = (
                right_eef_xyz_now[gate_just_opened]
                .unsqueeze(1)
                .expand(-1, self._right_motion_window_frames, -1)
            )
        self._right_motion_gate_was_open |= prev_charger_lifted

        right_eef_xyz_oldest = self._right_eef_xyz_history[:, 0, :].clone()
        self._right_eef_xyz_history[:, :-1, :] = self._right_eef_xyz_history[:, 1:, :].clone()
        self._right_eef_xyz_history[:, -1, :] = right_eef_xyz_now

        right_eef_delta = torch.linalg.norm(
            right_eef_xyz_now - right_eef_xyz_oldest, dim=-1
        )
        right_motion_candidate = right_eef_delta >= self._right_motion_delta_m
        right_motion_gate = prev_charger_lifted & ~prev_right_motion_started
        right_motion_started_raw = right_motion_gate & right_motion_candidate

        # Absolute gripper commands become more negative while opening. Detect the
        # first commanded opening increment after the drawer-open stage instead of
        # waiting for grasp contact to disappear; contact loss can lag or jitter with
        # object physics and would move the source boundary between replays.
        left_gripper_index = YamActionLayout.LEFT_GRIPPER
        left_gripper_command = self.action_manager.action[:, left_gripper_index]
        prev_left_gripper_command = self.action_manager.prev_action[:, left_gripper_index]
        left_gripper_opening_command = (
            prev_left_gripper_command - left_gripper_command
        ) >= self._left_gripper_release_delta_rad
        right_gripper_index = YamActionLayout.RIGHT_GRIPPER
        right_gripper_command = self.action_manager.action[:, right_gripper_index]
        prev_right_gripper_command = self.action_manager.prev_action[:, right_gripper_index]
        right_gripper_opening_command = (
            prev_right_gripper_command - right_gripper_command
        ) >= self._right_gripper_release_delta_rad

        charger = self.scene["charger"]
        charger_z = charger.data.root_pos_w.torch[:, 2]
        charger_lifted_height_ok = (
            charger_z - self.charger_init_z
        ) > self._charger_lift_threshold_m

        cabinet = self.scene["cabinet"]
        joint_pos = cabinet.data.joint_pos.torch[:, self._drawer_joint_ids]
        max_drawer_open = joint_pos.abs().max(dim=-1).values
        max_drawer_pos_abs = joint_pos.abs().max(dim=-1).values
        drawer_open_geom = max_drawer_open > self.drawer_open_threshold_m
        all_drawers_closed = max_drawer_pos_abs < self.drawer_closed_threshold_m

        # Detect purposeful drawer closing independently of the cabinet's number of
        # drawers or joint names. The detector is re-seeded when charger_placed first
        # latches, then checks the decrease in absolute displacement for every discovered
        # prismatic drawer joint. Thus either joint sign convention is supported and
        # whichever drawer was opened can trigger the signal without a sidecar.
        if self._drawer_closing_buffer_needs_seed.any():
            seed_mask = self._drawer_closing_buffer_needs_seed
            self._drawer_joint_pos_history[seed_mask] = (
                joint_pos[seed_mask]
                .unsqueeze(1)
                .expand(-1, self._drawer_closing_window_frames, -1)
            )
            self._drawer_closing_buffer_needs_seed = torch.zeros_like(
                self._drawer_closing_buffer_needs_seed
            )

        closing_gate_just_opened = (
            prev_charger_placed & ~self._drawer_closing_gate_was_open
        )
        if closing_gate_just_opened.any():
            self._drawer_joint_pos_history[closing_gate_just_opened] = (
                joint_pos[closing_gate_just_opened]
                .unsqueeze(1)
                .expand(-1, self._drawer_closing_window_frames, -1)
            )
        self._drawer_closing_gate_was_open |= prev_charger_placed

        drawer_joint_pos_oldest = self._drawer_joint_pos_history[:, 0, :].clone()
        self._drawer_joint_pos_history[:, :-1, :] = (
            self._drawer_joint_pos_history[:, 1:, :].clone()
        )
        self._drawer_joint_pos_history[:, -1, :] = joint_pos
        max_drawer_closing_delta = (
            drawer_joint_pos_oldest.abs() - joint_pos.abs()
        ).max(dim=-1).values
        drawer_closing_candidate = (
            max_drawer_closing_delta >= self._drawer_closing_delta_m
        )

        # Charger XY in cabinet-local frame vs. the open drawer's cavity footprint.
        # The drawer slides along cabinet local +X by d_slide; cavity half-extents
        # are (cabinet_depth/2, cabinet_width/2). No Z check needed.
        charger_pos_w = charger.data.root_pos_w.torch
        cabinet_pos_w = cabinet.data.root_pos_w.torch
        cabinet_quat_w = cabinet.data.root_quat_w.torch
        charger_rel_w = charger_pos_w - cabinet_pos_w
        charger_pos_local = PoseUtils.quat_apply_inverse(cabinet_quat_w, charger_rel_w)
        d_slide = max_drawer_open
        charger_in_drawer_xy_geom = (
            torch.abs(charger_pos_local[:, 0] - d_slide) < self.cabinet_depth / 2.0
        ) & (torch.abs(charger_pos_local[:, 1]) < self.cabinet_width / 2.0)

        charger_in_drawer = self._charger_placed_in_drawer()

        left_grasping_raw = left_grasping_charger
        charger_lifted_raw = left_grasping_charger & charger_lifted_height_ok
        drawer_opened_raw = drawer_open_geom
        charger_in_drawer_xy_raw = left_grasping_charger & drawer_open_geom & charger_in_drawer_xy_geom
        charger_placed_raw = charger_in_drawer & (~left_grasping_charger)
        drawer_closed_raw = charger_in_drawer & all_drawers_closed & (~left_grasping_charger)

        # Strict previous-latch gating makes invalid physical event ordering unable
        # to create valid-looking source boundaries.
        left_grasping_current = left_grasping_raw
        charger_lifted_current = charger_lifted_raw & prev_left_grasping
        # This one-step causal boundary gives the generated fixed-joint rest
        # transition a non-empty source interval. The following cabinet-frame
        # observation replay then spans this boundary through right-motion onset.
        post_lift_source_boundary_current = (
            prev_charger_lifted
            & ~prev_post_lift_source_boundary
            & (self._steps_since_charger_lifted >= 1)
        )
        right_motion_started_current = right_motion_started_raw
        drawer_opened_current = drawer_opened_raw & prev_right_motion_started
        drawer_just_opened = drawer_opened_current & ~prev_drawer_opened
        if drawer_just_opened.any():
            self._left_placement_reference_xyz[drawer_just_opened] = (
                left_eef_xyz_now[drawer_just_opened]
            )
            self._left_placement_reference_needs_seed[drawer_just_opened] = False
        left_placement_displacement = torch.linalg.norm(
            left_eef_xyz_now - self._left_placement_reference_xyz, dim=-1
        )
        left_placement_motion_started_current = (
            prev_drawer_opened
            & left_grasping_charger
            & ~self._left_placement_reference_needs_seed
            & ~prev_left_placement_motion_started
            & (left_placement_displacement >= self._left_placement_motion_delta_m)
        )
        charger_in_drawer_xy_current = charger_in_drawer_xy_raw & prev_drawer_opened
        left_gripper_released_current = (
            left_gripper_opening_command
            & prev_drawer_opened
            & ~prev_left_gripper_released
        )
        left_post_release_replay_done_current = (
            (self._steps_since_left_gripper_released >= self._left_post_release_replay_steps)
            & prev_left_gripper_released
        )
        charger_placed_current = charger_placed_raw & prev_charger_in_drawer_xy
        drawer_closing_started_current = (
            drawer_closing_candidate
            & prev_charger_placed
            & ~prev_drawer_closing_started
        )
        drawer_closed_current = drawer_closed_raw & prev_drawer_closing_started
        right_gripper_released_current = (
            right_gripper_opening_command
            & prev_drawer_closed
            & ~prev_right_gripper_released
        )
        right_post_release_replay_done_current = (
            (self._steps_since_right_gripper_released >= self._right_post_release_replay_steps)
            & prev_right_gripper_released
        )

        self._subtask_latch_left_grasping |= left_grasping_current
        self._subtask_latch_charger_lifted |= charger_lifted_current
        self._subtask_latch_post_lift_source_boundary |= (
            post_lift_source_boundary_current
        )
        self._subtask_latch_right_motion_started |= right_motion_started_current
        self._subtask_latch_drawer_opened |= drawer_opened_current
        self._subtask_latch_left_placement_motion_started |= (
            left_placement_motion_started_current
        )
        self._subtask_latch_charger_in_drawer_xy |= charger_in_drawer_xy_current
        self._subtask_latch_left_gripper_released |= left_gripper_released_current
        self._subtask_latch_left_post_release_replay_done |= (
            left_post_release_replay_done_current
        )
        self._subtask_latch_charger_placed |= charger_placed_current
        self._subtask_latch_drawer_closing_started |= drawer_closing_started_current
        self._subtask_latch_drawer_closed |= drawer_closed_current
        self._subtask_latch_right_gripper_released |= right_gripper_released_current
        self._subtask_latch_right_post_release_replay_done |= (
            right_post_release_replay_done_current
        )

        # Emit live causal signals. ``charger_in_drawer_xy`` and
        # ``left_gripper_released`` also act as source-demo quality checks.
        return {
            "left_grasping": self._subtask_latch_left_grasping.clone(),
            "charger_lifted": self._subtask_latch_charger_lifted.clone(),
            "post_lift_source_boundary": (
                self._subtask_latch_post_lift_source_boundary.clone()
            ),
            "right_motion_started": self._subtask_latch_right_motion_started.clone(),
            "drawer_opened": self._subtask_latch_drawer_opened.clone(),
            "left_placement_motion_started": (
                self._subtask_latch_left_placement_motion_started.clone()
            ),
            "charger_in_drawer_xy": self._subtask_latch_charger_in_drawer_xy.clone(),
            "left_gripper_released": self._subtask_latch_left_gripper_released.clone(),
            "left_post_release_replay_done": (
                self._subtask_latch_left_post_release_replay_done.clone()
            ),
            "charger_placed": self._subtask_latch_charger_placed.clone(),
            "drawer_closing_started": (
                self._subtask_latch_drawer_closing_started.clone()
            ),
            "drawer_closed": self._subtask_latch_drawer_closed.clone(),
            "right_gripper_released": self._subtask_latch_right_gripper_released.clone(),
            "right_post_release_replay_done": (
                self._subtask_latch_right_post_release_replay_done.clone()
            ),
        }


gym.register(
    id=MIMIC_TASK_ID,
    entry_point=make_put_charger_in_drawer_mimic_env,
    disable_env_checker=True,
)
