"""MimicGen-compatible environment for the PutPotOnCooktop bimanual task.

Both arms cooperatively grasp the pot and place it on top of the cooktop.
Implements the YAM MimicGen API (via ``YamMimicEnv``) with latched,
sequentially-gated subtask termination signals.
"""

import gymnasium as gym
import torch
from simscale.utils.physics_events import resolve_env_ids
from collections.abc import Sequence

import isaaclab.utils.math as PoseUtils

import simscale.utils.mimic_patches as mimic_utils
from simscale.envs.mimic.yam_mimic_env import YamMimicEnv

from simscale.envs.tasks.put_pot_on_cooktop_manager import PutPotOnCooktopManager
from simscale.envs.tasks.yam_bimanual_env import make_mimic_env
from .put_pot_on_cooktop_mimic_env_cfg import PutPotOnCooktopMimicEnvCfg


MIMIC_TASK_ID = "PutPotOnCooktop-Mimic-v0"


def make_put_pot_on_cooktop_mimic_env(**kwargs):
    """Build the pot Mimic task with its two-handed pick requirement."""
    kwargs["pick_by_two_hands"] = True
    if kwargs.get("cfg") is not None:
        kwargs.pop("check_gripper_release_for_ontop", None)
    return make_mimic_env(MIMIC_TASK_ID, PutPotOnCooktopMimicEnvCfg, PutPotOnCooktopMimicEnv, **kwargs)


class PutPotOnCooktopMimicEnv(PutPotOnCooktopManager, YamMimicEnv):
    """MimicGen-compatible bimanual environment for the PutPotOnCooktop task.

    Combines task logic from ``PutPotOnCooktopManager`` with the MimicGen trajectory
    generation interface from ``ManagerBasedRLMimicEnv``. Subtask signals are
    latched and sequentially gated: left_grasping -> right_motion_started ->
    both_grasping -> pot_ready -> above_obj1 -> both_released ->
    post_release_replay_done.
    """

    def __init__(self, cfg, **kwargs):
        """Initialize the bimanual mimic environment and its subtask latch tensors."""
        mimic_utils.hold_sequential_constraint_at_zero()
        mimic_utils.enable_endpoint_only_subtasks()
        mimic_utils.enable_source_joint_subtasks()
        mimic_utils.enable_coordinated_forward_start_subtasks()

        signals = cfg.task_settings("mimic_signals", required=(
            "pot_ready_bottom_clearance_m", "right_motion_started_window_frames",
            "right_motion_started_delta_m", "post_release_replay_steps",
        ))
        self._pot_ready_bottom_clearance_m = float(signals["pot_ready_bottom_clearance_m"])
        self._right_motion_window_frames = int(signals["right_motion_started_window_frames"])
        self._right_motion_delta_m = float(signals["right_motion_started_delta_m"])
        self._post_release_replay_steps = int(signals["post_release_replay_steps"])

        if self._right_motion_window_frames < 2:
            raise ValueError("right_motion_started_window_frames must be >= 2")
        if self._right_motion_delta_m <= 0.0:
            raise ValueError("right_motion_started_delta_m must be > 0")
        if self._post_release_replay_steps <= 0:
            raise ValueError("post_release_replay_steps must be > 0")

        # Declared None before super().__init__ so attribute access is safe
        # in any pre-init hook; populated to zero tensors after init.
        self._subtask_latch_left_grasping = None
        self._subtask_latch_right_motion_started = None
        self._subtask_latch_both_grasping = None
        self._subtask_latch_pot_ready = None
        self._subtask_latch_above_obj1 = None
        self._subtask_latch_both_released = None
        self._subtask_latch_post_release_replay_done = None
        self._steps_since_both_released = None
        self._right_eef_xyz_history = None
        self._right_motion_gate_was_open = None

        super().__init__(cfg, **kwargs)

        self._subtask_latch_left_grasping = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._subtask_latch_right_motion_started = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._subtask_latch_both_grasping = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._subtask_latch_pot_ready = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._subtask_latch_above_obj1 = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._subtask_latch_both_released = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._subtask_latch_post_release_replay_done = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._steps_since_both_released = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._right_eef_xyz_history = torch.zeros(
            self.num_envs,
            self._right_motion_window_frames,
            3,
            dtype=torch.float32,
            device=self.device,
        )
        self._right_motion_gate_was_open = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )

        print("[INFO] PutPotOnCooktopBimanualMimicEnv initialized (using J-PARSE IK)")
        print("[INFO] - Subtask signals: left_grasping -> right_motion_started -> "
              "both_grasping -> pot_ready -> above_obj1 -> both_released -> "
              "post_release_replay_done")
        print("[INFO] - right_motion_started: right link_6 Euclidean displacement "
              f">= {self._right_motion_delta_m:.3f} m over "
              f"{self._right_motion_window_frames} frames, armed after left_grasping")
        print("[INFO] - pot_ready: pot bottom is at least "
              f"{self._pot_ready_bottom_clearance_m:.3f} m above cooktop top, with both arms grasping")
        print("[INFO] - post_release_replay_done fires "
              f"{self._post_release_replay_steps} source frames after neither arm grasps the pot")
        print("[INFO] - Task decomposition: approach+grasp -> pick+rotate -> transport+place")

    def reset_subtask_latch_states(self, env_ids: Sequence[int] | None = None):
        """Reset subtask latch tensors for the specified environments.

        Args:
            env_ids (Sequence[int] | None): Environment indices to reset. If None, resets all.
        """
        if env_ids is None:
            self._subtask_latch_left_grasping.fill_(False)
            self._subtask_latch_right_motion_started.fill_(False)
            self._subtask_latch_both_grasping.fill_(False)
            self._subtask_latch_pot_ready.fill_(False)
            self._subtask_latch_above_obj1.fill_(False)
            self._subtask_latch_both_released.fill_(False)
            self._subtask_latch_post_release_replay_done.fill_(False)
            self._steps_since_both_released.fill_(0)
            self._right_eef_xyz_history.fill_(0)
            self._right_motion_gate_was_open.fill_(False)
        else:
            env_ids = resolve_env_ids(self, env_ids)
            self._subtask_latch_left_grasping[env_ids] = False
            self._subtask_latch_right_motion_started[env_ids] = False
            self._subtask_latch_both_grasping[env_ids] = False
            self._subtask_latch_pot_ready[env_ids] = False
            self._subtask_latch_above_obj1[env_ids] = False
            self._subtask_latch_both_released[env_ids] = False
            self._subtask_latch_post_release_replay_done[env_ids] = False
            self._steps_since_both_released[env_ids] = 0
            self._right_eef_xyz_history[env_ids] = 0
            self._right_motion_gate_was_open[env_ids] = False

    def _reset_idx(self, env_ids: Sequence[int]):
        """Reset environments and clear latch states."""
        super()._reset_idx(env_ids)
        self.reset_subtask_latch_states(env_ids)

    def get_subtask_term_signals(self) -> dict[str, torch.Tensor]:
        """Return latched, sequentially-gated subtask termination signals.

        Signals latch on their first True step and remain True until reset.
        Each signal requires the previous latch to have been True in a prior
        step (MimicGen's sequential-boundary requirement).

        Signal sequence: left_grasping -> right_motion_started -> both_grasping
        -> pot_ready -> above_obj1 -> both_released -> post_release_replay_done

        Signals:
            left_grasping: left arm contacts pot.
            right_motion_started: right link_6 moves by the configured Euclidean
                distance over its rolling window, armed after left_grasping.
            both_grasping: both arms contact pot (requires prev right_motion_started).
            pot_ready: pot bottom is at least the configured clearance above the
                cooktop top AND both arms are grasping (requires prev both_grasping).
            above_obj1: pot is above cooktop in XY+Z (requires prev pot_ready).
            both_released: neither arm grasps the pot after above_obj1.
            post_release_replay_done: configured number of source frames after
                both_released, retaining the demonstrated arm retreat.

        Returns:
            dict[str, torch.Tensor]: Maps signal name -> latched signal,
                bool tensor of shape (num_envs,).
        """
        prev_left_grasping = self._subtask_latch_left_grasping.clone()
        prev_right_motion_started = self._subtask_latch_right_motion_started.clone()
        prev_both_grasping = self._subtask_latch_both_grasping.clone()
        prev_pot_ready = self._subtask_latch_pot_ready.clone()
        prev_above_obj1 = self._subtask_latch_above_obj1.clone()
        prev_both_released = self._subtask_latch_both_released.clone()

        self._steps_since_both_released[prev_both_released] += 1

        right_arm = self.scene["right_arm"]
        right_link6_idx = right_arm.body_names.index("link_6")
        right_xyz = right_arm.data.body_pos_w.torch[:, right_link6_idx, :3]
        gate_just_opened = prev_left_grasping & ~self._right_motion_gate_was_open
        if gate_just_opened.any():
            self._right_eef_xyz_history[gate_just_opened] = (
                right_xyz[gate_just_opened]
                .unsqueeze(1)
                .expand(-1, self._right_motion_window_frames, -1)
            )
        oldest_right_xyz = self._right_eef_xyz_history[:, 0, :].clone()
        self._right_eef_xyz_history[:, :-1, :] = self._right_eef_xyz_history[:, 1:, :].clone()
        self._right_eef_xyz_history[:, -1, :] = right_xyz
        self._right_motion_gate_was_open |= prev_left_grasping
        right_motion_started_raw = (
            torch.linalg.norm(right_xyz - oldest_right_xyz, dim=-1)
            >= self._right_motion_delta_m
        )

        left_grasping_raw, right_grasping_raw = self.robot.is_grasping(
            normal_force_thresh=0.1, env_ids=None,
        )
        both_grasping_raw = left_grasping_raw & right_grasping_raw
        both_released_raw = ~left_grasping_raw & ~right_grasping_raw
        pot_ready_raw = self._check_pot_ready_raw()
        above_obj1_raw = self._check_obj0_above_obj1_raw()

        left_grasping_current = left_grasping_raw
        right_motion_started_current = (
            right_motion_started_raw
            & prev_left_grasping
            & ~prev_right_motion_started
        )
        both_grasping_current = both_grasping_raw & prev_right_motion_started
        pot_ready_current = pot_ready_raw & prev_both_grasping
        above_obj1_current = above_obj1_raw & prev_pot_ready
        both_released_current = (
            both_released_raw
            & prev_above_obj1
            & ~prev_both_released
        )
        post_release_replay_done_current = (
            (self._steps_since_both_released >= self._post_release_replay_steps)
            & prev_both_released
        )

        self._subtask_latch_left_grasping |= left_grasping_current
        self._subtask_latch_right_motion_started |= right_motion_started_current
        self._subtask_latch_both_grasping |= both_grasping_current
        self._subtask_latch_pot_ready |= pot_ready_current
        self._subtask_latch_above_obj1 |= above_obj1_current
        self._subtask_latch_both_released |= both_released_current
        self._subtask_latch_post_release_replay_done |= (
            post_release_replay_done_current
        )

        return {
            "left_grasping": self._subtask_latch_left_grasping.clone(),
            "right_motion_started": self._subtask_latch_right_motion_started.clone(),
            "both_grasping": self._subtask_latch_both_grasping.clone(),
            "pot_ready": self._subtask_latch_pot_ready.clone(),
            "above_obj1": self._subtask_latch_above_obj1.clone(),
            "both_released": self._subtask_latch_both_released.clone(),
            "post_release_replay_done": (
                self._subtask_latch_post_release_replay_done.clone()
            ),
        }

    def _check_pot_ready_raw(self) -> torch.Tensor:
        """Check pot/cooktop surface clearance while both arms grasp the pot.

        The vertical surfaces come from each asset's ``asset_size.json`` bounds:
        ``pot root Z + pot min Z`` and ``cooktop root Z + cooktop max Z``.
        Task randomization rotates these objects only about world Z, so their
        asset-frame vertical bounds remain their world-frame bottom and top.

        Returns:
            torch.Tensor: bool, shape (num_envs,).
        """
        pot = self.scene["pot"]
        cooktop = self.scene["cooktop"]
        pot_bottom_z = pot.data.root_pos_w.torch[:, 2] + self.pot_bottom_z_offset
        cooktop_top_z = cooktop.data.root_pos_w.torch[:, 2] + self.cooktop_top_z_offset
        has_clearance = (
            pot_bottom_z - cooktop_top_z
        ) >= self._pot_ready_bottom_clearance_m

        left_grasping, right_grasping = self.robot.is_grasping(
            normal_force_thresh=0.1, env_ids=None,
        )
        return has_clearance & (left_grasping & right_grasping)
    def _check_obj0_above_obj1_raw(self) -> torch.Tensor:
        """Return True where the pot is >=5 cm above the cooktop in Z and within 10 cm in XY.

        Returns:
            torch.Tensor: bool, shape (num_envs,).
        """
        pot = self.scene["pot"]
        cooktop = self.scene["cooktop"]

        pot_pos = pot.data.root_pos_w.torch
        cooktop_pos = cooktop.data.root_pos_w.torch

        above = (pot_pos[:, 2] - cooktop_pos[:, 2]) > 0.05
        aligned = torch.norm(pot_pos[:, :2] - cooktop_pos[:, :2], dim=-1) < 0.10

        return above & aligned

    def get_object_poses(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        """Return 4x4 pose matrices for the pot, cooktop, and fixed reference.

        Args:
            env_ids (Sequence[int] | None): Environment indices. If None, returns all envs.

        Returns:
            dict[str, torch.Tensor]: Maps object name -> pose, float tensor of shape (N, 4, 4).
        """
        if env_ids is None:
            env_ids = slice(None)

        object_poses = {}

        for obj_name in ["pot", "cooktop"]:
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

        # Object-independent joint-space subtasks use a pseudo-object anchored at
        # each environment origin. The Cartesian pose is carried for MimicGen's
        # bookkeeping, while YamMimicEnv executes the attached six-joint targets.
        origins = (
            self.scene.env_origins
            if isinstance(env_ids, slice)
            else self.scene.env_origins[env_ids]
        )
        n = origins.shape[0]
        identity_rot = torch.eye(3, device=self.device).unsqueeze(0).expand(n, -1, -1)
        object_poses["fixed_ref"] = PoseUtils.make_pose(origins, identity_rot)

        return object_poses


gym.register(
    id=MIMIC_TASK_ID,
    entry_point=make_put_pot_on_cooktop_mimic_env,
    disable_env_checker=True,
)
