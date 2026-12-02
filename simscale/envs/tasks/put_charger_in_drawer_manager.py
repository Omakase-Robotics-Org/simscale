"""PutChargerInDrawer task environment.

Three-stage bimanual task:
  Stage 1 (pick):  left arm grasps the charger and lifts it >= 5 cm above its initial height.
  Stage 2 (open):  at least one drawer's prismatic joint opens past 5 cm.
  Stage 3 (place): the charger is stably resting in a drawer cavity (height-based check, see
                   ``_charger_placed_in_drawer``) AND the left arm has released the charger.
                   Latches independently of whether the drawer is later closed.

Task success: all three stages latched AND every drawer joint is within
``drawer_closed_threshold_m`` of zero. Closing the drawer is folded into task
success rather than stage 3 so the placement act is credited the moment it happens.

Stage flags latch True once earned and are cleared on episode reset.
The reward credits full task success once. The stage weights contribute to q_score.
"""

import os
from typing import Any, Dict

import gymnasium as gym
import torch

from isaaclab.managers import SceneEntityCfg

from .yam_bimanual_env import YamBimanualEnv, make_task_env
from .put_charger_in_drawer_manager_cfg import TASK_NAME, PutChargerInDrawerManagerEnvCfg

# Stage-success thresholds are read from configs/tasks/put_charger_in_drawer.yaml (success:).
from simscale.utils.assets import load_asset_size
from simscale.utils.grasp import build_grasp_assists
from simscale.utils.task_logic import check_pick_success
from simscale.robot.yam import ROBOT
from simscale.robot.yam.action import YamActionLayout


def make_put_charger_in_drawer_env(**kwargs):
    """Factory: create a PutChargerInDrawer environment.

    Args:
        **kwargs: Forwarded to ``PutChargerInDrawerManager.__init__`` and ``make_task_env``.
            Success thresholds and consecutive-step requirements come from the exact
            mode/variant-resolved task YAML stored on ``cfg``.

    Returns:
        PutChargerInDrawerManager instance.
    """
    kwargs.setdefault("env_name", TASK_NAME)
    return make_task_env(PutChargerInDrawerManagerEnvCfg, PutChargerInDrawerManager, **kwargs)


class PutChargerInDrawerManager(YamBimanualEnv):
    """3-stage bimanual charger-in-drawer task environment."""

    def __init__(
        self,
        cfg: PutChargerInDrawerManagerEnvCfg,
        render_mode: str | None = None,
        **kwargs,
    ):
        """Initialize the PutChargerInDrawer environment.

        Args:
            cfg: Environment configuration.
            render_mode: Rendering mode passed to ManagerBasedRLEnv.
            **kwargs: Task-specific keyword arguments (see ``make_put_charger_in_drawer_env``).
        """
        # Mode and drawer thresholds come from cfg. Ignore any keyword overrides.
        kwargs.pop("is_evaluation_mode", None)
        kwargs.pop("drawer_open_threshold_m", None)
        kwargs.pop("drawer_closed_threshold_m", None)
        required_keys = {
            "charger_pick_height_m",
            "drawer_open_threshold_m",
            "drawer_closed_threshold_m",
            "placement_margin_m",
            "placement_stability_window_s",
            "placement_stability_tol_m",
            "pick_required_consecutive_steps",
            "open_required_consecutive_steps",
            "place_required_consecutive_steps",
        }
        success = cfg.task_settings("success", required=required_keys)
        self.charger_pick_height_m = float(success["charger_pick_height_m"])
        self.drawer_open_threshold_m = float(success["drawer_open_threshold_m"])
        self.drawer_closed_threshold_m = float(success["drawer_closed_threshold_m"])
        self.placement_margin_m = float(success["placement_margin_m"])
        self.placement_stability_window_s = float(success["placement_stability_window_s"])
        self.placement_stability_tol_m = float(success["placement_stability_tol_m"])
        self._pick_required = int(success["pick_required_consecutive_steps"])
        self._open_required = int(success["open_required_consecutive_steps"])
        self._place_required = int(success["place_required_consecutive_steps"])
        # Discard kwargs accepted by sibling task managers to avoid bubbling up to ManagerBasedRLEnv.
        kwargs.pop("pick_by_two_hands", None)
        kwargs.pop("check_gripper_release_for_ontop", None)
        kwargs.pop("check_gripper_release_for_hang", None)

        charger_usd_path = cfg.scene.charger.spawn.usd_path
        charger_size_info = load_asset_size(os.path.dirname(charger_usd_path))
        self.charger_height = float(charger_size_info["size"]["z"])
        self.charger_init_z = (
            ROBOT.table_position[2]
            + self.charger_height / 2.0
            + cfg.object_spawn_z_offset_m
        )

        # Drawer travel follows local +X. Cabinet width and height use Y and Z.
        cabinet_usd_path = cfg.scene.cabinet.spawn.usd_path
        cabinet_size_info = load_asset_size(os.path.dirname(cabinet_usd_path))
        self.cabinet_depth = float(cabinet_size_info["size"]["x"])
        self.cabinet_width = float(cabinet_size_info["size"]["y"])
        self.cabinet_height = float(cabinet_size_info["size"]["z"])
        self.cabinet_init_z = (
            ROBOT.table_position[2]
            + self.cabinet_height / 2.0
            + cfg.object_spawn_z_offset_m
        )

        # Used in the stage-3 "charger below cabinet top" condition.
        self._cabinet_half_height = self.cabinet_height / 2.0

        print(
            f"[INFO] Charger init Z: {self.charger_init_z:.4f} m "
            f"(charger height {self.charger_height:.4f} m)"
        )
        print(
            f"[INFO] Cabinet bbox (local frame): "
            f"x-depth={self.cabinet_depth:.3f} y-width={self.cabinet_width:.3f} "
            f"z-height={self.cabinet_height:.3f} m"
        )

        super().__init__(cfg, render_mode, **kwargs)

        # Runtime assist state is shared with other tasks. Reset once after construction so
        # charger/handle baseline friction is established even before the first user reset.
        self.grasp_assists = build_grasp_assists(self, cfg.grasp_assist)
        for assist in self.grasp_assists.values():
            assist.reset()
        self._prev_right_gripper_command = torch.full(
            (self.num_envs,),
            self.robot.spec.finger_open("right"),
            dtype=torch.float32,
            device=self.device,
        )
        # Prevent a just-released runtime joint from re-engaging on residual contact. A later
        # closing command explicitly re-arms that environment for a retry.
        self._right_handle_fixed_joint_release_blocked = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )

        drawer_joint_names = list(cfg.cabinet_descriptor.joint_names)
        cabinet = self.scene["cabinet"]
        missing_joint_names = [
            name for name in drawer_joint_names if name not in cabinet.joint_names
        ]
        if missing_joint_names:
            raise ValueError(
                "Cabinet prismatic joints discovered before spawn are missing from the "
                f"runtime articulation: {missing_joint_names}; runtime joints={cabinet.joint_names}"
            )
        self._drawer_joint_ids = torch.tensor(
            [cabinet.joint_names.index(name) for name in drawer_joint_names],
            dtype=torch.long,
            device=self.device,
        )

        self.is_evaluation_mode = getattr(cfg, "_mode", None) == "evaluation"

        num_envs = self.num_envs
        self.stage1_success = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.stage2_success = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.stage3_success = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self._prev_stage1_success = self.stage1_success.clone()
        self._prev_stage2_success = self.stage2_success.clone()
        self._prev_stage3_success = self.stage3_success.clone()

        self._consecutive_pick_steps = torch.zeros(num_envs, dtype=torch.int32, device=self.device)
        self._consecutive_open_steps = torch.zeros(num_envs, dtype=torch.int32, device=self.device)
        self._consecutive_place_steps = torch.zeros(num_envs, dtype=torch.int32, device=self.device)


        # Rolling ring buffer of charger world-Z values for the stage-3 stability check.
        # Sized from the resolved placement-stability duration and control frequency.
        self._placement_window_frames = max(
            1, int(round(self.placement_stability_window_s / float(self.step_dt)))
        )
        self._charger_z_history = torch.zeros(
            (num_envs, self._placement_window_frames),
            dtype=torch.float32,
            device=self.device,
        )
        # Shared circular write index; all envs write the same slot each step.
        self._charger_z_history_idx = 0
        # Per-env frames-since-reset counter; the stability check is gated until
        # the buffer has been filled at least once (>= _placement_window_frames frames).
        self._frames_since_reset = torch.zeros(num_envs, dtype=torch.int32, device=self.device)

        print("[INFO] PutChargerInDrawer manager initialized")
        print(
            f"[INFO] - Stage 1 (pick):  left arm grasps charger + lifts >= {self.charger_pick_height_m * 100:.1f} cm"
        )
        print(
            f"[INFO] - Stage 2 (open):  drawer opens >= {self.drawer_open_threshold_m * 100:.1f} cm (no grasp check)"
        )
        print("[INFO] - Stage 3 (place): charger stably placed in drawer cavity + left arm released")
        print(
            f"[INFO] - Task success:    all 3 stages latched + all drawers <= {self.drawer_closed_threshold_m * 100:.1f} cm"
        )
        print(
            f"[INFO] - Consecutive-step requirements: pick={self._pick_required}, open={self._open_required}, place={self._place_required}"
        )
        print(f"[INFO] - Evaluation mode: {self.is_evaluation_mode}")
        print("\033[93m[TASK PROGRESS] pick: False; open: False; place: False\033[0m")

    def _reset_task_progress(self, env_ids: torch.Tensor) -> None:
        """Clear this task's progress for the selected environments."""
        self.stage1_success[env_ids] = False
        self.stage2_success[env_ids] = False
        self.stage3_success[env_ids] = False
        self._prev_stage1_success[env_ids] = False
        self._prev_stage2_success[env_ids] = False
        self._prev_stage3_success[env_ids] = False
        self._consecutive_pick_steps[env_ids] = 0
        self._consecutive_open_steps[env_ids] = 0
        self._consecutive_place_steps[env_ids] = 0
        for assist in getattr(self, "grasp_assists", {}).values():
            assist.reset(env_ids)
        if hasattr(self, "_prev_right_gripper_command"):
            self._prev_right_gripper_command[env_ids] = self.robot.spec.finger_open(
                "right"
            )
            self._right_handle_fixed_joint_release_blocked[env_ids] = False
        # Clear charger-Z history; the stability gate will re-arm once the buffer refills.
        self._charger_z_history[env_ids] = 0.0
        self._frames_since_reset[env_ids] = 0

    def get_current_task_info(self) -> Dict[str, Any]:
        """Return task state for env 0, used for episode metadata and logging.

        Returns:
            Dictionary with charger/cabinet poses, drawer joint positions, and stage flags.
        """
        charger = self.scene["charger"]
        cabinet = self.scene["cabinet"]
        charger_pos = charger.data.root_pos_w.torch[0].cpu().numpy().tolist()
        cabinet_pos = cabinet.data.root_pos_w.torch[0].cpu().numpy().tolist()
        joint_pos = cabinet.data.joint_pos.torch[0, self._drawer_joint_ids].cpu().numpy().tolist()
        s1 = bool(self.stage1_success[0].item())
        s2 = bool(self.stage2_success[0].item())
        s3 = bool(self.stage3_success[0].item())
        task_success = bool(self.get_task_success()[0].item())
        return {
            "charger_position": charger_pos,
            "cabinet_position": cabinet_pos,
            "drawer_joint_pos_m": joint_pos,
            "intermediate_success": {
                "pick": s1,
                "open": s2,
                "place": s3,
                "task_success": task_success,
            },
        }

    def get_task_success(self) -> torch.Tensor:
        """Return True per env when all three stages are latched AND the drawer is closed.

        Stage 3 latches on placement independently of drawer state; the closed-drawer
        requirement is folded here so the episode terminates only after the full sequence.

        Returns:
            torch.Tensor: Boolean tensor of shape (num_envs,).
        """
        cabinet = self.scene["cabinet"]
        drawer_joint_pos = cabinet.data.joint_pos.torch[:, self._drawer_joint_ids]
        max_drawer_pos_abs = drawer_joint_pos.abs().max(dim=-1).values
        all_closed = max_drawer_pos_abs < self.drawer_closed_threshold_m
        return self.stage1_success & self.stage2_success & self.stage3_success & all_closed

    def _update_charger_z_history(self) -> None:
        """Append the current charger world-Z to the rolling ring buffer.

        Uses a shared write index so all envs write to the same slot each step.
        Increments the per-env frames-since-reset counter (saturated at window size).
        """
        charger = self.scene["charger"]
        charger_z = charger.data.root_pos_w.torch[:, 2]
        self._charger_z_history[:, self._charger_z_history_idx] = charger_z
        self._charger_z_history_idx = (
            self._charger_z_history_idx + 1
        ) % self._placement_window_frames
        # Cap the counter once the placement window is full.
        not_full = self._frames_since_reset < self._placement_window_frames
        self._frames_since_reset[not_full] += 1

    def _charger_placed_in_drawer(self) -> torch.Tensor:
        """Return True (per env) when the charger is stably resting inside a drawer.

        Three height-based conditions on the charger world-Z and cabinet pose:
          (1) charger_z > charger_init_z + configured placement margin: clears the table state.
          (2) charger_z < cabinet_top_z: excludes on-top-of-cabinet state.
          (3) max(z) - min(z) over the configured stability window is within the configured
              tolerance: excludes falling, bouncing, or being carried.
              Only active once the ring buffer has been fully populated.

        Caller AND-s with "left arm released" to complete the stage-3 check.

        Returns:
            torch.Tensor: Boolean tensor of shape (num_envs,).
        """
        charger = self.scene["charger"]
        cabinet = self.scene["cabinet"]
        charger_z = charger.data.root_pos_w.torch[:, 2]

        cabinet_top_z = cabinet.data.root_pos_w.torch[:, 2] + self._cabinet_half_height
        height_above_init = charger_z > (self.charger_init_z + self.placement_margin_m)
        height_below_top = charger_z < cabinet_top_z

        window_max = self._charger_z_history.max(dim=1).values
        window_min = self._charger_z_history.min(dim=1).values
        history_filled = self._frames_since_reset >= self._placement_window_frames
        height_stable = history_filled & (
            (window_max - window_min) <= self.placement_stability_tol_m
        )

        return height_above_init & height_below_top & height_stable

    def update_stage_success(self):
        """Evaluate and latch the three stage-success flags after each step.

        Stage 1 needs ``_pick_required`` consecutive pick-success steps before latching.
        Stage 2 is only checked once stage 1 has latched (any cause of drawer opening counts).
        Stage 3 is only checked once stage 2 has latched; requires stable placement + release.
        """
        # Keep the charger-Z ring buffer current every step for the stage-3 stability gate.
        self._update_charger_z_history()

        cabinet = self.scene["cabinet"]
        joint_pos = cabinet.data.joint_pos.torch[:, self._drawer_joint_ids]
        max_drawer_open = joint_pos.abs().max(dim=-1).values

        # Stage 1: left arm picks charger above the resolved lift threshold.
        pick_success = check_pick_success(
            self,
            SceneEntityCfg("charger"),
            init_obj_height=self.charger_init_z,
            pick_threshold=self.charger_pick_height_m,
            check_contact=True,
            pick_arm="left",
            grasp=self.robot,
        )
        mask_increment_pick = pick_success & ~self.stage1_success
        mask_reset_pick = ~pick_success & ~self.stage1_success
        self._consecutive_pick_steps[mask_increment_pick] += 1
        self._consecutive_pick_steps[mask_reset_pick] = 0
        self.stage1_success |= self._consecutive_pick_steps >= self._pick_required

        # Stage 2: any drawer opens past the threshold (no grasp requirement).
        if torch.any(self.stage1_success & ~self.stage2_success):
            mask_check_open = self.stage1_success & ~self.stage2_success
            open_success = max_drawer_open > self.drawer_open_threshold_m
            mask_increment_open = open_success & mask_check_open
            mask_reset_open = ~open_success & mask_check_open
            self._consecutive_open_steps[mask_increment_open] += 1
            self._consecutive_open_steps[mask_reset_open] = 0
            self.stage2_success |= self._consecutive_open_steps >= self._open_required

        # Stage 3: charger stably placed in an open drawer + left arm released.
        # The drawer-closed requirement is intentionally deferred to get_task_success()
        # so the placement act is credited independently of the close-the-drawer motion.
        if torch.any(self.stage2_success & ~self.stage3_success):
            mask_check_place = self.stage2_success & ~self.stage3_success
            placed = self._charger_placed_in_drawer()
            left_grasping_charger, _ = self.robot.is_grasping()
            place_success = placed & (~left_grasping_charger)
            mask_increment_place = place_success & mask_check_place
            mask_reset_place = ~place_success & mask_check_place
            self._consecutive_place_steps[mask_increment_place] += 1
            self._consecutive_place_steps[mask_reset_place] = 0
            self.stage3_success |= self._consecutive_place_steps >= self._place_required

        # Log stage transitions in yellow.
        changed = (
            torch.any(self.stage1_success != self._prev_stage1_success)
            or torch.any(self.stage2_success != self._prev_stage2_success)
            or torch.any(self.stage3_success != self._prev_stage3_success)
        )
        if changed:
            for env_idx in range(self.num_envs):
                if (
                    self.stage1_success[env_idx] != self._prev_stage1_success[env_idx]
                    or self.stage2_success[env_idx] != self._prev_stage2_success[env_idx]
                    or self.stage3_success[env_idx] != self._prev_stage3_success[env_idx]
                ):
                    print(
                        f"\033[93m[TASK PROGRESS] Env {env_idx}: "
                        f"pick: {self.stage1_success[env_idx].item()}; "
                        f"open: {self.stage2_success[env_idx].item()}; "
                        f"place: {self.stage3_success[env_idx].item()}\033[0m"
                    )
        self._prev_stage1_success = self.stage1_success.clone()
        self._prev_stage2_success = self.stage2_success.clone()
        self._prev_stage3_success = self.stage3_success.clone()

    def step(self, actions):
        """Step the environment with grasp assistance and per-episode success labeling.

        Pre-step stage flags are cached before IsaacLab's internal auto-reset so terminated
        environments retain their final episode values in ``info["success"]``.

        Args:
            actions: Action tensor for all environments.

        Returns:
            Tuple of (obs, reward, terminated, truncated, info).
        """
        # Cache before super().step() so auto-reset doesn't clear the flags prematurely.
        pre_step_stage1 = self.stage1_success.clone()
        pre_step_stage2 = self.stage2_success.clone()
        pre_step_stage3 = self.stage3_success.clone()

        # A fixed joint must be removed before an opening command reaches physics. Friction
        # mechanisms, when configured instead, retain their task-completion release rule.
        self._release_fixed_handle_assist_before_opening(actions)

        obs, reward, terminated, truncated, info = super().step(actions)

        # q_score uses pre-step latched flags (0.3/0.4/0.3 weighting).
        q_score = (
            0.3 * pre_step_stage1.float()
            + 0.4 * pre_step_stage2.float()
            + 0.3 * pre_step_stage3.float()
        )

        if hasattr(self, "reset_buf") and torch.any(self.reset_buf):
            reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
            self.reset_success_check(reset_env_ids)

        self.update_stage_success()

        # Drive the re-armable handle assist. A dynamic fixed-joint assist resolves the moving
        # drawer body touched by both fingers; other mechanisms ignore that optional index.
        # Once the charger is placed, the drawer is closed, and the gripper is released, disable
        # the assist so open fingers cannot drag the completed drawer back open.
        current_success = self.get_task_success()
        _, right_grasping_handle = self.robot.is_grasping(target_object="cabinet")
        handle_assist = self.grasp_assists.get("right_handle")
        if handle_assist is not None:
            right_grasped_drawer_index = None
            if getattr(handle_assist, "uses_dynamic_target_links", False):
                right_grasped_drawer_index = self.robot.right_arm.grasped_body_index(
                    target_object="cabinet"
                )
            handle_assist.update(
                engage=(
                    right_grasping_handle
                    & ~self._right_handle_fixed_joint_release_blocked
                ),
                disable=current_success & ~right_grasping_handle,
                target_body_indices=right_grasped_drawer_index,
            )

        # The termination manager retains its per-term result across auto-reset.
        # Its task-success term includes the drawer position at the terminal step.
        final_success = current_success
        if "task_success" in self.termination_manager.active_terms:
            final_success = torch.where(
                terminated | truncated, self.termination_manager.get_term("task_success"), current_success
            )

        current_q_score = (
            0.3 * self.stage1_success.float()
            + 0.4 * self.stage2_success.float()
            + 0.3 * self.stage3_success.float()
        )
        any_done = terminated | truncated
        final_q_score = torch.where(any_done, q_score, current_q_score)

        info["stage1_success"] = self.stage1_success
        info["stage2_success"] = self.stage2_success
        info["stage3_success"] = self.stage3_success
        info["success"] = final_success
        info["q_score"] = final_q_score
        return obs, reward, terminated, truncated, info

    def _release_fixed_handle_assist_before_opening(self, actions) -> None:
        """Delete a handle joint before applying an opening right-gripper command.

        This hook is inactive for friction mechanisms. After a fixed-joint release, residual
        finger contact cannot immediately recreate the joint; a later closing command clears
        the per-environment block and permits a new grasp (possibly of another drawer).
        """
        handle_assist = self.grasp_assists.get("right_handle")
        if not getattr(handle_assist, "release_before_gripper_opening", False):
            return
        if isinstance(actions, torch.Tensor):
            action_tensor = actions.to(self.device)
        else:
            action_tensor = torch.as_tensor(
                actions, dtype=torch.float32, device=self.device
            )
        right_command = action_tensor[:, YamActionLayout.RIGHT_GRIPPER]
        opening = right_command < (self._prev_right_gripper_command - 1.0e-6)
        closing = right_command > (self._prev_right_gripper_command + 1.0e-6)
        self._right_handle_fixed_joint_release_blocked[closing] = False

        release_now = opening & handle_assist.engaged
        if torch.any(release_now):
            handle_assist.update(
                engage=torch.zeros(
                    self.num_envs, dtype=torch.bool, device=self.device
                ),
                disable=release_now,
            )
        # Opening also cancels a not-yet-engaged delayed grasp candidate. Keep the block until
        # a later closing command explicitly starts a new attempt.
        self._right_handle_fixed_joint_release_blocked |= opening
        self._prev_right_gripper_command.copy_(right_command)

    def reset(self, warm_up: bool = True, seed=None, env_ids=None, options=None):
        """Reset the environment and clear all stage tracking state.

        Args:
            warm_up: Run sim steps + render after reset. Set False when calling from an RPC server.
            seed: RNG seed forwarded to the base env.
            env_ids: Specific environment indices to reset; None resets all.
            options: Extra reset options forwarded to the base env.

        Returns:
            obs_dict: Observation dictionary.
            extras: Extra info dictionary.
        """
        # Reset only the selected environments so concurrent trajectories keep
        # their stage progress during parallel generation.
        self.reset_success_check(env_ids)
        obs_dict, extras = super().reset(
            warm_up=warm_up, seed=seed, env_ids=env_ids, options=options
        )
        print(
            f"\033[93m[TASK PROGRESS] All {self.num_envs} env(s) reset "
            f"(pick: False; open: False; place: False)\033[0m"
        )
        return obs_dict, extras


# Register with gymnasium AFTER the class is defined.
gym.register(
    id=TASK_NAME,
    entry_point="simscale.envs.tasks.put_charger_in_drawer_manager:make_put_charger_in_drawer_env",
)
