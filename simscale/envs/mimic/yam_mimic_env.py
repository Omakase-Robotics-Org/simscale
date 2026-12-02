"""Shared MimicGen embodiment base for the YAM bimanual robot.

The IsaacLab Mimic interface mixes two concerns: embodiment methods (eef pose <->
joint action, via FK/IK) and task methods (subtask signals, object poses). The
embodiment methods are identical for every YAM task, so they live here once;
task envs subclass this and implement only the task methods
(``get_subtask_term_signals`` and ``get_object_poses``).
"""

from collections.abc import Sequence
from typing import Protocol

import torch
import warp as wp

import isaaclab.utils.math as PoseUtils
from isaaclab.envs import ManagerBasedRLMimicEnv
from isaaclab.utils.math import subtract_frame_transforms

from simscale.utils.jparse_ik import compute_ik_jparse
from simscale.robot.yam import YamActionLayout

class ActionRequest(Protocol):
    """Inputs and error status for one environment's batched IK request."""

    env_id: int
    target_eef_pose_dict: dict[str, torch.Tensor]
    gripper_action_dict: dict[str, torch.Tensor]
    action_noise_dict: dict[str, float] | None
    error: Exception | None


_SOURCE_JOINT_LIMIT_TOLERANCE_RAD = 1.0e-4


class YamMimicEnv(ManagerBasedRLMimicEnv):
    """YAM bimanual embodiment implementation of the IsaacLab Mimic API.

    Provides the robot-kinematics half of the Mimic interface (eef pose, target-pose
    -> joint action via J-PARSE IK, and the inverse), shared by every YAM MimicGen
    task. Assumes the bimanual 6-DOF + 1-gripper layout (action format
    ``[left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)]``) and the two
    scene arms ``"left_arm"`` / ``"right_arm"``.
    """

    EEF_BODY_NAME = "link_6"

    @classmethod
    def _get_eef_body_idx(cls, arm) -> int:
        """Return the body index of the wrist frame used for FK and IK."""
        try:
            return arm.body_names.index(cls.EEF_BODY_NAME)
        except ValueError as exc:
            raise RuntimeError(
                f"YAM end-effector body {cls.EEF_BODY_NAME!r} was not found; "
                f"available bodies: {arm.body_names}"
            ) from exc

    def get_robot_eef_pose(self, eef_name: str, env_ids: Sequence[int] | None = None) -> torch.Tensor:
        """Return the current ``link_6`` wrist pose as a homogeneous transform.

        Args:
            eef_name (str): ``"left_arm"`` or ``"right_arm"``.
            env_ids (Sequence[int] | None): Environment indices. If None, returns all envs.

        Returns:
            torch.Tensor: float, shape (N, 4, 4) end-effector pose matrices.
        """
        if env_ids is None:
            env_ids = slice(None)

        arm = self.scene["left_arm"] if eef_name == "left_arm" else self.scene["right_arm"]

        eef_body_idx = self._get_eef_body_idx(arm)
        eef_pose_w = arm.data.body_link_pose_w.torch[:, eef_body_idx]  # (num_envs, 7)

        if isinstance(env_ids, slice):
            eef_pos = eef_pose_w[:, :3]
            eef_quat = eef_pose_w[:, 3:]
        else:
            eef_pos = eef_pose_w[env_ids, :3]
            eef_quat = eef_pose_w[env_ids, 3:]

        return PoseUtils.make_pose(eef_pos, PoseUtils.matrix_from_quat(eef_quat))

    def target_eef_pose_to_action(
        self,
        target_eef_pose_dict: dict,
        gripper_action_dict: dict,
        action_noise_dict: dict | None = None,
        env_id: int = 0,
    ) -> torch.Tensor:
        """Convert target ``link_6`` poses and gripper commands to a 14-dim joint action.

        Uses J-PARSE differential IK to solve for ordinary EEF waypoints. An
        opt-in waypoint may carry ``mimic_joint_position_target`` metadata; that
        arm then receives the validated source joint target directly, bypassing IK.

        Args:
            target_eef_pose_dict (dict): Maps arm name -> target ``link_6`` pose,
                float tensor of shape (4, 4).
            gripper_action_dict (dict): Maps arm name -> scalar gripper action.
            action_noise_dict (dict | None): Optional per-arm joint-position noise magnitude.
            env_id (int): Environment index (single-env generation assumed).

        Returns:
            torch.Tensor: float, shape (14,), layout
                ``[left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)]``.
        """
        device = self.device

        left_arm = self.scene["left_arm"]
        right_arm = self.scene["right_arm"]

        left_joint_pos = left_arm.data.joint_pos.torch[env_id, :6].clone()
        right_joint_pos = right_arm.data.joint_pos.torch[env_id, :6].clone()

        if "left_arm" in target_eef_pose_dict:
            target_pose = target_eef_pose_dict["left_arm"]
            source_joint_target = getattr(target_pose, "mimic_joint_position_target", None)
            if source_joint_target is not None:
                left_joint_pos = self._validate_source_joint_target(
                    left_arm, source_joint_target, "left_arm", env_id
                )
            else:
                if target_pose.dim() == 2:
                    target_pose = target_pose.unsqueeze(0)
                left_joint_pos = self._compute_ik(
                    arm=left_arm,
                    target_pose=target_pose[0],
                    initial_joint_pos=left_joint_pos,
                    env_id=env_id,
                )

        if "right_arm" in target_eef_pose_dict:
            target_pose = target_eef_pose_dict["right_arm"]
            source_joint_target = getattr(target_pose, "mimic_joint_position_target", None)
            if source_joint_target is not None:
                right_joint_pos = self._validate_source_joint_target(
                    right_arm, source_joint_target, "right_arm", env_id
                )
            else:
                if target_pose.dim() == 2:
                    target_pose = target_pose.unsqueeze(0)
                right_joint_pos = self._compute_ik(
                    arm=right_arm,
                    target_pose=target_pose[0],
                    initial_joint_pos=right_joint_pos,
                    env_id=env_id,
                )

        left_gripper = gripper_action_dict.get("left_arm", torch.zeros(1, device=device))
        right_gripper = gripper_action_dict.get("right_arm", torch.zeros(1, device=device))

        if not isinstance(left_gripper, torch.Tensor):
            left_gripper = torch.tensor([left_gripper], dtype=torch.float32, device=device)
        if not isinstance(right_gripper, torch.Tensor):
            right_gripper = torch.tensor([right_gripper], dtype=torch.float32, device=device)

        if left_gripper.dim() > 0:
            left_gripper = left_gripper.flatten()[:1]
        if right_gripper.dim() > 0:
            right_gripper = right_gripper.flatten()[:1]

        action = torch.cat([left_joint_pos, left_gripper, right_joint_pos, right_gripper], dim=0)

        if action_noise_dict is not None:
            left_has_joint_target = getattr(
                target_eef_pose_dict.get("left_arm"), "mimic_joint_position_target", None
            ) is not None
            right_has_joint_target = getattr(
                target_eef_pose_dict.get("right_arm"), "mimic_joint_position_target", None
            ) is not None
            if (
                "left_arm" in action_noise_dict
                and action_noise_dict["left_arm"] > 0
                and not left_has_joint_target
            ):
                action[YamActionLayout.LEFT_ARM] += action_noise_dict["left_arm"] * torch.randn(6, device=device)
            if (
                "right_arm" in action_noise_dict
                and action_noise_dict["right_arm"] > 0
                and not right_has_joint_target
            ):
                action[YamActionLayout.RIGHT_ARM] += action_noise_dict["right_arm"] * torch.randn(6, device=device)

        return action

    def target_eef_pose_to_action_batch(self, requests: Sequence["ActionRequest"]) -> torch.Tensor:
        """Convert a tick of independent environment requests in one tensor batch.

        Cartesian arms share one SVD; explicit joint waypoints retain their
        authored-limit validator. Noise is drawn in request/arm order, exactly
        as in the scalar path, then applied in a batch. Task subclasses can opt
        into explicit-target noise and post-noise saturation using the two class
        flags below. Failed rows hold the previous command until their generator
        receives the original validation error at the queue barrier.

        Args:
            requests (Sequence[ActionRequest]): Nonempty sequence of pose,
                gripper and action-noise requests for distinct environment IDs.
                Requests are processed in sequence order; invalid rows receive
                an exception in their ``error`` field.

        Returns:
            torch.Tensor: Float32 joint/gripper commands of shape (len(requests),
            14), on the environment device and in request order.
        """
        from simscale.utils.jparse_ik import jparse_pseudo_inverse_batch

        ids = torch.tensor([r.env_id for r in requests], device=self.device, dtype=torch.long)
        count = len(requests)
        actions = torch.zeros((count, 14), device=self.device)
        limits = torch.stack([self.scene[name].data.joint_pos_limits.torch[ids, :6]
                              for name in ("left_arm", "right_arm")], dim=1)
        parts, keys = [], []
        explicit = [[False, False] for _ in requests]
        for side, name in enumerate(("left_arm", "right_arm")):
            arm = self.scene[name]
            offset = side * 7
            actions[:, offset:offset+6] = arm.data.joint_pos.torch[ids, :6]
            actions[:, offset+6] = torch.stack([
                torch.as_tensor(r.gripper_action_dict.get(name, 0.), device=self.device,
                                dtype=actions.dtype).reshape(-1)[0] for r in requests])
            direct_rows, direct_targets, active_rows = [], [], []
            for row, request in enumerate(requests):
                pose = request.target_eef_pose_dict.get(name)
                if pose is None:
                    continue
                target = getattr(pose, "mimic_joint_position_target", None)
                if target is None:
                    active_rows.append(row)
                    continue
                explicit[row][side] = True
                target = target.to(device=self.device, dtype=torch.float32).flatten()
                if target.shape != (6,):
                    request.error = ValueError(f"Expected six joint targets for {name}, got {tuple(target.shape)}")
                    continue
                direct_rows.append(row)
                direct_targets.append(target)
            if direct_rows:
                targets = torch.stack(direct_targets)
                bounds = limits[direct_rows, side]
                invalid = (~torch.isfinite(targets)).any(-1) | (
                    (targets < bounds[..., 0] - _SOURCE_JOINT_LIMIT_TOLERANCE_RAD) |
                    (targets > bounds[..., 1] + _SOURCE_JOINT_LIMIT_TOLERANCE_RAD)).any(-1)
                for bad in invalid.nonzero(as_tuple=False).flatten().tolist():
                    requests[direct_rows[bad]].error = ValueError(
                        f"Source joint target for {name} contains non-finite values or violates current USD limits")
                actions[direct_rows, offset:offset+6] = targets.clamp(bounds[..., 0], bounds[..., 1])
            if not active_rows:
                continue
            active_ids = ids[active_rows]
            targets = torch.stack([requests[row].target_eef_pose_dict[name].reshape(4, 4) for row in active_rows])
            base = arm.data.root_pose_w.torch[active_ids]
            body_id = self._get_eef_body_idx(arm)
            jac_id = body_id - 1 if arm.is_fixed_base else body_id
            pose = arm.data.body_pose_w.torch[active_ids, body_id]
            pos, quat = subtract_frame_transforms(base[:, :3], base[:, 3:7], pose[:, :3], pose[:, 3:7])
            goal_pos, goal_quat = subtract_frame_transforms(
                base[:, :3], base[:, 3:7], targets[:, :3, 3], PoseUtils.quat_from_matrix(targets[:, :3, :3]))
            pos_error, rot_error = PoseUtils.compute_pose_error(
                pos, quat, goal_pos, goal_quat, rot_error_type="axis_angle")
            hold = ((goal_pos - pos).norm(dim=-1) < 1e-3) & (
                PoseUtils.quat_error_magnitude(goal_quat, quat) < 1e-3)
            jac = wp.to_torch(arm.root_view.get_jacobians())[active_ids, jac_id, :, :6]
            parts.append((jac, torch.cat((pos_error, rot_error), dim=-1),
                          arm.data.joint_pos.torch[active_ids, :6], limits[active_rows, side], hold))
            keys.append((active_rows, offset))
        if parts:
            jac, delta, joints, bounds, hold = [torch.cat(items) for items in zip(*parts)]
            correction = (jparse_pseudo_inverse_batch(jac) @ delta.double().unsqueeze(-1)).squeeze(-1)
            commands = (joints + correction.to(joints.dtype)).clamp(bounds[..., 0], bounds[..., 1])
            commands = torch.where(hold[:, None], joints, commands)
            begin = 0
            for rows, offset in keys:
                actions[rows, offset:offset+6] = commands[begin:begin+len(rows)]
                begin += len(rows)
        include_explicit = getattr(self, "_batch_noise_explicit_targets", False)
        clip_noise = getattr(self, "_batch_noise_clip", False)
        joint_actions = torch.stack((actions[:, :6], actions[:, 7:13]), dim=1)
        if clip_noise:
            invalid = (~torch.isfinite(joint_actions)).any(dim=(1, 2)) | (
                (joint_actions < limits[..., 0] - 1e-6) |
                (joint_actions > limits[..., 1] + 1e-6)).any(dim=(1, 2))
            for row in invalid.nonzero(as_tuple=False).flatten().tolist():
                requests[row].error = ValueError("Nominal command exceeds authored joint limits or is non-finite")
            joint_actions = joint_actions.clamp(limits[..., 0], limits[..., 1])
        noise = torch.zeros_like(joint_actions)
        for row, request in enumerate(requests):
            if request.error is not None:
                continue
            for side, name in enumerate(("left_arm", "right_arm")):
                sigma = (request.action_noise_dict or {}).get(name, 0.)
                if sigma and sigma > 0 and (include_explicit or not explicit[row][side]):
                    noise[row, side] = sigma * torch.randn(6, device=self.device)
        joint_actions = joint_actions + noise
        if clip_noise:
            joint_actions = joint_actions.clamp(limits[..., 0], limits[..., 1])
            invalid = (~torch.isfinite(joint_actions)).any(dim=(1, 2))
            for row in invalid.nonzero(as_tuple=False).flatten().tolist():
                requests[row].error = ValueError("Non-finite noisy command")
        actions[:, :6], actions[:, 7:13] = joint_actions[:, 0], joint_actions[:, 1]
        for row, request in enumerate(requests):
            if request.error is not None:
                actions[row] = self.action_manager.action[request.env_id]
        return actions

    @staticmethod
    def _validate_source_joint_target(arm, target, eef_name: str, env_id: int) -> torch.Tensor:
        """Validate and return a six-joint source target, snapping limit-scale noise."""
        target = target.to(device=arm.device, dtype=torch.float32).flatten()
        if target.shape != (6,):
            raise ValueError(
                f"Expected six joint targets for {eef_name}, got shape {tuple(target.shape)}"
            )
        if not torch.isfinite(target).all():
            raise ValueError(f"Source joint target for {eef_name} contains non-finite values")

        limits = arm.data.joint_pos_limits.torch[env_id, :6, :]
        lower_limits = limits[:, 0]
        upper_limits = limits[:, 1]
        outside_limits = (
            (target < lower_limits - _SOURCE_JOINT_LIMIT_TOLERANCE_RAD)
            | (target > upper_limits + _SOURCE_JOINT_LIMIT_TOLERANCE_RAD)
        )
        if outside_limits.any():
            bad_indices = torch.nonzero(outside_limits, as_tuple=False).flatten().tolist()
            raise ValueError(
                f"Source joint target for {eef_name} violates current USD limits by more than "
                f"{_SOURCE_JOINT_LIMIT_TOLERANCE_RAD:.1e} rad at joints {bad_indices}; "
                "refusing to clamp an incompatible exact-replay target"
            )
        # Source observations can drift infinitesimally beyond an authored limit because of
        # float32/physics noise. Values admitted by the tolerance are commanded at the exact
        # limit so no out-of-range target reaches the articulation controller.
        return torch.clamp(target, min=lower_limits, max=upper_limits).clone()

    def _compute_ik(
        self,
        arm,
        target_pose: torch.Tensor,
        initial_joint_pos: torch.Tensor,
        env_id: int,
    ) -> torch.Tensor:
        """Compute one-step J-PARSE IK for ``link_6`` toward ``target_pose``.

        J-PARSE selectively dampens only near-singular Jacobian directions
        (identified via SVD), maintaining full-speed motion elsewhere.
        Assumes ``num_envs=1`` for MimicGen data generation.

        Args:
            arm (Articulation): Articulation object for the robot arm.
            target_pose (torch.Tensor): float, shape (4, 4), target ``link_6`` pose in the world frame.
            initial_joint_pos (torch.Tensor): float, shape (6,), current joint positions
                (returned unchanged if already at target).
            env_id (int): Environment index.

        Returns:
            torch.Tensor: float, shape (6,), desired joint positions clamped to USD joint limits.
        """
        base_pose_w = arm.data.root_pose_w.torch[env_id]
        base_pos_w = base_pose_w[:3].unsqueeze(0)
        base_quat_w = base_pose_w[3:7].unsqueeze(0)

        eef_body_idx = self._get_eef_body_idx(arm)
        eef_jacobi_idx = eef_body_idx - 1 if arm.is_fixed_base else eef_body_idx
        joint_ids = list(range(6))

        ee_pose_w = arm.data.body_pose_w.torch[env_id, eef_body_idx]
        ee_pos_w = ee_pose_w[:3].unsqueeze(0)
        ee_quat_w = ee_pose_w[3:7].unsqueeze(0)
        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            base_pos_w, base_quat_w, ee_pos_w, ee_quat_w
        )

        target_pos_w = target_pose[:3, 3].unsqueeze(0)
        target_rot_w = target_pose[:3, :3].unsqueeze(0)
        target_quat_w = PoseUtils.quat_from_matrix(target_rot_w)
        target_pos_b, target_quat_b = subtract_frame_transforms(
            base_pos_w, base_quat_w, target_pos_w, target_quat_w
        )

        # A seated wrist can still have substantial angular error. Do not skip
        # orientation correction merely because its position is already close.
        if (torch.norm(target_pos_b - ee_pos_b) < 1e-3
                and torch.all(PoseUtils.quat_error_magnitude(target_quat_b, ee_quat_b) < 1e-3)):
            return initial_joint_pos.clone()

        jacobians_full = wp.to_torch(arm.root_view.get_jacobians())
        jacobian = jacobians_full[env_id : env_id + 1, eef_jacobi_idx, :, joint_ids]  # (1, 6, 6)
        joint_pos = arm.data.joint_pos.torch[env_id : env_id + 1, joint_ids]                # (1, 6)

        joint_pos_des = compute_ik_jparse(
            ee_pos_b, ee_quat_b,
            target_pos_b, target_quat_b,
            jacobian, joint_pos,
        )

        joint_limits = arm.data.joint_pos_limits.torch[env_id, :6, :]  # (6, 2)
        return torch.clamp(joint_pos_des[0], min=joint_limits[:, 0], max=joint_limits[:, 1])

    def action_to_target_eef_pose(self, action: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return current end-effector poses as the effective targets for an applied action.

        Args:
            action (torch.Tensor): The action tensor already applied to the sim.

        Returns:
            dict[str, torch.Tensor]: Maps arm name -> pose, float tensor of shape (N, 4, 4).
        """
        return {
            "left_arm": self.get_robot_eef_pose("left_arm", env_ids=None),
            "right_arm": self.get_robot_eef_pose("right_arm", env_ids=None),
        }

    def actions_to_gripper_actions(self, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        """Extract per-arm gripper action columns from an action tensor.

        Args:
            actions (torch.Tensor): float, shape (T, 14) (single env) or (B, T, 14) (batched).

        Returns:
            dict[str, torch.Tensor]: Maps arm name -> gripper action column,
                shape (T, 1) or (B, T, 1).
        """
        lg, rg = YamActionLayout.LEFT_GRIPPER, YamActionLayout.RIGHT_GRIPPER
        if actions.dim() == 2:
            return {"left_arm": actions[:, lg:lg + 1], "right_arm": actions[:, rg:rg + 1]}
        return {"left_arm": actions[:, :, lg:lg + 1], "right_arm": actions[:, :, rg:rg + 1]}
