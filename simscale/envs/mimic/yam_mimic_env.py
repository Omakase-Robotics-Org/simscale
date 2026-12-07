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
from simscale.robot.binding import action_columns, arm_asset, arm_joint_ids, env_robot_spec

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
    task. Arm articulations, joints and the end-effector link come from the robot
    specification (:mod:`simscale.robot.binding`); for YAM the action is
    ``[left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)]`` over the two
    scene arms ``"left_arm"`` / ``"right_arm"``.
    """

    def _spec(self):
        return env_robot_spec(self)

    def _get_eef_body_idx(self, arm, eef_name: str) -> int:
        """Return the body index of the wrist frame used for FK and IK."""
        link = self._spec().eef_link(eef_name)
        try:
            return arm.body_names.index(link)
        except ValueError as exc:
            raise RuntimeError(
                f"End-effector body {link!r} for {eef_name} was not found; "
                f"available bodies: {arm.body_names}"
            ) from exc

    def get_robot_eef_pose(self, eef_name: str, env_ids: Sequence[int] | None = None) -> torch.Tensor:
        """Return the current end-effector (``spec.eef_link``) pose as a homogeneous transform.

        Args:
            eef_name (str): ``"left_arm"`` or ``"right_arm"``.
            env_ids (Sequence[int] | None): Environment indices. If None, returns all envs.

        Returns:
            torch.Tensor: float, shape (N, 4, 4) end-effector pose matrices.
        """
        if env_ids is None:
            env_ids = slice(None)

        arm = arm_asset(self, eef_name)

        eef_body_idx = self._get_eef_body_idx(arm, eef_name)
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
        """Convert target end-effector poses and gripper commands to a joint action.

        Uses J-PARSE differential IK to solve for ordinary EEF waypoints. An
        opt-in waypoint may carry ``mimic_joint_position_target`` metadata; that
        arm then receives the validated source joint target directly, bypassing IK.

        Args:
            target_eef_pose_dict (dict): Maps arm name -> target end-effector pose,
                float tensor of shape (4, 4).
            gripper_action_dict (dict): Maps arm name -> scalar gripper action.
            action_noise_dict (dict | None): Optional per-arm joint-position noise magnitude.
            env_id (int): Environment index (single-env generation assumed).

        Returns:
            torch.Tensor: float, shape (spec.action_dim,), laid out by
                :func:`simscale.robot.binding.action_columns` (YAM:
                ``[left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)]``).
        """
        device = self.device
        spec = self._spec()
        action = torch.zeros(spec.action_dim, device=device)
        for arm_name, (arm_slice, gripper_idx) in action_columns(spec).items():
            arm = arm_asset(self, arm_name)
            joint_pos = arm.data.joint_pos.torch[env_id, arm_joint_ids(self, arm_name)].clone()
            target_pose = target_eef_pose_dict.get(arm_name)
            has_joint_target = False
            if target_pose is not None:
                source_joint_target = getattr(target_pose, "mimic_joint_position_target", None)
                if source_joint_target is not None:
                    has_joint_target = True
                    joint_pos = self._validate_source_joint_target(
                        arm, source_joint_target, arm_name, env_id
                    )
                else:
                    if target_pose.dim() == 2:
                        target_pose = target_pose.unsqueeze(0)
                    joint_pos = self._compute_ik(
                        arm=arm,
                        target_pose=target_pose[0],
                        initial_joint_pos=joint_pos,
                        env_id=env_id,
                        eef_name=arm_name,
                    )
            gripper = gripper_action_dict.get(arm_name, torch.zeros(1, device=device))
            if not isinstance(gripper, torch.Tensor):
                gripper = torch.tensor([gripper], dtype=torch.float32, device=device)
            action[arm_slice] = joint_pos
            action[gripper_idx] = gripper.flatten()[0]

            if (
                action_noise_dict is not None
                and action_noise_dict.get(arm_name, 0) > 0
                and not has_joint_target
            ):
                dof = arm_slice.stop - arm_slice.start
                action[arm_slice] += action_noise_dict[arm_name] * torch.randn(dof, device=device)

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
            spec.action_dim), on the environment device and in request order.
        """
        from simscale.utils.jparse_ik import jparse_pseudo_inverse_batch

        spec = self._spec()
        columns = action_columns(spec)
        arm_names = list(columns)
        ids = torch.tensor([r.env_id for r in requests], device=self.device, dtype=torch.long)
        count = len(requests)
        actions = torch.zeros((count, spec.action_dim), device=self.device)
        limits = {name: arm_asset(self, name).data.joint_pos_limits.torch[ids][:, arm_joint_ids(self, name)]
                  for name in arm_names}
        parts, keys = [], []
        explicit = [[False] * len(arm_names) for _ in requests]
        for side, name in enumerate(arm_names):
            arm = arm_asset(self, name)
            joint_ids = arm_joint_ids(self, name)
            dof = len(joint_ids)
            arm_slice, gripper_idx = columns[name]
            actions[:, arm_slice] = arm.data.joint_pos.torch[ids][:, joint_ids]
            actions[:, gripper_idx] = torch.stack([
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
                if target.shape != (dof,):
                    request.error = ValueError(f"Expected {dof} joint targets for {name}, got {tuple(target.shape)}")
                    continue
                direct_rows.append(row)
                direct_targets.append(target)
            if direct_rows:
                targets = torch.stack(direct_targets)
                bounds = limits[name][direct_rows]
                invalid = (~torch.isfinite(targets)).any(-1) | (
                    (targets < bounds[..., 0] - _SOURCE_JOINT_LIMIT_TOLERANCE_RAD) |
                    (targets > bounds[..., 1] + _SOURCE_JOINT_LIMIT_TOLERANCE_RAD)).any(-1)
                for bad in invalid.nonzero(as_tuple=False).flatten().tolist():
                    requests[direct_rows[bad]].error = ValueError(
                        f"Source joint target for {name} contains non-finite values or violates current USD limits")
                actions[direct_rows, arm_slice] = targets.clamp(bounds[..., 0], bounds[..., 1])
            if not active_rows:
                continue
            active_ids = ids[active_rows]
            targets = torch.stack([requests[row].target_eef_pose_dict[name].reshape(4, 4) for row in active_rows])
            base = arm.data.root_pose_w.torch[active_ids]
            body_id = self._get_eef_body_idx(arm, name)
            jac_id = body_id - 1 if arm.is_fixed_base else body_id
            pose = arm.data.body_pose_w.torch[active_ids, body_id]
            pos, quat = subtract_frame_transforms(base[:, :3], base[:, 3:7], pose[:, :3], pose[:, 3:7])
            goal_pos, goal_quat = subtract_frame_transforms(
                base[:, :3], base[:, 3:7], targets[:, :3, 3], PoseUtils.quat_from_matrix(targets[:, :3, :3]))
            pos_error, rot_error = PoseUtils.compute_pose_error(
                pos, quat, goal_pos, goal_quat, rot_error_type="axis_angle")
            hold = ((goal_pos - pos).norm(dim=-1) < 1e-3) & (
                PoseUtils.quat_error_magnitude(goal_quat, quat) < 1e-3)
            jac = wp.to_torch(arm.root_view.get_jacobians())[active_ids, jac_id][:, :, joint_ids]
            parts.append((jac, torch.cat((pos_error, rot_error), dim=-1),
                          arm.data.joint_pos.torch[active_ids][:, joint_ids], limits[name][active_rows], hold))
            keys.append((active_rows, arm_slice))
        # Arms of different DoF solve separately; equal-DoF arms share one batched SVD.
        for dof in sorted({p[2].shape[-1] for p in parts}):
            group = [(p, k) for p, k in zip(parts, keys) if p[2].shape[-1] == dof]
            jac, delta, joints, bounds, hold = [torch.cat(items) for items in zip(*(p for p, _ in group))]
            correction = (jparse_pseudo_inverse_batch(jac) @ delta.double().unsqueeze(-1)).squeeze(-1)
            commands = (joints + correction.to(joints.dtype)).clamp(bounds[..., 0], bounds[..., 1])
            commands = torch.where(hold[:, None], joints, commands)
            begin = 0
            for _, (rows, arm_slice) in group:
                actions[rows, arm_slice] = commands[begin:begin+len(rows)]
                begin += len(rows)
        include_explicit = getattr(self, "_batch_noise_explicit_targets", False)
        clip_noise = getattr(self, "_batch_noise_clip", False)
        for side, name in enumerate(arm_names):
            arm_slice = columns[name][0]
            bounds = limits[name]
            joint_actions = actions[:, arm_slice]
            if clip_noise:
                invalid = (~torch.isfinite(joint_actions)).any(dim=1) | (
                    (joint_actions < bounds[..., 0] - 1e-6) |
                    (joint_actions > bounds[..., 1] + 1e-6)).any(dim=1)
                for row in invalid.nonzero(as_tuple=False).flatten().tolist():
                    if requests[row].error is None:
                        requests[row].error = ValueError("Nominal command exceeds authored joint limits or is non-finite")
                joint_actions = joint_actions.clamp(bounds[..., 0], bounds[..., 1])
            actions[:, arm_slice] = joint_actions
        noise = torch.zeros_like(actions)
        for row, request in enumerate(requests):
            if request.error is not None:
                continue
            for side, name in enumerate(arm_names):
                sigma = (request.action_noise_dict or {}).get(name, 0.)
                if sigma and sigma > 0 and (include_explicit or not explicit[row][side]):
                    arm_slice = columns[name][0]
                    noise[row, arm_slice] = sigma * torch.randn(arm_slice.stop - arm_slice.start, device=self.device)
        actions = actions + noise
        if clip_noise:
            for name in arm_names:
                arm_slice = columns[name][0]
                actions[:, arm_slice] = actions[:, arm_slice].clamp(limits[name][..., 0], limits[name][..., 1])
            arm_columns = torch.cat([torch.arange(columns[n][0].start, columns[n][0].stop) for n in arm_names])
            invalid = (~torch.isfinite(actions[:, arm_columns])).any(dim=1)
            for row in invalid.nonzero(as_tuple=False).flatten().tolist():
                requests[row].error = ValueError("Non-finite noisy command")
        for row, request in enumerate(requests):
            if request.error is not None:
                actions[row] = self.action_manager.action[request.env_id]
        return actions

    def _validate_source_joint_target(self, arm, target, eef_name: str, env_id: int) -> torch.Tensor:
        """Validate and return a source joint target for one arm, snapping limit-scale noise."""
        joint_ids = arm_joint_ids(self, eef_name)
        target = target.to(device=arm.device, dtype=torch.float32).flatten()
        if target.shape != (len(joint_ids),):
            raise ValueError(
                f"Expected {len(joint_ids)} joint targets for {eef_name}, got shape {tuple(target.shape)}"
            )
        if not torch.isfinite(target).all():
            raise ValueError(f"Source joint target for {eef_name} contains non-finite values")

        limits = arm.data.joint_pos_limits.torch[env_id, joint_ids, :]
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
        eef_name: str,
    ) -> torch.Tensor:
        """Compute one-step J-PARSE IK for the end-effector link toward ``target_pose``.

        J-PARSE selectively dampens only near-singular Jacobian directions
        (identified via SVD), maintaining full-speed motion elsewhere.
        Assumes ``num_envs=1`` for MimicGen data generation. The Jacobian rows are
        world-frame; positions are expressed in the articulation root frame, so the
        root must not be rotated about a horizontal axis.

        Args:
            arm (Articulation): Articulation that carries the arm.
            target_pose (torch.Tensor): float, shape (4, 4), target pose in the world frame.
            initial_joint_pos (torch.Tensor): float, shape (dof,), current arm joint positions
                (returned unchanged if already at target).
            env_id (int): Environment index.
            eef_name (str): Runtime arm name.

        Returns:
            torch.Tensor: float, shape (dof,), desired joint positions clamped to USD joint limits.
        """
        base_pose_w = arm.data.root_pose_w.torch[env_id]
        base_pos_w = base_pose_w[:3].unsqueeze(0)
        base_quat_w = base_pose_w[3:7].unsqueeze(0)

        eef_body_idx = self._get_eef_body_idx(arm, eef_name)
        eef_jacobi_idx = eef_body_idx - 1 if arm.is_fixed_base else eef_body_idx
        joint_ids = arm_joint_ids(self, eef_name)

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
        jacobian = jacobians_full[env_id : env_id + 1, eef_jacobi_idx][:, :, joint_ids]  # (1, 6, dof)
        joint_pos = arm.data.joint_pos.torch[env_id : env_id + 1, joint_ids]              # (1, dof)

        joint_pos_des = compute_ik_jparse(
            ee_pos_b, ee_quat_b,
            target_pos_b, target_quat_b,
            jacobian, joint_pos,
        )

        joint_limits = arm.data.joint_pos_limits.torch[env_id, joint_ids, :]  # (dof, 2)
        return torch.clamp(joint_pos_des[0], min=joint_limits[:, 0], max=joint_limits[:, 1])

    def action_to_target_eef_pose(self, action: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return current end-effector poses as the effective targets for an applied action.

        Args:
            action (torch.Tensor): The action tensor already applied to the sim.

        Returns:
            dict[str, torch.Tensor]: Maps arm name -> pose, float tensor of shape (N, 4, 4).
        """
        return {name: self.get_robot_eef_pose(name, env_ids=None) for name in self._spec().arm_names}

    def actions_to_gripper_actions(self, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        """Extract per-arm gripper action columns from an action tensor.

        Args:
            actions (torch.Tensor): float, shape (T, action_dim) (single env) or (B, T, action_dim).

        Returns:
            dict[str, torch.Tensor]: Maps arm name -> gripper action column,
                shape (T, 1) or (B, T, 1).
        """
        return {name: actions[..., idx:idx + 1]
                for name, (_, idx) in action_columns(self._spec()).items()}
