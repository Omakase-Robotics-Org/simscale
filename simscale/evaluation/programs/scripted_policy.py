"""Batched scripted pot policy for the three bundled evaluation pairs.

The policy uses simulator object and arm state to plan actions. It demonstrates
the same model input and reset methods available to a learned policy.
Each compact trajectory is derived from a published annotated human source
demo and retargeted to the live pot and cooktop poses on every reset.
"""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path
import re

import numpy as np
import torch
import warp as wp

import isaaclab.utils.math as pose_math
from isaaclab.utils.math import subtract_frame_transforms

from simscale.utils.jparse_ik import jparse_pseudo_inverse_batch
from simscale.evaluation.yam_policy_wrapper import YamActionChunkPolicy, YamPolicyInputs


def _pose_from_rigid_body(body) -> torch.Tensor:
    pose = body.data.root_pose_w.torch
    return pose_math.make_pose(pose[:, :3], pose_math.matrix_from_quat(pose[:, 3:7]))


def _interpolate_pose(first: torch.Tensor, second: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Interpolate world positions and quaternion orientations for N environments."""
    xyz = torch.lerp(first[:, :3, 3], second[:, :3, 3], alpha[:, None])
    q0 = pose_math.quat_from_matrix(first[:, :3, :3])
    q1 = pose_math.quat_from_matrix(second[:, :3, :3])
    q1 = torch.where((q0 * q1).sum(-1, keepdim=True) < 0, -q1, q1)
    quat = torch.nn.functional.normalize(torch.lerp(q0, q1, alpha[:, None]), dim=-1)
    return pose_math.make_pose(xyz, pose_math.matrix_from_quat(quat))


def _arm_targets(env, name: str, goals: torch.Tensor, max_joint_step: float) -> torch.Tensor:
    """Solve all environment slots in one Jacobian/SVD batch."""
    arm = env.scene[name]
    body_id = arm.body_names.index("link_6")
    jac_id = body_id - 1 if arm.is_fixed_base else body_id
    base = arm.data.root_pose_w.torch
    wrist = arm.data.body_pose_w.torch[:, body_id]
    current_pos, current_quat = subtract_frame_transforms(
        base[:, :3], base[:, 3:7], wrist[:, :3], wrist[:, 3:7])
    goal_pos, goal_quat = subtract_frame_transforms(
        base[:, :3], base[:, 3:7], goals[:, :3, 3],
        pose_math.quat_from_matrix(goals[:, :3, :3]))
    position_error, rotation_error = pose_math.compute_pose_error(
        current_pos, current_quat, goal_pos, goal_quat, rot_error_type="axis_angle")
    jacobian = wp.to_torch(arm.root_view.get_jacobians())[:, jac_id, :, :6]
    correction = (jparse_pseudo_inverse_batch(jacobian)
                  @ torch.cat((position_error, rotation_error), dim=-1).double().unsqueeze(-1))
    correction = correction.squeeze(-1).to(arm.data.joint_pos.torch.dtype)
    joints = arm.data.joint_pos.torch[:, :6]
    correction = correction.clamp(-max_joint_step, max_joint_step)
    limits = arm.data.joint_pos_limits.torch[:, :6]
    return (joints + correction).clamp(limits[..., 0], limits[..., 1])


class PotProgram:
    """Follow one annotated bimanual program with per-slot pose retargeting."""

    def __init__(self, env, index: int, config: dict):
        self.env = env
        self.index = index
        self.device = torch.device(env.device)
        self.max_joint_step = float(config.get("max_joint_step_rad", 0.12))
        if not 0 < self.max_joint_step <= 0.5:
            raise ValueError("max_joint_step_rad must lie in (0, 0.5]")
        resource = files("simscale.evaluation.programs").joinpath(f"data/pot_{index:06d}.npz")
        with np.load(resource) as data:
            self.actions = torch.as_tensor(data["actions"].copy(), device=self.device)
            self.left = torch.as_tensor(data["left_pose"].copy(), device=self.device)
            self.right = torch.as_tensor(data["right_pose"].copy(), device=self.device)
            self.source_pot = torch.as_tensor(data["pot_pose"].copy(), device=self.device)
            self.source_cooktop = torch.as_tensor(data["cooktop_pose"].copy(), device=self.device)
            self.blend_start = torch.as_tensor(data["pot_ready"].copy(), device=self.device)
            self.blend_end = torch.as_tensor(data["both_released"].copy(), device=self.device) - 30
            self.lengths = torch.as_tensor(data["lengths"].copy(), device=self.device)
        self.count = env.num_envs
        self.steps = torch.zeros(self.count, dtype=torch.long, device=self.device)
        self.variants = torch.zeros(self.count, dtype=torch.long, device=self.device)
        self.initialized = torch.zeros(self.count, dtype=torch.bool, device=self.device)
        identity = torch.eye(4, dtype=self.actions.dtype, device=self.device)
        self.pot_offset = identity.repeat(self.count, 1, 1)
        self.cooktop_offset = identity.repeat(self.count, 1, 1)
        self.previous_command = torch.zeros((self.count, 12), device=self.device)
        self.previous_actual = torch.zeros((self.count, 12), device=self.device)
        self.previous_command_delta = torch.zeros((self.count, 12), device=self.device)
        self.episode_max_command_delta = torch.zeros(self.count, device=self.device)
        self.episode_max_actual_delta = torch.zeros(self.count, device=self.device)
        self.episode_max_command_accel = torch.zeros(self.count, device=self.device)
        self.completed_metrics: list[dict[str, float]] = []
        self._checked_observations = False

    def _check_policy_observations(self, inputs: YamPolicyInputs) -> None:
        """Exercise the same policy input contract as a learned YAM model."""
        expected = {
            "top_camera_rgb": (self.count, None, None, 3),
            "left_wrist_camera_rgb": (self.count, None, None, 3),
            "right_wrist_camera_rgb": (self.count, None, None, 3),
        }
        for key, shape in expected.items():
            value = inputs.images[key]
            if value.ndim != len(shape) or any(
                size is not None and value.shape[axis] != size
                for axis, size in enumerate(shape)
            ):
                raise ValueError(f"Expected {key} with shape {shape}, got {tuple(value.shape)}")
        if inputs.state.shape != (self.count, 14):
            raise ValueError(f"Expected YAM state [{self.count}, 14], got {tuple(inputs.state.shape)}")
        if inputs.image_history is None or inputs.state_history is None:
            raise ValueError("The policy wrapper must provide image and state history")
        if inputs.state_history.shape[0] != self.count or inputs.state_history.shape[-1] != 14:
            raise ValueError(f"Invalid YAM state history {tuple(inputs.state_history.shape)}")
        if inputs.task_description != "put the pot on the cooktop":
            raise ValueError("The example pot program expects the README task description")
        self._checked_observations = True

    def _initialize_reset_slots(self) -> None:
        missing = ~self.initialized
        if not bool(missing.any()):
            return
        live_pot = _pose_from_rigid_body(self.env.scene["pot"])
        live_cooktop = _pose_from_rigid_body(self.env.scene["cooktop"])
        live_yaw = torch.atan2(live_pot[:, 1, 0], live_pot[:, 0, 0])
        source_yaw = torch.atan2(self.source_pot[:, 1, 0], self.source_pot[:, 0, 0])
        yaw_error = live_yaw[:, None] - source_yaw[None, :]
        wrapped_error = torch.atan2(torch.sin(yaw_error), torch.cos(yaw_error)).abs()
        self.variants[missing] = wrapped_error[missing].argmin(dim=1)
        source_pot = self.source_pot[self.variants]
        source_cooktop = self.source_cooktop[self.variants]
        self.pot_offset[missing] = live_pot[missing] @ torch.linalg.inv(source_pot[missing])
        self.cooktop_offset[missing] = live_cooktop[missing] @ torch.linalg.inv(source_cooktop[missing])
        self.initialized[missing] = True

    def predict(self, inputs: YamPolicyInputs) -> torch.Tensor:
        """Return one joint-target action per slot through the public model API.

        RGB and measured joint histories arrive exactly as for a learned policy.
        This example additionally reads simulator object poses to plan actions.
        """
        if inputs.slots != tuple(range(self.count)):
            raise ValueError("The pot program requires every environment slot each step")
        if not self._checked_observations:
            self._check_policy_observations(inputs)
        self._initialize_reset_slots()
        indices = torch.minimum(self.steps, self.lengths[self.variants] - 1)
        blend_start = self.blend_start[self.variants]
        blend_end = self.blend_end[self.variants]
        alpha = ((indices - blend_start).float()
                 / (blend_end - blend_start).clamp_min(1)).clamp(0, 1)
        # Smoothstep avoids a velocity jump when the reference changes from
        # pot-relative pickup to cooktop-relative placement.
        alpha = alpha * alpha * (3 - 2 * alpha)
        goals = []
        for poses in (self.left, self.right):
            source = poses[self.variants, indices]
            pot_goal = self.pot_offset @ source
            cooktop_goal = self.cooktop_offset @ source
            goals.append(_interpolate_pose(pot_goal, cooktop_goal, alpha))
        left = _arm_targets(self.env, "left_arm", goals[0], self.max_joint_step)
        right = _arm_targets(self.env, "right_arm", goals[1], self.max_joint_step)
        source_action = self.actions[self.variants, indices]
        output = torch.cat((left, source_action[:, 6:7],
                            right, source_action[:, 13:14]), dim=-1)
        command = torch.cat((left, right), dim=-1)
        actual = torch.cat((self.env.scene["left_arm"].data.joint_pos.torch[:, :6],
                            self.env.scene["right_arm"].data.joint_pos.torch[:, :6]), dim=-1)
        command_delta = command - self.previous_command
        active = self.steps > 0
        acceleration = command_delta - self.previous_command_delta
        self.episode_max_command_delta = torch.maximum(
            self.episode_max_command_delta,
            torch.where(active, command_delta.abs().amax(-1), 0.0))
        self.episode_max_actual_delta = torch.maximum(
            self.episode_max_actual_delta,
            torch.where(active, (actual - self.previous_actual).abs().amax(-1), 0.0))
        self.episode_max_command_accel = torch.maximum(
            self.episode_max_command_accel,
            torch.where(self.steps > 1, acceleration.abs().amax(-1), 0.0))
        self.previous_command.copy_(command)
        self.previous_actual.copy_(actual)
        self.previous_command_delta.copy_(command_delta)
        self.steps += 1
        return output.unsqueeze(1)

    def on_episode_end(self, slot: int) -> None:
        """Store diagnostics and reset the scripted trajectory for one slot."""
        self.completed_metrics.append({
            "max_joint_target_delta_rad": float(self.episode_max_command_delta[slot]),
            "max_actual_joint_delta_rad": float(self.episode_max_actual_delta[slot]),
            "max_joint_target_accel_rad": float(self.episode_max_command_accel[slot]),
        })
        self.steps[slot] = 0
        self.initialized[slot] = False
        self.episode_max_command_delta[slot] = 0
        self.episode_max_actual_delta[slot] = 0
        self.episode_max_command_accel[slot] = 0

    def diagnostics(self) -> dict[str, float]:
        """Return the largest recorded joint motion measures across episodes."""
        if not self.completed_metrics:
            return {}
        return {key: float(max(item[key] for item in self.completed_metrics))
                for key in self.completed_metrics[0]}


def create_policy(*, env, assets: dict[str, str], config: dict) -> YamActionChunkPolicy:
    """Factory for the three example programs indexed 000000, 000003, 000004."""
    pot = Path(assets["pot"])
    cooktop = Path(assets["cooktop"])
    pot_match = re.search(r"(\d+)$", pot.name)
    cooktop_match = re.search(r"(\d+)$", cooktop.name)
    if pot_match is None or cooktop_match is None or pot_match.group(1) != cooktop_match.group(1):
        raise ValueError("The example programs require matching indexed pot and cooktop assets")
    index = int(pot_match.group(1))
    if index not in (0, 3, 4):
        raise ValueError(f"No example program for pot pair {index:06d}")
    if int(config.get("n_action_steps", 1)) != 1 or int(config.get("warmup_steps", 0)) != 0:
        raise ValueError("The simulator-state pot program needs one action per step and no warmup")
    model = PotProgram(env, index, config)
    return YamActionChunkPolicy(model, num_envs=env.num_envs, device=env.device)
