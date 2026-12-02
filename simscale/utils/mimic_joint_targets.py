"""Joint-target interpolation shared by MimicGen source rests and entry bridges."""

from copy import deepcopy
from typing import Any
from uuid import uuid4

import torch


def interpolate_joint_targets(
    start: torch.Tensor,
    target: torch.Tensor,
    progress: torch.Tensor | float,
    *,
    smooth: bool = False,
) -> torch.Tensor:
    """Interpolate joint positions at normalized progress values.

    Args:
        start: Initial joint positions, shape ``(D,)``.
        target: Final joint positions, shape ``(D,)``.
        progress: Scalar or one-dimensional tensor of values in ``[0, 1]``.
        smooth: Apply cubic smoothstep instead of linear timing.

    Returns:
        Joint targets with shape ``(D,)`` or ``(N, D)``.
    """
    target = target.to(start)
    alpha = torch.as_tensor(progress, device=start.device, dtype=start.dtype)
    if start.ndim != 1 or target.shape != start.shape or alpha.ndim > 1:
        raise ValueError("Expected matching joint vectors and scalar or vector progress")
    if not bool(torch.isfinite(alpha).all()) or bool(((alpha < 0) | (alpha > 1)).any()):
        raise ValueError("Joint interpolation progress must be finite and within [0, 1]")
    if smooth:
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    return torch.lerp(start, target, alpha[..., None])


def mark_joint_target_segment(
    waypoints: list[Any],
    target: torch.Tensor,
    command_indices: tuple[int, ...],
    *,
    target_pose: torch.Tensor | None = None,
    smooth: bool = False,
) -> None:
    """Mark a waypoint interval for a joint return starting when it executes.

    Args:
        waypoints: Nonempty waypoint list to annotate in place; grippers are retained.
        target: Absolute final joint positions, shape ``(D,)``.
        command_indices: Indices of these joints in the environment action vector.
        target_pose: Optional Cartesian metadata for the joint endpoint, shape ``(4, 4)``.
        smooth: Use cubic smoothstep timing for this interval.
    """
    if not waypoints or target.shape != (len(command_indices),):
        raise ValueError("Joint segment requires waypoints and one target per command index")
    token = uuid4().hex
    for index, waypoint in enumerate(waypoints):
        waypoint.pose = (target_pose if target_pose is not None else waypoint.pose).clone()
        waypoint.pose.source_joint_segment = dict(
            token=token, step=index, count=len(waypoints), target=target.clone(),
            command_indices=command_indices, smooth=smooth,
        )


def joint_target_segment(
    template: Any,
    target: torch.Tensor,
    commands: int,
    command_indices: tuple[int, ...],
    *,
    target_pose: torch.Tensor | None = None,
    smooth: bool = False,
) -> list[Any]:
    """Create an exact-joint interval while retaining the template gripper command.

    Args:
        template: Waypoint whose gripper command and noise initialize the interval.
        target: Final joint positions, shape ``(D,)``.
        commands: Positive number of control commands, including the endpoint.
        command_indices: Joint indices in the environment action vector.
        target_pose: Optional Cartesian endpoint metadata, shape ``(4, 4)``.
        smooth: Use cubic smoothstep timing.
    """
    if commands < 1:
        raise ValueError("Joint segment requires at least one command")
    waypoints = [deepcopy(template) for _ in range(commands)]
    mark_joint_target_segment(waypoints, target, command_indices,
                              target_pose=target_pose, smooth=smooth)
    return waypoints


def apply_joint_target_segments(multi_waypoint: Any, env: Any, env_id: int) -> None:
    """Resolve marked joint intervals from each environment's entry command.

    Args:
        multi_waypoint: Executable waypoint collection keyed by end-effector name.
        env: Environment exposing ``action_manager.action``; owns the entry cache.
        env_id: Parallel environment index.
    """
    for arm, waypoint in multi_waypoint.waypoints.items():
        segment = getattr(waypoint.pose, "source_joint_segment", None)
        if segment is None:
            continue
        cache = getattr(env, "_mimic_joint_segment_starts", None)
        if cache is None:
            cache = env._mimic_joint_segment_starts = {}
        key = (env_id, arm)
        previous = cache.get(key)
        if previous is None or previous[0] != segment["token"]:
            if segment["step"] != 0:
                raise RuntimeError("Joint segment executed without its entry command")
            start = env.action_manager.action[env_id, list(segment["command_indices"])].clone()
            cache[key] = (segment["token"], start)
        start = cache[key][1]
        waypoint.pose.mimic_joint_position_target = interpolate_joint_targets(
            start, segment["target"], (segment["step"] + 1) / segment["count"],
            smooth=segment["smooth"],
        )
