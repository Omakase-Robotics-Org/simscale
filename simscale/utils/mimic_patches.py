"""Runtime extensions for Isaac Lab Mimic generation.

Import this module early (from the mimic env files) so the patches are active
before the data generator runs.
"""
from copy import deepcopy
import math

import numpy as np
import isaaclab.utils.math as PoseUtils
import torch

from simscale.robot.binding import (
    action_columns,
    arm_joint_ids,
    arm_joint_limits,
    arm_joint_pos,
    env_robot_spec,
)

from simscale.utils.transforms import get_delta_object_pose

# Register the object-relative transform used by coordinated subtasks.
PoseUtils.get_delta_object_pose = get_delta_object_pose


# Hold a sequentially constrained arm at step zero.
#
# Isaac Lab Mimic only decrements step_ind when step_ind > 0. At step 0 it
# therefore executes the first waypoint of the *new* subtask once before being
# held there. Prepending an exact hold waypoint makes step 0 a true hold pose;
# after the gate opens, step 1 begins the new interpolation. This also handles a
# sequentially gated first subtask, which has no preceding trajectory to copy.

_PATCHED = False


def hold_sequential_constraint_at_zero():
    """Patch DataGenerator so SEQUENTIAL_LATTER holds the arm frozen at step 0.

    Call after launching the simulator so isaaclab_mimic is importable.
    Repeated calls have no effect.
    """
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    from isaaclab.envs.mimic_env_cfg import SubTaskConstraintType
    from isaaclab_mimic.datagen.data_generator import DataGenerator

    def _randomize_subtask_boundaries(self):
        """Randomize subtask boundaries, clamping each to at least 1 step.

        Isaac Lab Mimic requires each subtask to contain at least one step.
        Account for signal-relative start times when applying random offsets.
        An end that falls after frame zero can still precede its start signal.
        """
        result = {}
        for eef_name in self.env_cfg.subtask_configs:
            subtask_boundaries = np.array(
                self.src_demo_datagen_info_pool.subtask_boundaries[eef_name]
            )

            for i in range(subtask_boundaries.shape[1]):
                if i == 0:
                    low = self.env_cfg.subtask_configs[eef_name][i].first_subtask_start_offset_range[0]
                    high = self.env_cfg.subtask_configs[eef_name][i].first_subtask_start_offset_range[1]
                    start_offsets = np.random.randint(low, high + 1, size=subtask_boundaries.shape[0])
                    subtask_boundaries[:, i, 0] += start_offsets
                elif self.env_cfg.datagen_config.use_skillgen:
                    cfg_i = self.env_cfg.subtask_configs[eef_name][i]
                    if hasattr(cfg_i, "subtask_start_offset_range") and cfg_i.subtask_start_offset_range is not None:
                        low_s = cfg_i.subtask_start_offset_range[0]
                        high_s = cfg_i.subtask_start_offset_range[1]
                        start_offset = np.random.randint(low_s, high_s + 1, size=subtask_boundaries.shape[0])
                        subtask_boundaries[:, i, 0] += start_offset
                elif i > 0:
                    subtask_boundaries[:, i, 0] = subtask_boundaries[:, i - 1, 1]

                end_offsets = np.random.randint(
                    self.env_cfg.subtask_configs[eef_name][i].subtask_term_offset_range[0],
                    self.env_cfg.subtask_configs[eef_name][i].subtask_term_offset_range[1] + 1,
                    size=subtask_boundaries.shape[0],
                )
                subtask_boundaries[:, i, 1] = subtask_boundaries[:, i, 1] + end_offsets

            # ``source_start_signal`` is applied later, while constructing the
            # selected source trajectory. Include its per-demo absolute index
            # here as a minimum end so the randomized interval is guaranteed
            # to remain non-empty after that redirection. The ordinary forward
            # propagation below then moves the following subtask's start too,
            # preserving temporal order instead of replaying backward.
            for i, subtask_cfg in enumerate(self.env_cfg.subtask_configs[eef_name]):
                signal_name = getattr(subtask_cfg, "source_start_signal", None)
                if signal_name is None:
                    continue
                signal_offset = int(
                    getattr(subtask_cfg, "source_start_signal_offset_steps", 0)
                )
                for demo_ind, source_info in enumerate(
                    self.src_demo_datagen_info_pool.datagen_infos
                ):
                    if signal_name not in source_info.subtask_term_signals:
                        raise KeyError(
                            f"Source demo {demo_ind} has no subtask signal "
                            f"{signal_name!r} required by {eef_name} subtask {i}"
                        )
                    signal = source_info.subtask_term_signals[signal_name]
                    signal_indices = torch.nonzero(
                        signal.flatten().bool(), as_tuple=False
                    )
                    if signal_indices.numel() == 0:
                        raise ValueError(
                            f"Source demo {demo_ind} never raises subtask signal "
                            f"{signal_name!r} required by {eef_name} subtask {i}"
                        )
                    source_start = int(signal_indices[0, 0]) + signal_offset
                    source_length = source_info.target_eef_pose[eef_name].shape[0]
                    if not 0 <= source_start < source_length:
                        raise IndexError(
                            f"Source start {source_start} from signal {signal_name!r} "
                            f"is outside demo {demo_ind} length {source_length}"
                        )
                    subtask_boundaries[demo_ind, i, 1] = max(
                        int(subtask_boundaries[demo_ind, i, 1]),
                        source_start + 1,
                    )

            for i in range(subtask_boundaries.shape[1]):
                subtask_boundaries[:, i, 1] = np.maximum(
                    subtask_boundaries[:, i, 1],
                    subtask_boundaries[:, i, 0] + 1,
                )
                if i < subtask_boundaries.shape[1] - 1:
                    subtask_boundaries[:, i + 1, 0] = np.maximum(
                        subtask_boundaries[:, i + 1, 0],
                        subtask_boundaries[:, i, 1],
                    )

            result[eef_name] = subtask_boundaries

        return result

    DataGenerator.randomize_subtask_boundaries = _randomize_subtask_boundaries

    _orig_merge = DataGenerator.merge_eef_subtask_trajectory

    def _merge_with_true_sequential_hold(
        self,
        env_id,
        eef_name,
        subtask_index,
        prev_executed_traj,
        subtask_trajectory,
    ):
        merged = _orig_merge(
            self,
            env_id,
            eef_name,
            subtask_index,
            prev_executed_traj,
            subtask_trajectory,
        )
        is_sequential_latter = any(
            constraint.constraint_type == SubTaskConstraintType.SEQUENTIAL
            and tuple(constraint.eef_subtask_constraint_tuple[1])
            == (eef_name, subtask_index)
            for constraint in self.env_cfg.task_constraint_configs
        )
        if is_sequential_latter:
            # The upstream execution loop repeats waypoint 0 while the constraint
            # is pending. Make it an exact joint hold, not the first motion
            # waypoint of the constrained subtask. A first subtask has no prior
            # trajectory, so snapshot its live EEF/gripper/joints instead.
            if prev_executed_traj:
                held_waypoint = deepcopy(prev_executed_traj[-1])
            else:
                if not merged:
                    raise RuntimeError(
                        f"Sequentially gated {eef_name} subtask {subtask_index} "
                        "produced no waypoints"
                    )
                held_waypoint = deepcopy(merged[0])
                held_waypoint.pose = self.env.get_robot_eef_pose(
                    env_ids=[env_id], eef_name=eef_name
                )[0]

            held_waypoint.noise = (
                torch.zeros_like(held_waypoint.noise)
                if isinstance(held_waypoint.noise, torch.Tensor)
                else 0.0
            )
            live_joint_target = arm_joint_pos(self.env, eef_name)[env_id].clone()
            held_waypoint.pose.mimic_joint_position_target = live_joint_target
            return [held_waypoint, *merged]
        return merged

    DataGenerator.merge_eef_subtask_trajectory = _merge_with_true_sequential_hold


# Allow an explicitly marked subtask to use one source boundary pose or
# hold the preceding generated target without replaying its source interval.
#
# Isaac Lab Mimic replays every source waypoint between two annotated
# boundaries. Some transitions need only the demonstrated initial or final pose,
# followed by the normal MimicGen interpolation to that one pose.

_PATCHED_ENDPOINT_ONLY = False


def enable_endpoint_only_subtasks():
    """Let configured subtasks retain only their initial or final source waypoint.

    ``source_initial_pose_only=True`` retains the first waypoint, while
    ``source_endpoint_only=True`` retains the last. The options are mutually
    exclusive. ``hold_previous_target_only=True`` replaces the merged subtask with
    one exact copy of the preceding generated waypoint, including its gripper
    command, and pins the arm to its live joint position. These options have no
    effect on ordinary ``SubTaskConfig`` instances.
    """
    global _PATCHED_ENDPOINT_ONLY
    if _PATCHED_ENDPOINT_ONLY:
        return
    _PATCHED_ENDPOINT_ONLY = True

    from isaaclab_mimic.datagen.data_generator import DataGenerator
    from isaaclab_mimic.datagen.waypoint import WaypointSequence, WaypointTrajectory

    _orig_generate = DataGenerator.generate_eef_subtask_trajectory

    def _generate_with_optional_endpoint(
        self,
        env_id,
        eef_name,
        subtask_ind,
        all_randomized_subtask_boundaries,
        runtime_subtask_constraints_dict,
        selected_src_demo_inds,
    ):
        subtask_cfg = self.env_cfg.subtask_configs[eef_name][subtask_ind]

        def _signal_relative_index(signal_name, offset_steps):
            selected_demo_ind = selected_src_demo_inds[eef_name]
            if selected_demo_ind is None:
                raise RuntimeError(
                    f"{eef_name} subtask {subtask_ind} requested source signal "
                    f"{signal_name!r} before a source demo was selected"
                )
            source_info = self.src_demo_datagen_info_pool.datagen_infos[
                selected_demo_ind
            ]
            if signal_name not in source_info.subtask_term_signals:
                raise KeyError(
                    f"Source demo {selected_demo_ind} has no subtask signal "
                    f"{signal_name!r}"
                )
            signal = source_info.subtask_term_signals[signal_name]
            signal_indices = torch.nonzero(signal.flatten().bool(), as_tuple=False)
            if signal_indices.numel() == 0:
                raise ValueError(
                    f"Source demo {selected_demo_ind} never raises subtask signal "
                    f"{signal_name!r}"
                )
            source_index = int(signal_indices[0, 0]) + int(offset_steps)
            source_length = source_info.target_eef_pose[eef_name].shape[0]
            if not 0 <= source_index < source_length:
                raise IndexError(
                    f"Source index {source_index} from signal {signal_name!r} is "
                    f"outside demo length {source_length}"
                )
            return selected_demo_ind, source_index

        source_target_signal = getattr(subtask_cfg, "source_target_signal", None)
        if source_target_signal is not None:
            selected_demo_ind, source_index = _signal_relative_index(
                source_target_signal,
                getattr(subtask_cfg, "source_target_signal_offset_steps", 0),
            )

            # Keep all other boundaries intact: the configured termination signal
            # still determines where the following subtask begins. Only this
            # subtask's one-waypoint source slice is redirected to the requested
            # signal-relative target.
            redirected_boundaries = dict(all_randomized_subtask_boundaries)
            redirected_boundaries[eef_name] = all_randomized_subtask_boundaries[
                eef_name
            ].copy()
            redirected_boundaries[eef_name][
                selected_demo_ind, subtask_ind
            ] = (source_index, source_index + 1)
            all_randomized_subtask_boundaries = redirected_boundaries

        source_start_signal = getattr(subtask_cfg, "source_start_signal", None)
        if source_start_signal is not None:
            selected_demo_ind, source_start_index = _signal_relative_index(
                source_start_signal,
                getattr(subtask_cfg, "source_start_signal_offset_steps", 0),
            )
            redirected_boundaries = dict(all_randomized_subtask_boundaries)
            redirected_boundaries[eef_name] = all_randomized_subtask_boundaries[
                eef_name
            ].copy()
            _, source_end_index = redirected_boundaries[eef_name][
                selected_demo_ind, subtask_ind
            ]
            if source_start_index >= int(source_end_index):
                raise ValueError(
                    f"Source start index {source_start_index} must precede subtask "
                    f"end index {int(source_end_index)} for {eef_name} subtask {subtask_ind}"
                )
            redirected_boundaries[eef_name][
                selected_demo_ind, subtask_ind
            ] = (source_start_index, source_end_index)
            all_randomized_subtask_boundaries = redirected_boundaries

        trajectory = _orig_generate(
            self,
            env_id,
            eef_name,
            subtask_ind,
            all_randomized_subtask_boundaries,
            runtime_subtask_constraints_dict,
            selected_src_demo_inds,
        )
        source_initial_pose_only = getattr(
            subtask_cfg, "source_initial_pose_only", False
        )
        source_endpoint_only = getattr(subtask_cfg, "source_endpoint_only", False)
        if source_initial_pose_only and source_endpoint_only:
            raise ValueError(
                f"{eef_name} subtask {subtask_ind} cannot retain both its initial "
                "and endpoint source poses"
            )
        if not source_initial_pose_only and not source_endpoint_only:
            return trajectory

        retained_waypoint = (
            trajectory[0] if source_initial_pose_only else trajectory.last_waypoint
        )
        boundary_trajectory = WaypointTrajectory()
        boundary_trajectory.add_waypoint_sequence(
            WaypointSequence(sequence=[retained_waypoint])
        )
        return boundary_trajectory

    DataGenerator.generate_eef_subtask_trajectory = _generate_with_optional_endpoint

    _orig_merge = DataGenerator.merge_eef_subtask_trajectory

    def _merge_with_optional_previous_target_hold(
        self,
        env_id,
        eef_name,
        subtask_index,
        prev_executed_traj,
        subtask_trajectory,
    ):
        subtask_cfg = self.env_cfg.subtask_configs[eef_name][subtask_index]
        if not getattr(subtask_cfg, "hold_previous_target_only", False):
            return _orig_merge(
                self,
                env_id,
                eef_name,
                subtask_index,
                prev_executed_traj,
                subtask_trajectory,
            )
        if not prev_executed_traj:
            raise RuntimeError(
                f"{eef_name} subtask {subtask_index} requested a previous-target "
                "hold without a preceding executed trajectory"
            )
        if (
            subtask_cfg.num_interpolation_steps != 0
            or subtask_cfg.num_fixed_steps != 0
            or subtask_cfg.action_noise != 0.0
        ):
            raise ValueError(
                f"Previous-target hold {eef_name} subtask {subtask_index} must "
                "use zero interpolation, fixed steps, and action noise"
            )
        held_waypoint = deepcopy(prev_executed_traj[-1])
        # The preceding manipulation segment can carry action noise. Repeating
        # that waypoint with its old noise would produce visible IK jitter even
        # though the Cartesian target is unchanged, so a true hold must clear it.
        held_waypoint.noise = (
            torch.zeros_like(held_waypoint.noise)
            if isinstance(held_waypoint.noise, torch.Tensor)
            else 0.0
        )
        # Repeating an unchanged Cartesian pose is not an exact hold with J-PARSE:
        # IK is resolved from the live state on every command and can return
        # slightly different joints while physics settles. Capture the joints at
        # the transition and use YamMimicEnv's per-waypoint joint bypass instead.
        # This keeps both the commanded arm joints and the gripper truly static.
        previous_joint_target = getattr(
            prev_executed_traj[-1].pose, "mimic_joint_position_target", None
        )
        # Preserve an explicit source-joint endpoint even if physics still lags
        # behind it. Cartesian manipulation endpoints instead capture live joints.
        live_joint_target = (
            previous_joint_target.clone()
            if previous_joint_target is not None
            else arm_joint_pos(self.env, eef_name)[env_id].clone()
        )
        if getattr(subtask_cfg, "hold_last_command_only", False):
            # A support grasp has nonzero servo tracking error under load.
            # Replacing its command by achieved joints unloads that support.
            # Keep the last issued command constant for this opt-in protocol.
            arm_columns = action_columns(env_robot_spec(self.env))[eef_name][0]
            live_joint_target = self.env.action_manager.action[env_id, arm_columns].clone()
        dof = len(arm_joint_ids(self.env, eef_name))
        if live_joint_target.shape != (dof,):
            raise ValueError(
                f"Previous-target hold expects {dof} joints for {eef_name}, got "
                f"shape {tuple(live_joint_target.shape)}"
            )
        held_waypoint.pose.mimic_joint_position_target = live_joint_target
        from isaaclab.envs.mimic_env_cfg import SubTaskConstraintType

        if any(
            constraint.constraint_type == SubTaskConstraintType.SEQUENTIAL
            and tuple(constraint.eef_subtask_constraint_tuple[1])
            == (eef_name, subtask_index)
            for constraint in self.env_cfg.task_constraint_configs
        ):
            # A single waypoint finishes on its first execution even while the
            # sequential gate is pending. Two identical holds leave waypoint 1
            # unexecuted until the upstream loop releases the gate.
            return [held_waypoint, deepcopy(held_waypoint)]
        return [held_waypoint]

    DataGenerator.merge_eef_subtask_trajectory = (
        _merge_with_optional_previous_target_hold
    )


# Use joint-space source endpoints for fixed-frame rest subtasks when configured.
#
# Standard MimicGen waypoints carry only Cartesian EEF poses and therefore pass
# through IK during execution. A source_joint_mode subtask instead attaches the
# demonstrated *actual* six-joint observation to each generated waypoint pose.
# YamMimicEnv recognizes that metadata and bypasses IK for that arm only.

_PATCHED_SOURCE_JOINT_SUBTASKS = False


def sample_joint_target_within_limits(
    source_target: torch.Tensor,
    joint_limits: torch.Tensor,
    noise_degrees: float,
) -> torch.Tensor:
    """Sample one bounded uniform offset per source joint for a motion segment.

    Args:
        source_target: Source joint positions in radians, shape ``(dof,)``.
        joint_limits: Lower and upper limits in radians, shape ``(dof, 2)``.
        noise_degrees: Maximum absolute per-joint offset in degrees.
    """
    if noise_degrees < 0:
        raise ValueError("noise_degrees must be nonnegative")
    if source_target.ndim != 1 or joint_limits.shape != (source_target.shape[0], 2):
        raise ValueError("Expected one lower/upper joint limit per source joint")
    target = source_target.to(device=joint_limits.device, dtype=joint_limits.dtype)
    radius = math.radians(noise_degrees)
    lower = torch.maximum(target - radius, joint_limits[:, 0])
    upper = torch.minimum(target + radius, joint_limits[:, 1])
    if torch.any(lower > upper):
        raise ValueError("Source joint target lies outside the arm joint limits")
    return lower + torch.rand_like(lower) * (upper - lower)


def enable_source_joint_subtasks():
    """Enable task-configured interpolation to and holding of source joint poses.

    Supported ``source_joint_mode`` values on a subtask config are:

    - ``"interpolate"``: interpolate from the generated arm's current joints to
      the actual source joints at the segment's final source frame.
    - ``"hold_previous_endpoint"``: command the actual source joints from the
      frame immediately preceding this segment for every generated waypoint.

    ``source_joint_interpolation_commands`` may cap the interpolation portion of
    an ``"interpolate"`` subtask; any remaining waypoints hold the exact target.
    If ``fixed_joint_target`` is configured, that explicit six-joint target is
    used instead of reading a target from the source episode. Otherwise, if
    ``source_target_signal`` is configured, its first active source frame (plus
    its offset) selects the joint target as well as the Cartesian endpoint.

    The source HDF5 must contain ``obs/<eef_name>_joint_pos``. Ordinary subtasks
    are unchanged, and the metadata is consumed only by :class:`YamMimicEnv`.
    """
    global _PATCHED_SOURCE_JOINT_SUBTASKS
    if _PATCHED_SOURCE_JOINT_SUBTASKS:
        return
    _PATCHED_SOURCE_JOINT_SUBTASKS = True

    from isaaclab.envs.mimic_env_cfg import SubTaskConstraintType
    from isaaclab_mimic.datagen.data_generator import DataGenerator
    from isaaclab_mimic.datagen.datagen_info_pool import DataGenInfoPool

    _orig_add_episode = DataGenInfoPool._add_episode

    def _add_episode_with_joint_positions(self, episode):
        source_joint_positions = {}
        observations = episode.data.get("obs", {})
        for eef_name in self.env_cfg.subtask_configs:
            observation_name = f"{eef_name}_joint_pos"
            if observation_name in observations:
                source_joint_positions[eef_name] = observations[observation_name].clone()

        count_before = len(self._datagen_infos)
        result = _orig_add_episode(self, episode)
        count_after = len(self._datagen_infos)

        # IsaacLab intentionally rejects episodes whose subtask signals cannot
        # form valid boundaries. In that case _add_episode returns without
        # appending a DataGenInfo. Do not index the empty list or, worse, attach
        # this episode's joints to the previously accepted source episode.
        if count_after == count_before:
            return result
        if count_after != count_before + 1:
            raise RuntimeError(
                "Expected source episode ingestion to append at most one "
                f"DataGenInfo, got {count_before} -> {count_after}"
            )
        if source_joint_positions:
            self._datagen_infos[-1].joint_pos = source_joint_positions
        return result

    DataGenInfoPool._add_episode = _add_episode_with_joint_positions

    _orig_generate = DataGenerator.generate_eef_subtask_trajectory

    def _generate_with_optional_source_joint_target(
        self,
        env_id,
        eef_name,
        subtask_ind,
        all_randomized_subtask_boundaries,
        runtime_subtask_constraints_dict,
        selected_src_demo_inds,
    ):
        trajectory = _orig_generate(
            self,
            env_id,
            eef_name,
            subtask_ind,
            all_randomized_subtask_boundaries,
            runtime_subtask_constraints_dict,
            selected_src_demo_inds,
        )
        subtask_cfg = self.env_cfg.subtask_configs[eef_name][subtask_ind]
        source_joint_mode = getattr(subtask_cfg, "source_joint_mode", None)
        if source_joint_mode is None:
            return trajectory
        if source_joint_mode not in {"interpolate", "hold_previous_endpoint"}:
            raise ValueError(
                f"Unsupported source_joint_mode {source_joint_mode!r} for "
                f"{eef_name} subtask {subtask_ind}"
            )
        if subtask_cfg.action_noise != 0.0:
            raise ValueError(
                f"Joint-space {eef_name} subtask {subtask_ind} must use action_noise=0"
            )

        fixed_joint_target = getattr(subtask_cfg, "fixed_joint_target", None)
        source_target_signal = getattr(subtask_cfg, "source_target_signal", None)
        if fixed_joint_target is not None:
            if source_joint_mode != "interpolate":
                raise ValueError(
                    f"fixed_joint_target requires source_joint_mode='interpolate' for "
                    f"{eef_name} subtask {subtask_ind}"
                )
            if source_target_signal is not None:
                raise ValueError(
                    f"fixed_joint_target and source_target_signal are mutually exclusive "
                    f"for {eef_name} subtask {subtask_ind}"
                )
            joint_target = torch.as_tensor(fixed_joint_target, dtype=torch.float32)
            source_index = None
        else:
            selected_demo_ind = selected_src_demo_inds[eef_name]
            source_info = self.src_demo_datagen_info_pool.datagen_infos[selected_demo_ind]
            source_joint_positions = getattr(source_info, "joint_pos", {})
            if eef_name not in source_joint_positions:
                raise ValueError(
                    f"Source demo {selected_demo_ind} is missing obs/{eef_name}_joint_pos, "
                    f"required by joint-space subtask {subtask_ind}"
                )

            start_ind, end_ind = all_randomized_subtask_boundaries[eef_name][
                selected_demo_ind, subtask_ind
            ]
            if source_target_signal is not None:
                if source_joint_mode == "hold_previous_endpoint":
                    raise ValueError(
                        f"source_target_signal is incompatible with hold_previous_endpoint "
                        f"for {eef_name} subtask {subtask_ind}"
                    )
                if source_target_signal not in source_info.subtask_term_signals:
                    raise KeyError(
                        f"Source demo {selected_demo_ind} has no subtask signal "
                        f"{source_target_signal!r}"
                    )
                signal = source_info.subtask_term_signals[source_target_signal]
                signal_indices = torch.nonzero(signal.flatten().bool(), as_tuple=False)
                if signal_indices.numel() == 0:
                    raise ValueError(
                        f"Source demo {selected_demo_ind} never raises subtask signal "
                        f"{source_target_signal!r}"
                    )
                source_index = int(signal_indices[0, 0]) + int(
                    getattr(subtask_cfg, "source_target_signal_offset_steps", 0)
                )
            else:
                source_index = int(end_ind) - 1
                if getattr(subtask_cfg, "source_joint_target_first_frame", False):
                    source_index = 0
                if source_joint_mode == "hold_previous_endpoint":
                    source_index = max(int(start_ind) - 1, 0)
            source_joint_trajectory = source_joint_positions[eef_name]
            if not 0 <= source_index < source_joint_trajectory.shape[0]:
                raise IndexError(
                    f"Source joint index {source_index} is outside demo length "
                    f"{source_joint_trajectory.shape[0]}"
                )
            joint_target = source_joint_trajectory[source_index].clone()

        noise_degrees = float(getattr(subtask_cfg, "source_joint_target_noise_deg", 0.0))
        if noise_degrees:
            arm_limits = arm_joint_limits(self.env, eef_name)[env_id]
            joint_target = sample_joint_target_within_limits(
                joint_target, arm_limits, noise_degrees
            )

        trajectory.source_joint_mode = source_joint_mode
        trajectory.source_joint_target = joint_target
        trajectory.source_joint_index = source_index
        return trajectory

    DataGenerator.generate_eef_subtask_trajectory = _generate_with_optional_source_joint_target

    _orig_merge = DataGenerator.merge_eef_subtask_trajectory

    def _merge_with_optional_source_joint_target(
        self,
        env_id,
        eef_name,
        subtask_index,
        prev_executed_traj,
        subtask_trajectory,
    ):
        source_joint_mode = getattr(subtask_trajectory, "source_joint_mode", None)
        source_joint_target = getattr(subtask_trajectory, "source_joint_target", None)
        merged = _orig_merge(
            self,
            env_id,
            eef_name,
            subtask_index,
            prev_executed_traj,
            subtask_trajectory,
        )
        if source_joint_mode is None:
            return merged
        if not merged:
            raise RuntimeError(
                f"Joint-space {eef_name} subtask {subtask_index} produced no waypoints"
            )

        target = source_joint_target.to(device=self.env.device, dtype=torch.float32)
        dof = len(arm_joint_ids(self.env, eef_name))
        if target.shape != (dof,):
            raise ValueError(
                f"Expected {dof} source joints for {eef_name}, got shape {tuple(target.shape)}"
            )

        if source_joint_mode == "interpolate":
            start = arm_joint_pos(self.env, eef_name)[env_id].clone()
            num_waypoints = len(merged)
            # A SEQUENTIAL latter subtask has one exact copy of the previous
            # waypoint prepended by hold_sequential_constraint_at_zero(). Preserve
            # that waypoint as a true hold. Otherwise, replacing it with target
            # 1/N would let the arm creep one interpolation step before its gate
            # opens. Begin the N-command joint ramp at the following waypoint.
            is_sequential_latter = any(
                constraint.constraint_type == SubTaskConstraintType.SEQUENTIAL
                and tuple(constraint.eef_subtask_constraint_tuple[1])
                == (eef_name, subtask_index)
                for constraint in self.env_cfg.task_constraint_configs
            )
            hold_prefix_targets = []
            if is_sequential_latter:
                held_target = getattr(
                    merged[0].pose, "mimic_joint_position_target", None
                )
                if held_target is None:
                    held_target = start
                else:
                    held_target = held_target.to(
                        device=self.env.device, dtype=torch.float32
                    ).clone()
                hold_prefix_targets.append(held_target)
                # Preserve command continuity from the exact gated hold rather
                # than interpolating from a possibly lagging physical state.
                start = held_target

            num_ramp_waypoints = num_waypoints - len(hold_prefix_targets)
            num_interpolation_commands = getattr(
                self.env_cfg.subtask_configs[eef_name][subtask_index],
                "source_joint_interpolation_commands",
                None,
            )
            if num_interpolation_commands is None:
                num_interpolation_commands = num_ramp_waypoints
            if not 1 <= num_interpolation_commands <= num_ramp_waypoints:
                raise ValueError(
                    "source_joint_interpolation_commands must be in "
                    f"[1, {num_ramp_waypoints}] "
                    f"for {eef_name} subtask {subtask_index}, got "
                    f"{num_interpolation_commands}"
                )
            from .mimic_joint_targets import interpolate_joint_targets

            progress = (torch.arange(1, num_ramp_waypoints + 1, device=start.device,
                                     dtype=start.dtype) / num_interpolation_commands).clamp(max=1.0)
            ramp_targets = interpolate_joint_targets(start, target, progress).unbind()
            joint_targets = [*hold_prefix_targets, *ramp_targets]
        else:
            joint_targets = [target.clone() for _ in merged]

        for waypoint, joint_target in zip(merged, joint_targets, strict=True):
            # MultiWaypoint passes this pose tensor directly to YamMimicEnv. Torch
            # tensors retain custom attributes through Waypoint deepcopy.
            waypoint.pose.mimic_joint_position_target = joint_target
        return merged

    DataGenerator.merge_eef_subtask_trajectory = _merge_with_optional_source_joint_target

    from isaaclab_mimic.datagen.waypoint import MultiWaypoint
    from .mimic_joint_targets import apply_joint_target_segments

    original_execute = MultiWaypoint.execute

    async def execute_joint_segments(self, env, success_term, env_id=0, env_action_queue=None):
        apply_joint_target_segments(self, env, env_id)
        return await original_execute(self, env, success_term, env_id, env_action_queue)

    MultiWaypoint.execute = execute_joint_segments


# Let selected transitions interpolate from the live EEF pose.
#
# The global MimicGen setting normally begins each interpolation from the previous
# source target pose. After a joint-space hold, the arm physically
# holds one exact source joint pose while the Cartesian metadata continues through
# later source frames. This opt-in replaces only the previous pose used to seed the
# selected interpolation; all other subtasks retain standard MimicGen behavior.

_PATCHED_CURRENT_EEF_INTERPOLATION = False


def enable_current_eef_interpolation_subtasks():
    """Enable ``interpolate_from_current_eef=True`` on individual subtasks."""
    global _PATCHED_CURRENT_EEF_INTERPOLATION
    if _PATCHED_CURRENT_EEF_INTERPOLATION:
        return
    _PATCHED_CURRENT_EEF_INTERPOLATION = True

    from isaaclab_mimic.datagen.data_generator import DataGenerator

    _orig_merge = DataGenerator.merge_eef_subtask_trajectory

    def _merge_with_optional_current_eef_start(
        self,
        env_id,
        eef_name,
        subtask_index,
        prev_executed_traj,
        subtask_trajectory,
    ):
        subtask_cfg = self.env_cfg.subtask_configs[eef_name][subtask_index]
        if not getattr(subtask_cfg, "interpolate_from_current_eef", False):
            return _orig_merge(
                self,
                env_id,
                eef_name,
                subtask_index,
                prev_executed_traj,
                subtask_trajectory,
            )
        if not prev_executed_traj:
            raise RuntimeError(
                f"{eef_name} subtask {subtask_index} requested live-EEF interpolation "
                "without a previous trajectory"
            )

        # Preserve the previous waypoint's gripper and optional exact joint target,
        # but seed Cartesian interpolation from the physical held pose. The copied
        # previous trajectory is local to this merge and cannot affect other arms.
        previous_for_merge = deepcopy(prev_executed_traj)
        previous_pose = previous_for_merge[-1].pose
        source_joint_target = getattr(
            previous_pose, "mimic_joint_position_target", None
        )
        current_pose = self.env.get_robot_eef_pose(
            env_ids=[env_id], eef_name=eef_name
        )[0]
        if source_joint_target is not None:
            current_pose.mimic_joint_position_target = source_joint_target.clone()
        previous_for_merge[-1].pose = current_pose

        return _orig_merge(
            self,
            env_id,
            eef_name,
            subtask_index,
            previous_for_merge,
            subtask_trajectory,
        )

    DataGenerator.merge_eef_subtask_trajectory = _merge_with_optional_current_eef_start


# Let an object-frame subtask skip an initially backward segment. The
# complete source trajectories are still transformed up front; this patch only
# chooses a later source timestamp before the ordinary interpolation and replay
# are constructed. Coordinated subtasks share one timestamp, while an explicitly
# opted-in single-EEF subtask uses the same selection rule for one arm.

_PATCHED_COORDINATED_FORWARD_START = False


def _select_coordinated_forward_start_index(
    *,
    source_reference_poses,
    source_moving_object_poses,
    source_eef_target_poses,
    current_reference_pose,
    current_moving_object_pose,
    current_eef_poses,
    start_index,
    end_index,
    forward_margin_m,
    require_forward=True,
):
    """Return the nearest shared source index, optionally requiring forward motion.

    ``forward`` is defined by the horizontal vector from the currently carried
    object to the destination reference object. Every candidate source frame is
    first transformed into the current reference-object frame, exactly as
    MimicGen will transform the ensuing subtask. A candidate is feasible only
    when the carried object and every EEF lie at or beyond their current position
    along that direction. Among feasible frames, the minimum summed Cartesian
    EEF distance is selected; ``torch.argmin`` makes ties prefer the earliest
    source frame. When ``require_forward`` is false, only transformed Cartesian
    EEF distance is considered. This is useful for a free-space observation
    motion where the desired direction is encoded by the source trajectory rather
    than by progress of the carried object toward the destination.
    """
    if not source_eef_target_poses:
        raise ValueError("Coordinated forward-start selection requires at least one EEF")
    if not 0 <= start_index < end_index <= source_reference_poses.shape[0]:
        raise ValueError(
            f"Invalid coordinated forward-start range [{start_index}, {end_index}) "
            f"for source length {source_reference_poses.shape[0]}"
        )

    device = current_reference_pose.device
    dtype = current_reference_pose.dtype
    source_reference_poses = source_reference_poses[start_index:end_index].to(
        device=device, dtype=dtype
    )
    # Map each source frame through the destination object's current pose. The
    # reference object is normally static, but using its per-frame source pose
    # also handles small recorded physics drift correctly.
    reference_delta = torch.matmul(
        current_reference_pose.unsqueeze(0),
        PoseUtils.pose_inv(source_reference_poses),
    )
    num_candidates = end_index - start_index
    feasible = torch.ones(num_candidates, dtype=torch.bool, device=device)
    total_eef_distance = torch.zeros(num_candidates, dtype=dtype, device=device)

    direction_xy = None
    if require_forward:
        source_moving_object_poses = source_moving_object_poses[start_index:end_index].to(
            device=device, dtype=dtype
        )
        transformed_moving_object_poses = torch.matmul(
            reference_delta, source_moving_object_poses
        )
        direction_xy = (
            current_reference_pose[:2, 3] - current_moving_object_pose[:2, 3]
        )
        direction_norm = torch.linalg.norm(direction_xy)
        if float(direction_norm) <= 1.0e-6:
            # This should be rare for a transport subtask. Fall back to the nominal
            # transformed object's net motion rather than assuming a world axis.
            direction_xy = (
                transformed_moving_object_poses[-1, :2, 3]
                - current_moving_object_pose[:2, 3]
            )
            direction_norm = torch.linalg.norm(direction_xy)
        if float(direction_norm) <= 1.0e-6:
            return None
        direction_xy = direction_xy / direction_norm
        moving_progress = torch.sum(
            (
                transformed_moving_object_poses[:, :2, 3]
                - current_moving_object_pose[:2, 3]
            )
            * direction_xy,
            dim=-1,
        )
        feasible &= moving_progress >= forward_margin_m

    for eef_name, source_target_poses in source_eef_target_poses.items():
        transformed_targets = torch.matmul(
            reference_delta,
            source_target_poses[start_index:end_index].to(
                device=device, dtype=dtype
            ),
        )
        current_eef_pose = current_eef_poses[eef_name].to(
            device=device, dtype=dtype
        )
        displacement = transformed_targets[:, :3, 3] - current_eef_pose[:3, 3]
        if require_forward:
            forward_progress = torch.sum(
                displacement[:, :2] * direction_xy,
                dim=-1,
            )
            feasible &= forward_progress >= forward_margin_m
        total_eef_distance += torch.linalg.norm(displacement, dim=-1)

    feasible_indices = torch.nonzero(feasible, as_tuple=False).flatten()
    if feasible_indices.numel() == 0:
        return None
    nearest_local_index = feasible_indices[
        torch.argmin(total_eef_distance[feasible_indices])
    ]
    return start_index + int(nearest_local_index)


def enable_coordinated_forward_start_subtasks():
    """Enable dynamic source starts for configured object-frame subtasks.

    A flagged subtask must define ``dynamic_forward_start_object_ref`` (the
    carried object). Its ordinary ``object_ref`` is the destination reference.
    All EEFs with the same flagged subtask index are evaluated together and
    receive the same absolute source start, preserving bimanual synchronization.
    By default at least two EEFs are required. A task may explicitly set
    ``dynamic_forward_start_min_eefs=1`` for a single-arm carrying motion.
    Setting ``dynamic_forward_start_require_forward=False`` selects purely by
    nearest transformed EEF position. ``dynamic_forward_start_search_start_signal`` may advance the beginning of
    the scan past source waiting motion, while
    ``dynamic_forward_start_search_end_signal`` may restrict the scan to the
    free-space portion before a latched source signal such as ``above_obj1``.
    ``dynamic_forward_start_direction='eef_to_reference'`` instead handles a
    single-arm approach to a stationary object: forward is wrist-to-object in
    3D, and no feasible pre-grasp point raises an error rather than falling back.
    """
    global _PATCHED_COORDINATED_FORWARD_START
    if _PATCHED_COORDINATED_FORWARD_START:
        return
    _PATCHED_COORDINATED_FORWARD_START = True

    from isaaclab_mimic.datagen.data_generator import DataGenerator

    _orig_generate = DataGenerator.generate_eef_subtask_trajectory

    def _generate_with_coordinated_forward_start(
        self,
        env_id,
        eef_name,
        subtask_ind,
        all_randomized_subtask_boundaries,
        runtime_subtask_constraints_dict,
        selected_src_demo_inds,
    ):
        subtask_cfg = self.env_cfg.subtask_configs[eef_name][subtask_ind]
        moving_object_ref = getattr(
            subtask_cfg, "dynamic_forward_start_object_ref", None
        )
        if moving_object_ref is None:
            return _orig_generate(
                self,
                env_id,
                eef_name,
                subtask_ind,
                all_randomized_subtask_boundaries,
                runtime_subtask_constraints_dict,
                selected_src_demo_inds,
            )

        reference_object_ref = subtask_cfg.object_ref
        direction_mode = getattr(subtask_cfg, "dynamic_forward_start_direction", "object_to_reference")
        if direction_mode != "object_to_reference":
            raise ValueError(f"Unknown dynamic forward-start direction: {direction_mode!r}")
        if reference_object_ref is None:
            raise ValueError(
                f"Dynamic forward-start {eef_name} subtask {subtask_ind} "
                "requires an object_ref destination"
            )
        selected_demo_ind = selected_src_demo_inds[eef_name]
        if selected_demo_ind is None:
            raise RuntimeError(
                f"Dynamic forward-start {eef_name} subtask {subtask_ind} was "
                "requested before a source demo was selected"
            )

        coordinated_eefs = [
            candidate_eef
            for candidate_eef, candidate_subtasks in self.env_cfg.subtask_configs.items()
            if subtask_ind < len(candidate_subtasks)
            and getattr(
                candidate_subtasks[subtask_ind],
                "dynamic_forward_start_object_ref",
                None,
            )
            == moving_object_ref
            and candidate_subtasks[subtask_ind].object_ref == reference_object_ref
        ]
        minimum_eefs = int(
            getattr(subtask_cfg, "dynamic_forward_start_min_eefs", 2)
        )
        if minimum_eefs < 1:
            raise ValueError(
                f"Dynamic forward-start {eef_name} subtask {subtask_ind} has "
                f"invalid dynamic_forward_start_min_eefs={minimum_eefs}"
            )
        if len(coordinated_eefs) < minimum_eefs:
            raise ValueError(
                f"Dynamic forward-start subtask {subtask_ind} requires at least "
                f"{minimum_eefs} EEF(s), found {coordinated_eefs}"
            )
        if any(
            selected_src_demo_inds[candidate_eef] != selected_demo_ind
            for candidate_eef in coordinated_eefs
        ):
            raise ValueError(
                "Dynamic forward-start requires every coordinated EEF to use "
                "the same source demo"
            )

        starts = []
        ends = []
        for candidate_eef in coordinated_eefs:
            start, end = all_randomized_subtask_boundaries[candidate_eef][
                selected_demo_ind, subtask_ind
            ]
            starts.append(int(start))
            ends.append(int(end))
        common_start = max(starts)
        common_end = min(ends)

        source_info = self.src_demo_datagen_info_pool.datagen_infos[
            selected_demo_ind
        ]
        search_start_signal = getattr(
            subtask_cfg,
            "dynamic_forward_start_search_start_signal",
            None,
        )
        if search_start_signal is not None:
            if search_start_signal not in source_info.subtask_term_signals:
                raise KeyError(
                    f"Source demo {selected_demo_ind} has no dynamic start lower "
                    f"limit signal {search_start_signal!r}"
                )
            signal_indices = torch.nonzero(
                source_info.subtask_term_signals[search_start_signal]
                .flatten()
                .bool(),
                as_tuple=False,
            )
            if signal_indices.numel() == 0:
                raise ValueError(
                    f"Source demo {selected_demo_ind} never raises dynamic start "
                    f"lower limit signal {search_start_signal!r}"
                )
            common_start = max(common_start, int(signal_indices[0, 0]))

        search_end_signal = getattr(
            subtask_cfg,
            "dynamic_forward_start_search_end_signal",
            None,
        )
        if search_end_signal is not None:
            if search_end_signal not in source_info.subtask_term_signals:
                raise KeyError(
                    f"Source demo {selected_demo_ind} has no dynamic start limit "
                    f"signal {search_end_signal!r}"
                )
            signal_indices = torch.nonzero(
                source_info.subtask_term_signals[search_end_signal]
                .flatten()
                .bool(),
                as_tuple=False,
            )
            if signal_indices.numel() == 0:
                raise ValueError(
                    f"Source demo {selected_demo_ind} never raises dynamic start "
                    f"limit signal {search_end_signal!r}"
                )
            signal_index = int(signal_indices[0, 0])
            if signal_index > common_start:
                common_end = min(common_end, signal_index)

        current_object_poses = self.env.get_object_poses(env_ids=[env_id])
        if moving_object_ref not in current_object_poses:
            raise KeyError(
                f"Current object poses do not contain carried object "
                f"{moving_object_ref!r}"
            )
        if reference_object_ref not in current_object_poses:
            raise KeyError(
                f"Current object poses do not contain destination object "
                f"{reference_object_ref!r}"
            )

        # The two coordinated EEFs can enter this subtask one simulator step
        # apart. Cache the first arm's decision in this generation trial's
        # runtime-constraint dictionary so the second arm uses the same absolute
        # source timestamp even if the live pot/EEF poses changed meanwhile.
        cache_key = (
            "_dc_coordinated_forward_start",
            subtask_ind,
            moving_object_ref,
            reference_object_ref,
            selected_demo_ind,
            direction_mode,
        )
        if cache_key in runtime_subtask_constraints_dict:
            selected_start = runtime_subtask_constraints_dict[cache_key]
        else:
            selected_start = _select_coordinated_forward_start_index(
                source_reference_poses=source_info.object_poses[reference_object_ref],
                source_moving_object_poses=source_info.object_poses[moving_object_ref],
                source_eef_target_poses={
                    candidate_eef: source_info.target_eef_pose[candidate_eef]
                    for candidate_eef in coordinated_eefs
                },
                current_reference_pose=current_object_poses[reference_object_ref][0],
                current_moving_object_pose=current_object_poses[moving_object_ref][0],
                current_eef_poses={
                    candidate_eef: self.env.get_robot_eef_pose(
                        env_ids=[env_id], eef_name=candidate_eef
                    )[0]
                    for candidate_eef in coordinated_eefs
                },
                start_index=common_start,
                end_index=common_end,
                forward_margin_m=float(
                    getattr(subtask_cfg, "dynamic_forward_start_margin_m", 0.0)
                ),
                require_forward=bool(
                    getattr(subtask_cfg, "dynamic_forward_start_require_forward", True)
                ),
            )
            if selected_start is None:
                selected_start = common_start
            runtime_subtask_constraints_dict[cache_key] = selected_start

        redirected_boundaries = dict(all_randomized_subtask_boundaries)
        for candidate_eef in coordinated_eefs:
            redirected_boundaries[candidate_eef] = (
                all_randomized_subtask_boundaries[candidate_eef].copy()
            )
            _, original_end = redirected_boundaries[candidate_eef][
                selected_demo_ind, subtask_ind
            ]
            redirected_boundaries[candidate_eef][
                selected_demo_ind, subtask_ind
            ] = (selected_start, original_end)

        return _orig_generate(
            self,
            env_id,
            eef_name,
            subtask_ind,
            redirected_boundaries,
            runtime_subtask_constraints_dict,
            selected_src_demo_inds,
        )

    DataGenerator.generate_eef_subtask_trajectory = (
        _generate_with_coordinated_forward_start
    )


# Select the first source demo by nearest neighbor of a specified anchor object,
# regardless of that subtask's own object_ref.
#
# Useful when the first subtask uses a fixed reference (random selection by
# default) but the source demos vary mainly in one object's pose: redirecting to
# nearest-neighbor by that anchor object selects the demo whose anchor pose is
# closest to the generated episode's, improving transfer.

_PATCHED_FIRST_SUBTASK_SEL = False


def select_first_subtask_by_object(
    anchor_object: str,
    nn_k: int = 1,
    pos_weight: float = 1.0,
    rot_weight: float = 0.0,
):
    """Redirect first-subtask source-demo selection to nearest-neighbor on ``anchor_object``.

    Only intercepts calls where ``subtask_object_name == "fixed_ref"`` and
    ``selection_strategy_name == "random"`` so per-subtask NN calls are unaffected.

    Args:
        anchor_object: Key in ``get_object_poses()`` to use as the NN target (e.g. ``"obj_1"``).
        nn_k: Number of nearest neighbours to sample from.
        pos_weight: Positional weight for the NN distance metric.
        rot_weight: Rotational weight. Set to 0 when only position varies in the source pool.

    Safe to call multiple times - only patches once.
    """
    global _PATCHED_FIRST_SUBTASK_SEL
    if _PATCHED_FIRST_SUBTASK_SEL:
        return
    _PATCHED_FIRST_SUBTASK_SEL = True

    from isaaclab_mimic.datagen.data_generator import DataGenerator

    _orig_select = DataGenerator.select_source_demo
    _orig_generate_subtask = DataGenerator.generate_eef_subtask_trajectory

    def _generate_with_selection_env(self, env_id, *args, **kwargs):
        # select_source_demo does not receive env_id in the upstream API. Carry
        # it through this synchronous call so parallel environments each use
        # their own anchor pose for first-subtask nearest-neighbor selection.
        previous = getattr(self, "_mimic_selection_env_id", None)
        self._mimic_selection_env_id = int(env_id)
        try:
            return _orig_generate_subtask(self, env_id, *args, **kwargs)
        finally:
            self._mimic_selection_env_id = previous

    def _select_source_by_object(
        self,
        eef_name,
        eef_pose,
        object_pose,
        src_demo_current_subtask_boundaries,
        subtask_object_name,
        selection_strategy_name,
        selection_strategy_kwargs=None,
    ):
        if subtask_object_name == "fixed_ref" and selection_strategy_name == "random":
            env_id = getattr(self, "_mimic_selection_env_id", None)
            if env_id is None:
                if self.env.num_envs != 1:
                    raise RuntimeError("Missing env_id for parallel source selection")
                env_id = 0
            try:
                # Keep as torch.Tensor - selection_strategy.py asserts this type.
                anchor_pose = self.env.get_object_poses(env_ids=[env_id])[anchor_object][0]
            except Exception:
                return _orig_select(
                    self, eef_name, eef_pose, object_pose,
                    src_demo_current_subtask_boundaries,
                    subtask_object_name, selection_strategy_name,
                    selection_strategy_kwargs,
                )
            return _orig_select(
                self,
                eef_name=eef_name,
                eef_pose=eef_pose,
                object_pose=anchor_pose,
                src_demo_current_subtask_boundaries=src_demo_current_subtask_boundaries,
                subtask_object_name=anchor_object,
                selection_strategy_name="nearest_neighbor_object",
                selection_strategy_kwargs={
                    "nn_k": nn_k,
                    "pos_weight": pos_weight,
                    "rot_weight": rot_weight,
                },
            )
        return _orig_select(
            self, eef_name, eef_pose, object_pose,
            src_demo_current_subtask_boundaries,
            subtask_object_name, selection_strategy_name,
            selection_strategy_kwargs,
        )

    DataGenerator.generate_eef_subtask_trajectory = _generate_with_selection_env
    DataGenerator.select_source_demo = _select_source_by_object


# Start a coordinated handover at the nearest higher wrist waypoint.

_PATCHED_NEAREST_HIGHER_START = False


class MimicTrialRejected(RuntimeError):
    """Reject and resample one randomized MimicGen attempt safely."""


class NearestHigherStartUnavailable(MimicTrialRejected):
    """Reject one randomized attempt when no strictly higher waypoint exists."""


def enable_nearest_higher_start_subtasks():
    """Dynamically advance configured coordinated subtasks to a higher EEF target.

    Every subtask sharing ``nearest_higher_start_group`` is redirected to one
    source timestamp. Candidate right-wrist targets are transformed into the
    live reference-object frame, filtered to those strictly above the live
    wrist, and ranked by Cartesian distance. An optional signal may restrict the
    scan when a task requires a narrower phase.
    """
    global _PATCHED_NEAREST_HIGHER_START
    if _PATCHED_NEAREST_HIGHER_START:
        return
    _PATCHED_NEAREST_HIGHER_START = True

    from isaaclab_mimic.datagen.data_generator import DataGenerator

    _orig_generate = DataGenerator.generate_eef_subtask_trajectory

    def _generate_with_nearest_higher_start(
        self,
        env_id,
        eef_name,
        subtask_ind,
        all_randomized_subtask_boundaries,
        runtime_subtask_constraints_dict,
        selected_src_demo_inds,
    ):
        subtask_cfg = self.env_cfg.subtask_configs[eef_name][subtask_ind]
        group = getattr(subtask_cfg, "nearest_higher_start_group", None)
        if group is None:
            return _orig_generate(
                self,
                env_id,
                eef_name,
                subtask_ind,
                all_randomized_subtask_boundaries,
                runtime_subtask_constraints_dict,
                selected_src_demo_inds,
            )

        members = []
        for candidate_eef, candidate_subtasks in self.env_cfg.subtask_configs.items():
            for candidate_ind, candidate_cfg in enumerate(candidate_subtasks):
                if getattr(candidate_cfg, "nearest_higher_start_group", None) == group:
                    members.append((candidate_eef, candidate_ind, candidate_cfg))
        if len(members) < 2:
            raise ValueError(
                f"Nearest-higher group {group!r} must contain coordinated subtasks"
            )

        selected_demo_ind = selected_src_demo_inds[eef_name]
        if selected_demo_ind is None:
            selected = {
                selected_src_demo_inds[member_eef]
                for member_eef, _, _ in members
                if selected_src_demo_inds[member_eef] is not None
            }
            if len(selected) != 1:
                raise RuntimeError(
                    f"Nearest-higher group {group!r} has no unique selected source demo"
                )
            selected_demo_ind = selected.pop()
        if any(
            selected_src_demo_inds[member_eef] not in {None, selected_demo_ind}
            for member_eef, _, _ in members
        ):
            raise ValueError(
                f"Nearest-higher group {group!r} must share one source demo"
            )

        target_eefs = {
            getattr(member_cfg, "nearest_higher_start_eef", None)
            for _, _, member_cfg in members
        }
        if len(target_eefs) != 1 or None in target_eefs:
            raise ValueError(
                f"Nearest-higher group {group!r} must name one target EEF"
            )
        target_eef = target_eefs.pop()

        starts = []
        ends = []
        reference_objects = set()
        margins = set()
        end_signals = set()
        for member_eef, member_ind, member_cfg in members:
            start, end = all_randomized_subtask_boundaries[member_eef][
                selected_demo_ind, member_ind
            ]
            starts.append(int(start))
            ends.append(int(end))
            reference_objects.add(member_cfg.object_ref)
            margins.add(float(member_cfg.nearest_higher_start_margin_m))
            end_signals.add(member_cfg.nearest_higher_start_search_end_signal)
        if len(reference_objects) != 1 or None in reference_objects:
            raise ValueError(
                f"Nearest-higher group {group!r} must share one object reference"
            )
        if len(margins) != 1 or len(end_signals) != 1:
            raise ValueError(
                f"Nearest-higher group {group!r} has inconsistent selection settings"
            )

        source_info = self.src_demo_datagen_info_pool.datagen_infos[selected_demo_ind]
        common_start = max(starts)
        common_end = min(ends)
        end_signal = end_signals.pop()
        if end_signal is not None:
            if end_signal not in source_info.subtask_term_signals:
                raise KeyError(
                    f"Source demo {selected_demo_ind} has no nearest-higher limit "
                    f"signal {end_signal!r}"
                )
            signal_indices = torch.nonzero(
                source_info.subtask_term_signals[end_signal].flatten().bool(),
                as_tuple=False,
            )
            if signal_indices.numel() == 0:
                raise ValueError(
                    f"Source demo {selected_demo_ind} never raises nearest-higher "
                    f"limit signal {end_signal!r}"
                )
            common_end = min(common_end, int(signal_indices[0, 0]))
        if common_start >= common_end:
            raise ValueError(
                f"Nearest-higher group {group!r} has empty search interval "
                f"[{common_start}, {common_end})"
            )

        cache_key = (
            "_dc_nearest_higher_start",
            group,
            selected_demo_ind,
            env_id,
        )
        if cache_key in runtime_subtask_constraints_dict:
            selected_start = runtime_subtask_constraints_dict[cache_key]
        else:
            reference_object = reference_objects.pop()
            current_reference = self.env.get_object_poses(env_ids=[env_id])[
                reference_object
            ][0]
            current_eef = self.env.get_robot_eef_pose(
                env_ids=[env_id], eef_name=target_eef
            )[0]
            source_reference = source_info.object_poses[reference_object][
                common_start:common_end
            ].to(device=current_eef.device, dtype=current_eef.dtype)
            source_targets = source_info.target_eef_pose[target_eef][
                common_start:common_end
            ].to(device=current_eef.device, dtype=current_eef.dtype)
            deltas = torch.matmul(
                current_reference.unsqueeze(0),
                PoseUtils.pose_inv(source_reference),
            )
            transformed_targets = torch.matmul(deltas, source_targets)
            displacement = transformed_targets[:, :3, 3] - current_eef[:3, 3]
            margin = margins.pop()
            feasible = displacement[:, 2] > margin
            feasible_indices = torch.nonzero(feasible, as_tuple=False).flatten()
            if feasible_indices.numel() == 0:
                raise NearestHigherStartUnavailable(
                    f"Nearest-higher group {group!r} found no {target_eef} "
                    f"target above the live wrist in [{common_start}, {common_end})"
                )
            distances = torch.linalg.norm(displacement, dim=-1)
            local_index = feasible_indices[
                torch.argmin(distances[feasible_indices])
            ]
            selected_start = common_start + int(local_index)
            runtime_subtask_constraints_dict[cache_key] = selected_start
            print(
                f"[NEAREST-HIGHER-START] env={env_id} group={group} "
                f"source={selected_demo_ind} index={selected_start} "
                f"delta_z_mm={float(displacement[local_index, 2]) * 1000:.2f} "
                f"distance_mm={float(distances[local_index]) * 1000:.2f}",
                flush=True,
            )

        redirected_boundaries = dict(all_randomized_subtask_boundaries)
        for member_eef, member_ind, _ in members:
            redirected_boundaries[member_eef] = redirected_boundaries[
                member_eef
            ].copy()
            _, original_end = redirected_boundaries[member_eef][
                selected_demo_ind, member_ind
            ]
            redirected_boundaries[member_eef][
                selected_demo_ind, member_ind
            ] = (selected_start, original_end)

        return _orig_generate(
            self,
            env_id,
            eef_name,
            subtask_ind,
            redirected_boundaries,
            runtime_subtask_constraints_dict,
            selected_src_demo_inds,
        )

    DataGenerator.generate_eef_subtask_trajectory = (
        _generate_with_nearest_higher_start
    )

    # IsaacLab's stock async worker re-raises every trajectory-construction
    # exception. With multiple environments, one infeasible randomized reset
    # then removes that environment's producer and deadlocks the shared action
    # queue. Treat only this expected geometric infeasibility as a failed
    # attempt and immediately reset/resample it; all other exceptions retain
    # the stock fail-fast behavior. A lower source waypoint is never selected.
    from isaaclab_mimic.datagen import generation as generation_module

    async def _run_data_generator_rejecting_unavailable_higher_start(
        env,
        env_id,
        env_reset_queue,
        env_action_queue,
        data_generator,
        success_term,
        pause_subtask=False,
        motion_planner=None,
    ):
        while True:
            try:
                results = await data_generator.generate(
                    env_id=env_id,
                    success_term=success_term,
                    env_reset_queue=env_reset_queue,
                    env_action_queue=env_action_queue,
                    pause_subtask=pause_subtask,
                    motion_planner=motion_planner,
                )
            except MimicTrialRejected as exc:
                # ``DataGenerator.generate`` resets the HDF5 recorder at the
                # beginning of the next attempt, but the separately attached
                # LeRobot recorder owns a per-environment frame buffer that is
                # not part of that reset.  Drop this rejected attempt now so
                # its frames cannot be prepended to the next successful demo.
                lerobot_recorder = getattr(env, "lerobot_recorder", None)
                if lerobot_recorder is not None:
                    lerobot_recorder.discard_episode(env_id)
                generation_module.num_failures += 1
                generation_module.num_attempts += 1
                reason = type(exc).__name__
                print(
                    f"[MIMIC-TRIAL-REJECT] env={env_id} reason={reason}: {exc}; "
                    "resetting and resampling without executing an unsafe path",
                    flush=True,
                )
                continue
            except ValueError as exc:
                if "Source joint target for " not in str(exc) or "violates current USD limits" not in str(exc):
                    raise
                # Reject an incompatible exact-replay target without clamping it
                # or abandoning the other source demonstrations.
                lerobot_recorder = getattr(env, "lerobot_recorder", None)
                if lerobot_recorder is not None:
                    lerobot_recorder.discard_episode(env_id)
                generation_module.num_failures += 1
                generation_module.num_attempts += 1
                print(
                    f"[MIMIC-TRIAL-REJECT] env={env_id} reason=SourceJointTargetOutsideLimits: "
                    f"{exc}; resetting and resampling without executing an unsafe path",
                    flush=True,
                )
                continue
            except Exception:
                import sys
                import traceback

                sys.stderr.write(traceback.format_exc())
                sys.stderr.flush()
                raise

            if bool(results["success"]):
                generation_module.num_success += 1
            else:
                generation_module.num_failures += 1
            generation_module.num_attempts += 1

    generation_module.run_data_generator = (
        _run_data_generator_rejecting_unavailable_higher_start
    )
