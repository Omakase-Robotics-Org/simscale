"""Optional live carried-object grasp correction for MimicGen subtasks."""

from __future__ import annotations

import math

import torch


def grasp_frame_correction(
    source_eef: torch.Tensor,
    source_object: torch.Tensor,
    live_eef: torch.Tensor,
    live_object: torch.Tensor,
) -> torch.Tensor:
    """Return the right-side wrist correction that preserves object motion.

    A generated waypoint transformed in the reference-object frame assumes the
    source object-to-wrist grasp. Right-multiplying the waypoint by this matrix
    makes the live carried object follow that same object trajectory despite a
    different live grasp.
    """

    return (
        torch.linalg.inv(source_eef)
        @ source_object
        @ torch.linalg.inv(live_object)
        @ live_eef
    )


def correction_magnitude(correction: torch.Tensor) -> tuple[float, float]:
    """Return translation in metres and rotation in radians."""

    translation = float(torch.linalg.vector_norm(correction[:3, 3]))
    cosine = ((torch.trace(correction[:3, :3]) - 1.0) / 2.0).clamp(-1, 1)
    rotation = float(torch.acos(cosine))
    return translation, rotation


def install_live_grasp_correction(
    *,
    max_translation_m: float = 0.035,
    max_rotation_deg: float = 20.0,
) -> None:
    """Install the opt-in correction on configured MimicGen subtasks.

    A subtask opts in by setting ``live_grasp_correction_object`` to the name
    of the carried object. The command-line flag in ``generate_dataset.py``
    controls whether this installer is called, so normal generation is
    unchanged unless explicitly enabled.
    """

    from isaaclab_mimic.datagen.data_generator import DataGenerator
    from simscale.utils.mimic_patches import MimicTrialRejected

    current = DataGenerator.generate_eef_subtask_trajectory
    if getattr(current, "_live_grasp_correction_installed", False):
        return

    max_rotation_rad = math.radians(max_rotation_deg)

    def generate_with_live_grasp_correction(
        self,
        env_id,
        eef_name,
        subtask_ind,
        all_randomized_subtask_boundaries,
        runtime_subtask_constraints_dict,
        selected_src_demo_inds,
    ):
        trajectory = current(
            self,
            env_id,
            eef_name,
            subtask_ind,
            all_randomized_subtask_boundaries,
            runtime_subtask_constraints_dict,
            selected_src_demo_inds,
        )
        cfg = self.env_cfg.subtask_configs[eef_name][subtask_ind]
        object_name = getattr(cfg, "live_grasp_correction_object", None)
        if not object_name:
            return trajectory

        source_index = selected_src_demo_inds[eef_name]
        source = self.src_demo_datagen_info_pool.datagen_infos[source_index]
        start, _ = all_randomized_subtask_boundaries[eef_name][source_index, subtask_ind]
        start = int(start)

        live_eef = self.env.get_robot_eef_pose(
            env_ids=[env_id], eef_name=eef_name
        )[0]
        live_object = self.env.get_object_poses(env_ids=[env_id])[object_name][0]
        source_eef = source.eef_pose[eef_name][start].to(live_eef)
        source_object = source.object_poses[object_name][start].to(live_eef)
        correction = grasp_frame_correction(
            source_eef,
            source_object,
            live_eef,
            live_object,
        )
        translation, rotation = correction_magnitude(correction)
        if translation > max_translation_m or rotation > max_rotation_rad:
            raise MimicTrialRejected(
                f"Env {env_id}: live {object_name} grasp correction exceeds "
                f"{max_translation_m * 1000:.0f} mm / {max_rotation_deg:.0f} deg "
                f"({translation * 1000:.1f} mm / {math.degrees(rotation):.1f} deg)"
            )

        # This includes the subtask's entry interpolation as well as every
        # replayed source waypoint, so correction begins before tree approach.
        for sequence in trajectory.waypoint_sequences:
            for waypoint in sequence.sequence:
                corrected = waypoint.pose @ correction
                corrected.__dict__.update(getattr(waypoint.pose, "__dict__", {}))
                waypoint.pose = corrected

        print(
            f"[LIVE-GRASP-CORRECTION] env={env_id} eef={eef_name} "
            f"object={object_name} source={source_index} start={start} "
            f"translation_mm={translation * 1000:.2f} "
            f"rotation_deg={math.degrees(rotation):.2f}",
            flush=True,
        )
        return trajectory

    generate_with_live_grasp_correction._live_grasp_correction_installed = True
    DataGenerator.generate_eef_subtask_trajectory = generate_with_live_grasp_correction
