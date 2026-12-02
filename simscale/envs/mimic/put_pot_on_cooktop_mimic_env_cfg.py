"""MimicGen subtasks for picking up a pot and placing it on a cooktop.

Both arms approach in the pot's frame, coordinate the lift and rotation, then
move together in the cooktop's frame for placement and release. The right arm
waits for the left approach. Source signals mark grasp and motion boundaries;
the final transition reproduces the recorded joint positions.
"""

from isaaclab.envs.mimic_env_cfg import (
    MimicEnvCfg,
    SubTaskConfig,
    SubTaskConstraintConfig,
    SubTaskConstraintType,
    SubTaskConstraintCoordinationScheme,
    DataGenConfig,
)
from isaaclab.utils import configclass

from simscale.envs.tasks.put_pot_on_cooktop_manager_cfg import PutPotOnCooktopManagerEnvCfg


@configclass
class PotSubTaskConfig(SubTaskConfig):
    """PutPot-specific source-indexed subtask options."""

    source_endpoint_only: bool = False
    source_joint_mode: str | None = None
    source_joint_interpolation_commands: int | None = None
    source_start_signal: str | None = None
    source_start_signal_offset_steps: int = 0
    dynamic_forward_start_object_ref: str | None = None
    dynamic_forward_start_search_end_signal: str | None = None
    dynamic_forward_start_margin_m: float = 0.0


@configclass
class PutPotOnCooktopMimicEnvCfg(PutPotOnCooktopManagerEnvCfg, MimicEnvCfg):
    """MimicGen config for bimanual PutPotOnCooktop."""

    def configure_init_joint_pos_randomization(self, init_joint_pos_randomization: float):
        """Randomize only the six arm joints, leaving gripper joints at home."""
        arm_joints = [f"joint{index}" for index in range(1, 7)]
        for side in ("left", "right"):
            event = getattr(self.events, f"reset_robot_arms_{side}")
            event.params["asset_cfg"].joint_names = arm_joints
        super().configure_init_joint_pos_randomization(init_joint_pos_randomization)

    def __post_init__(self):
        super().__post_init__()

        self.datagen_config = DataGenConfig()
        self.datagen_config.name = "put_pot_on_cooktop_bimanual_mimic"
        self.datagen_config.generation_guarantee = True
        self.datagen_config.generation_keep_failed = False
        self.datagen_config.generation_num_trials = 100
        self.datagen_config.generation_select_src_per_subtask = False
        self.datagen_config.generation_select_src_per_arm = False
        self.datagen_config.generation_transform_first_robot_pose = False
        self.datagen_config.generation_interpolate_from_last_target_pose = True
        self.datagen_config.seed = 1

        left_subtasks = []

        # Left 0: Approach + grasp. After the 30-step transition, retain the
        # pot-relative source approach through the first confirmed grasp frame.
        # The sequential right-arm gate is released only after this finishes.
        left_subtasks.append(
            SubTaskConfig(
                object_ref="pot",
                subtask_term_signal="left_grasping",
                first_subtask_start_offset_range=(30, 45),
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={
                    "nn_k": 1,
                    "pos_weight": 1.0,
                    "rot_weight": 3.0,
                },
                action_noise=0.0,
                num_interpolation_steps=30,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description="Left arm approaches and grasps the pot before releasing the right-arm gate",
            )
        )

        # Left 1: Pick + rotate in pot frame after the left grasp is established.
        # Offset (10,15) extends ~0.4 s past pot_ready, eating into early transport.
        left_subtasks.append(
            SubTaskConfig(
                object_ref="pot",
                subtask_term_signal="pot_ready",
                subtask_term_offset_range=(10, 15),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={
                    "nn_k": 2,
                    "pos_weight": 0.5,
                    "rot_weight": 5.0,
                },
                action_noise=0.0,
                num_interpolation_steps=2,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description="Left arm picks up and rotates the already-grasped pot",
            )
        )

        # Left 2: Dynamically crop the cooktop-frame replay to the nearest common
        # source timestamp where the carried pot and both EEFs have progressed
        # toward the cooktop. A 20-step bridge enters the cropped trajectory,
        # which continues through the first 30 frames after both arms release.
        left_subtasks.append(
            PotSubTaskConfig(
                object_ref="cooktop",
                subtask_term_signal="post_release_replay_done",
                subtask_term_offset_range=(0, 0),
                dynamic_forward_start_object_ref="pot",
                dynamic_forward_start_search_end_signal="above_obj1",
                dynamic_forward_start_margin_m=0.0,
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={
                    "nn_k": 2,
                    "pos_weight": 5.0,
                    "rot_weight": 1.0,
                },
                action_noise=0.0009,
                num_interpolation_steps=20,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description="Both arms transport, place, release, and replay 1.0 s of retreat in the cooktop frame",
            )
        )

        # Left 3: Exact final source joints. The final subtask's source boundary
        # extends to the episode end; endpoint-only retains only that last frame.
        # MimicGen adds the retained endpoint after the configured intermediate
        # interpolation steps, so 44 + 1 = 45 commands = exactly 1.5 s at 30 Hz.
        left_subtasks.append(
            PotSubTaskConfig(
                object_ref="fixed_ref",
                subtask_term_signal=None,
                selection_strategy="random",
                selection_strategy_kwargs={},
                action_noise=0.0,
                num_interpolation_steps=44,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                source_endpoint_only=True,
                source_joint_mode="interpolate",
                source_joint_interpolation_commands=45,
                description="Left arm interpolates for exactly 45 commands to the source demo's final actual joint pose",
            )
        )

        self.subtask_configs["left_arm"] = left_subtasks

        right_subtasks = []

        # Right 0 waits for the left approach, then interpolates for 50 steps.
        # Source replay starts at right_motion_started, about 1 s after motion
        # onset, and ends relative to both_grasping. The required zero offset
        # yields to the signal-based start when the trajectory is built.
        right_subtasks.append(
            PotSubTaskConfig(
                object_ref="pot",
                subtask_term_signal="both_grasping",
                first_subtask_start_offset_range=(0, 0),
                subtask_term_offset_range=(-75, -70),
                source_start_signal="right_motion_started",
                source_start_signal_offset_steps=0,
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={
                    "nn_k": 2,
                    "pos_weight": 1.0,
                    "rot_weight": 3.0,
                },
                action_noise=0.0,
                num_interpolation_steps=50,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description="Right arm interpolates to 1 s after source motion starts",
            )
        )

        # Right 1: Grasp + pick + rotate (COORDINATION with left 1).
        right_subtasks.append(
            SubTaskConfig(
                object_ref="pot",
                subtask_term_signal="pot_ready",
                subtask_term_offset_range=(10, 15),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={
                    "nn_k": 2,
                    "pos_weight": 0.5,
                    "rot_weight": 5.0,
                },
                action_noise=0.0,
                num_interpolation_steps=2,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description="Right arm grasps, picks up, and rotates pot",
            )
        )

        # Right 2: Use the same dynamically selected absolute source timestamp
        # and 20-step bridge as left 2, preserving bimanual synchronization.
        right_subtasks.append(
            PotSubTaskConfig(
                object_ref="cooktop",
                subtask_term_signal="post_release_replay_done",
                subtask_term_offset_range=(0, 0),
                dynamic_forward_start_object_ref="pot",
                dynamic_forward_start_search_end_signal="above_obj1",
                dynamic_forward_start_margin_m=0.0,
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={
                    "nn_k": 2,
                    "pos_weight": 5.0,
                    "rot_weight": 1.0,
                },
                action_noise=0.0,
                num_interpolation_steps=20,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description="Both arms transport, place, release, and replay 1.0 s of retreat in the cooktop frame",
            )
        )

        # Right 3: Match the left-arm final transition exactly: 44 intermediate
        # commands plus the retained source endpoint produce 45 joint commands.
        # Because coordinated L2/R2 have the same boundary and duration, L3/R3
        # begin on the same generated step and execute together.
        right_subtasks.append(
            PotSubTaskConfig(
                object_ref="fixed_ref",
                subtask_term_signal=None,
                selection_strategy="random",
                selection_strategy_kwargs={},
                action_noise=0.0,
                num_interpolation_steps=44,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                source_endpoint_only=True,
                source_joint_mode="interpolate",
                source_joint_interpolation_commands=45,
                description="Right arm interpolates for exactly 45 commands to the source demo's final actual joint pose",
            )
        )

        self.subtask_configs["right_arm"] = right_subtasks

        self.task_constraint_configs = [
            # Right arm approach waits until the left approach+grasp finishes.
            SubTaskConstraintConfig(
                eef_subtask_constraint_tuple=[("left_arm", 0), ("right_arm", 0)],
                constraint_type=SubTaskConstraintType.SEQUENTIAL,
                sequential_min_time_diff=-1,
            ),
            # Grasp + pick + rotate: both arms synchronized.
            SubTaskConstraintConfig(
                eef_subtask_constraint_tuple=[("left_arm", 1), ("right_arm", 1)],
                constraint_type=SubTaskConstraintType.COORDINATION,
                coordination_scheme=SubTaskConstraintCoordinationScheme.TRANSFORM,
                coordination_synchronize_start=False,
            ),
            # Transport + place: both arms synchronized.
            SubTaskConstraintConfig(
                eef_subtask_constraint_tuple=[("left_arm", 2), ("right_arm", 2)],
                constraint_type=SubTaskConstraintType.COORDINATION,
                coordination_scheme=SubTaskConstraintCoordinationScheme.TRANSFORM,
                coordination_synchronize_start=False,
            ),
        ]

        print(f"[INFO] PutPotOnCooktopMimicEnvCfg initialized:")
        print(f"  - Signals: left_grasping -> right_motion_started -> "
              f"both_grasping -> pot_ready -> above_obj1 -> both_released -> "
              f"post_release_replay_done")
        print(f"  - Left arm:  {len(left_subtasks)} subtasks "
              f"(approach+grasp, pick+rot, transport+place+retreat, final-joints[45cmd])")
        print(f"  - Right arm: {len(right_subtasks)} subtasks "
              f"(approach, grasp+pick+rot, transport+place+retreat, final-joints[45cmd])")
        print(f"  - Constraints: SEQ(left[0]->right[0]), "
              f"COORD(left[1]<->right[1]), COORD(left[2]<->right[2])")
        print(f"  - Right approach source starts at right_motion_started "
              f"(~30 frames after physical motion onset)")
        print(f"  - Left-to-right gate: right approach starts after the left grasp frame")
        print(f"  - Approach: left 30-step / right 50-step interpolation before retained source approach replay")
        print(f"  - Transport handoff: shared forward waypoint selection + 20-step interpolation")
        print(f"  - Tail: cooktop-frame replay for 30 frames after both release, "
              f"then synchronized 45-command final-joint interpolation")
