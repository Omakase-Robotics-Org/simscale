"""MimicGen subtasks for the D1 coffee pour (right arm pours, left arm idle).

Right-arm subtask boundaries (source signals from :class:`D1CoffeePourMimicEnv`):

0. approach and grasp the handle, in the server frame, until ``grasped``;
1. lift and carry until the spout lip is over the cup (``over_cup``), in the cup frame;
2. pour: tilt past ``pour_tilt_deg`` and back below ``pour_end_tilt_deg`` (``pour_done``),
   in the cup frame;
3. set the server down, open and retreat, replayed in the robot frame to the end.

The left arm replays its source motion in the robot frame for the whole episode.
"""

from isaaclab.envs.mimic_env_cfg import DataGenConfig, MimicEnvCfg, SubTaskConfig
from isaaclab.utils import configclass

from simscale.envs.tasks.d1_coffee_pour_manager_cfg import D1CoffeePourManagerEnvCfg


def _subtask(object_ref, signal, description, *, offset=(0, 0), noise=0.0, interpolation=5,
             strategy="nearest_neighbor_object", first_offset=None):
    kwargs = dict(
        object_ref=object_ref,
        subtask_term_signal=signal,
        subtask_term_offset_range=offset,
        selection_strategy=strategy if object_ref is not None else "random",
        selection_strategy_kwargs={"nn_k": 3} if (object_ref is not None and strategy.startswith("nearest")) else {},
        action_noise=noise,
        num_interpolation_steps=interpolation,
        num_fixed_steps=0,
        apply_noise_during_interpolation=False,
        description=description,
    )
    if first_offset is not None:
        kwargs["first_subtask_start_offset_range"] = first_offset
    return SubTaskConfig(**kwargs)


@configclass
class D1CoffeePourMimicEnvCfg(D1CoffeePourManagerEnvCfg, MimicEnvCfg):
    """MimicGen configuration for ``D1-CoffeePour-Mimic-v0``."""

    def __post_init__(self):
        super().__post_init__()

        self.datagen_config = DataGenConfig()
        self.datagen_config.name = "d1_coffee_pour_mimic"
        self.datagen_config.generation_guarantee = True
        self.datagen_config.generation_keep_failed = False
        self.datagen_config.generation_num_trials = 100
        self.datagen_config.generation_select_src_per_subtask = False
        self.datagen_config.generation_select_src_per_arm = False
        self.datagen_config.generation_transform_first_robot_pose = False
        self.datagen_config.generation_interpolate_from_last_target_pose = True
        self.datagen_config.seed = 1

        self.subtask_configs["right_arm"] = [
            _subtask("server", "grasped", "Right arm approaches and pinches the server handle",
                     first_offset=(0, 0), interpolation=30),
            _subtask("cup", "over_cup", "Lift the server and carry the spout over the cup",
                     noise=0.0009),
            _subtask("cup", "pour_done", "Tilt past the pour angle and back"),
            _subtask(None, None, "Set the server down, open and retreat", interpolation=10),
        ]
        self.subtask_configs["left_arm"] = [
            _subtask(None, None, "Left arm keeps its source motion (frozen in the recordings)",
                     first_offset=(0, 0)),
        ]
        self.task_constraint_configs = []
