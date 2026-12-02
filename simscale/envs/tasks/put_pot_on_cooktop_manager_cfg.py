"""Configuration for PutPotOnCooktop task using ManagerBasedRLEnv."""

from isaaclab.utils import configclass

from simscale.envs.task_terms import (
    SparseSuccessRewardsCfg,
    TaskTerminationsCfg,
    below_table,
    object_pose_reset,
)
from simscale.envs.task_terms import check_task_success as check_task_success
from simscale.envs.yam_bimanual_scene import YamBimanualSceneCfg
from simscale.objects.rigid import rigid_task_object
from simscale.robot.yam import ROBOT

from .yam_bimanual_env_cfg import BaseEventsCfg, YamBimanualEnvCfg

TASK_NAME = "PutPotOnCooktop-v0"


@configclass
class PutPotOnCooktopSceneCfg(YamBimanualSceneCfg):
    """Bimanual workstation scene with two rigid objects for the put-on-top task."""

    # pot: object to be picked and placed on top of cooktop.
    pot = rigid_task_object(
        "pot", mass=1.3,
        pos=(ROBOT.table_position[0] + 0.06, ROBOT.table_position[1] + 0.15, ROBOT.table_position[2] + 1.0),
        rot=(0.0, 0.0, -0.7071067811865476, 0.7071067811865476),
    )

    # cooktop: base object that pot is placed on top of.
    cooktop = rigid_task_object(
        "cooktop", mass=5.0,
        pos=(ROBOT.table_position[0] + 0.055, ROBOT.table_position[1] - 0.3, ROBOT.table_position[2] + 1.0),
        rot=(0.0, 0.0, -0.7071067811865476, 0.7071067811865476),
    )


@configclass
class PutPotOnCooktopEventsCfg(BaseEventsCfg):
    """Startup and reset events for the PutPotOnCooktop task.

    The scene defines nominal object poses. Reset ranges come from
    ``objects.<name>.randomization`` in configs/tasks/put_pot_on_cooktop.yaml
    via ``pose_range_for``.

    Both grippers inherit the shared robot-level friction before, during, and after a
    pot grasp; this task has no task-specific friction event or grasp assist.
    """

    reset_pot_position = object_pose_reset(TASK_NAME, "pot")

    reset_cooktop_position = object_pose_reset(TASK_NAME, "cooktop")


PutPotOnCooktopRewardsCfg = SparseSuccessRewardsCfg


@configclass
class PutPotOnCooktopTerminationsCfg(TaskTerminationsCfg):
    """Termination conditions for the PutPotOnCooktop task."""

    # Terminate if either object falls off the table (1 cm margin).
    pot_below_table = below_table("pot", ROBOT.table_position[2])

    cooktop_below_table = below_table("cooktop", ROBOT.table_position[2])


@configclass
class PutPotOnCooktopManagerEnvCfg(YamBimanualEnvCfg):
    """Full configuration for the PutPotOnCooktop ManagerBasedRLEnv.

    num_envs defaults to 1 and can be overridden by passing ``num_envs`` to ``make_task_env``.
    """

    scene: PutPotOnCooktopSceneCfg = PutPotOnCooktopSceneCfg(num_envs=1, env_spacing=3.0)

    events: PutPotOnCooktopEventsCfg = PutPotOnCooktopEventsCfg()
    rewards: PutPotOnCooktopRewardsCfg = PutPotOnCooktopRewardsCfg()
    terminations: PutPotOnCooktopTerminationsCfg = PutPotOnCooktopTerminationsCfg()

    obj_name_to_event_name: dict[str, str] = {
        "pot": "reset_pot_position",
        "cooktop": "reset_cooktop_position"
    }


# Fallback grasp targets, used only if the task YAML has no grasp_detect block;
# normally the per-arm grasp_detect in configs/tasks/put_pot_on_cooktop.yaml drives this.
# Attached outside @configclass so it is not treated as a scene asset field.
PutPotOnCooktopManagerEnvCfg.CONTACT_OBJECT_NAMES = ["pot"]
