"""Configuration for HangMugOnTree task using ManagerBasedRLEnv."""

from isaaclab.utils import configclass

# Per-task config (object randomization + grasp assist) is read from
# configs/tasks/hang_mug_on_tree.yaml via the layered loader. ``pose_range_for``
# yields the canonical XY/yaw ranges (overwritten at runtime with the effective
# values by configure_objects_randomization).
from simscale.configs import get_task_config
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

TASK_NAME = "HangMugOnTree-v0"
_CFG = get_task_config(TASK_NAME)

# Grasp-assist config: a NAMED MAP {name: assist_block}, one entry per assisted arm.
# Built at runtime by HangMugOnTreeManager via build_grasp_assists(); see
# configs/tasks/hang_mug_on_tree.yaml `grasp_assist:` for the schema and how to switch
# mechanism. This task assists only the picking left arm.
GRASP_ASSIST_CONFIG = _CFG.get("grasp_assist") or {
    "left": {
        "mechanism": "friction",
        "arm": "left_arm",
        "target": {"object": "mug"},
        "friction": {"high": 100.0},
    }
}


@configclass
class HangMugOnTreeSceneCfg(YamBimanualSceneCfg):
    """Bimanual workstation scene with a mug (mug) and mug tree (mug_tree).

    The shared environment supersedes the stock USD coefficient with the robot-level
    baseline on both arms (combine=average). The marginal thin-handle grasp is made
    reliable at runtime by the grasp-assist
    mechanism (see the ``grasp_assist:`` config), engaged when the left arm grasps the
    mug and released at handover. Outside that assist window, both grippers use the shared
    robot-level baseline friction from ``configs/robot/yam.yaml``.
    """

    # Arms + cameras are built by the shared YamBimanualSceneCfg.__post_init__ (and
    # rebuilt per-task from the resolved robot spec in make_task_env), so no override here.

    # Mug to be hung on the tree; USD path set by configure_assets_usd_paths at runtime.
    mug = rigid_task_object(
        "mug", mass=0.2,
        pos=(ROBOT.table_position[0] + 0.075, ROBOT.table_position[1] + 0.15, ROBOT.table_position[2] + 1.0),
        rot=(0.0, 0.0, 0.9238795325112867, 0.3826834323650898),
    )

    # Mug tree target; heavy (5 kg) so it stays stable when the mug is hung.
    mug_tree = rigid_task_object(
        "mug_tree", mass=5.0,
        pos=(ROBOT.table_position[0] + 0.105, ROBOT.table_position[1] - 0.3, ROBOT.table_position[2] + 1.0),
        rot=(0.0, 0.0, 0.1521233861899167, 0.9883615104677607),
    )


@configclass
class HangMugOnTreeEventsCfg(BaseEventsCfg):
    """Event terms for HangMugOnTree object resets.

    The runtime manager updates grasp assistance from the task's
    ``grasp_assist`` settings in :meth:`HangMugOnTreeManager.update_stage_success`.
    """

    reset_mug_position = object_pose_reset(TASK_NAME, "mug")

    reset_mug_tree_position = object_pose_reset(TASK_NAME, "mug_tree")


HangMugOnTreeRewardsCfg = SparseSuccessRewardsCfg


@configclass
class HangMugOnTreeTerminationsCfg(TaskTerminationsCfg):
    """Termination terms for HangMugOnTree task."""

    mug_below_table = below_table("mug", ROBOT.table_position[2])

    mug_tree_below_table = below_table("mug_tree", ROBOT.table_position[2])


@configclass
class HangMugOnTreeManagerEnvCfg(YamBimanualEnvCfg):
    """Full environment configuration for the HangMugOnTree task."""

    scene: HangMugOnTreeSceneCfg = HangMugOnTreeSceneCfg(num_envs=1, env_spacing=3.0)

    events: HangMugOnTreeEventsCfg = HangMugOnTreeEventsCfg()
    rewards: HangMugOnTreeRewardsCfg = HangMugOnTreeRewardsCfg()
    terminations: HangMugOnTreeTerminationsCfg = HangMugOnTreeTerminationsCfg()

    obj_name_to_event_name: dict[str, str] = {
        "mug": "reset_mug_position",
        "mug_tree": "reset_mug_tree_position"
    }

    # Grasp-assist config for this task. The base YamBimanualEnvCfg reads this and applies any
    # scene-level requirements (e.g. replicate_physics=False for joint-based mechanisms).
    grasp_assist: dict = GRASP_ASSIST_CONFIG


# Fallback grasp targets, used only if the task YAML has no grasp_detect block;
# normally the per-arm grasp_detect in configs/tasks/hang_mug_on_tree.yaml drives this.
# Attached outside @configclass so it is not treated as a scene asset field.
HangMugOnTreeManagerEnvCfg.CONTACT_OBJECT_NAMES = ["mug"]
