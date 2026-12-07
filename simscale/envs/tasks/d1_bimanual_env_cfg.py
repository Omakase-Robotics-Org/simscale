"""D1 task-environment configuration.

Reuses the shared action, observation, event and mode helpers of
:class:`YamBimanualEnvCfg`; ``make_task_env`` rebinds every arm term to the D1
whole-body articulation and its joints from ``configs/robot/d1.yaml``
(``configure_robot_bindings``).
"""
__all__ = ["D1BimanualEnvCfg"]


from dataclasses import MISSING

from isaaclab.utils import configclass

from simscale.envs.d1_bimanual_scene import D1BimanualSceneCfg

from .yam_bimanual_env_cfg import YamBimanualEnvCfg


@configclass
class D1BimanualEnvCfg(YamBimanualEnvCfg):
    """Configuration shared by D1 tabletop task environments."""

    scene: D1BimanualSceneCfg = MISSING

    def __post_init__(self) -> None:
        super().__post_init__()
        # Look at the table from behind and above the robot.
        self.sim.default_visualizer_cfg.eye = (-1.2, 0.0, 1.8)
        self.sim.default_visualizer_cfg.lookat = (0.6, 0.0, 0.8)


D1BimanualEnvCfg.ROBOT_NAME = "d1"
