"""Configuration for the D1 coffee-pour task (``D1-CoffeePour-v0``)."""
__all__ = ["D1CoffeePourManagerEnvCfg", "D1CoffeePourSceneCfg"]


import json
import math
import os

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.utils import configclass

from simscale.configs import get_task_config
from simscale.envs.d1_bimanual_scene import D1BimanualSceneCfg
from simscale.envs.task_terms import (
    SparseSuccessRewardsCfg,
    TaskTerminationsCfg,
    below_table,
    object_pose_reset,
)
from simscale.objects.rigid import rigid_task_object

from .d1_bimanual_env_cfg import D1BimanualEnvCfg
from .yam_bimanual_env_cfg import BaseEventsCfg

TASK_NAME = "D1-CoffeePour-v0"

_TASK = get_task_config(TASK_NAME)
_KW = _TASK["kwargs"]
_TABLE_Z = float(_TASK["robot"]["table"]["position"][2])


def _yaw_quat_xyzw(yaw_deg: float) -> tuple:
    half = math.radians(yaw_deg) / 2.0
    return (0.0, 0.0, math.sin(half), math.cos(half))


def cup_geometry(kind: str) -> dict:
    """Rim/base diameter and height of a cup kind from the task kwargs."""
    return dict(_KW["cups"][kind])


def _cup_cfg() -> RigidObjectCfg:
    """The cup as a cylinder of the frustum's mean diameter (no liquid; judged by its rim)."""
    cup = cup_geometry(_KW["cup_kind"])
    radius = (cup["rim_d_m"] + cup["base_d_m"]) / 4.0
    x, y, yaw = _KW["cup_pose"]
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/cup",
        spawn=sim_utils.CylinderCfg(
            radius=radius,
            height=cup["height_m"],
            axis="Z",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=float(_TASK["objects"]["cup"]["mass"])),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.62, 0.47, 0.32)),
            semantic_tags=[("class", "cup")],
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(x, y, _TABLE_Z + cup["height_m"] / 2.0 + 0.001), rot=_yaw_quat_xyzw(yaw)),
    )


@configclass
class D1CoffeePourSceneCfg(D1BimanualSceneCfg):
    """D1 at the coffee table with the HARIO server and a cup."""

    server = rigid_task_object(
        "server", mass=float(_TASK["objects"]["server"]["mass"]),
        pos=(_KW["server_pose"][0], _KW["server_pose"][1], _TABLE_Z + 0.1),
        rot=_yaw_quat_xyzw(_KW["server_pose"][2]),
    )

    cup = _cup_cfg()


@configclass
class D1CoffeePourEventsCfg(BaseEventsCfg):
    """Reset events: shared robot terms plus server and cup placement from the task YAML."""

    reset_server_position = object_pose_reset(TASK_NAME, "server")

    reset_cup_position = object_pose_reset(TASK_NAME, "cup")


@configclass
class D1CoffeePourTerminationsCfg(TaskTerminationsCfg):
    """Time limit, success, or the server or cup off the table."""

    server_below_table = below_table("server", _TABLE_Z)

    cup_below_table = below_table("cup", _TABLE_Z)


@configclass
class D1CoffeePourManagerEnvCfg(D1BimanualEnvCfg):
    """Full configuration for the D1 coffee-pour ManagerBasedRLEnv."""

    scene: D1CoffeePourSceneCfg = D1CoffeePourSceneCfg(num_envs=1, env_spacing=3.0)

    events: D1CoffeePourEventsCfg = D1CoffeePourEventsCfg()
    rewards: SparseSuccessRewardsCfg = SparseSuccessRewardsCfg()
    terminations: D1CoffeePourTerminationsCfg = D1CoffeePourTerminationsCfg()

    obj_name_to_event_name: dict[str, str] = {
        "server": "reset_server_position",
        "cup": "reset_cup_position",
    }

    def configure_assets_instance_paths(self, assets_instance_paths: dict[str, str]):
        """Bind the server USD, place its base on the table and load its landmarks.

        The server USD's origin is its base (not its bounding-box centre), so the
        spawn height is the table plus a clearance instead of half the asset height.
        """
        super().configure_assets_instance_paths(assets_instance_paths)
        if "server" in assets_instance_paths:
            folder = assets_instance_paths["server"]
            x, y, _ = self.scene.server.init_state.pos
            clearance = float(_KW.get("server_spawn_clearance_m", 0.002))
            self.scene.server.init_state.pos = (x, y, self.resolved_robot_spec().table_position[2] + clearance)
            landmarks = os.path.join(folder, "landmarks.json")
            with open(landmarks) as f:
                self._server_landmarks = json.load(f)


D1CoffeePourManagerEnvCfg.CONTACT_OBJECT_NAMES = ["server"]
