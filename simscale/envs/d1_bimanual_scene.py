"""Scene configuration for the D1 at a table (ground, light, table, robot, three cameras)."""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from simscale.envs.yam_bimanual_scene import build_cameras
from simscale.robot.d1.d1 import ROBOT, build_d1_articulation


def table_cfg(spec) -> AssetBaseCfg:
    """Kinematic box table whose top surface is ``spec.table.position``."""
    size = spec.table.get("size", [0.6, 1.2, spec.table_position[2]])
    x, y, top = spec.table_position
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Workstation",
        spawn=sim_utils.CuboidCfg(
            size=tuple(size),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.93, 0.93, 0.92)),
            semantic_tags=[("class", "table")],
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(x, y, top - size[2] / 2.0)),
    )


@configclass
class D1BimanualSceneCfg(InteractiveSceneCfg):
    """The D1 standing at a table with its base, lift and neck held.

    ``robot`` is the whole-body articulation; both runtime arms bind to it. The
    table is the ``workstation`` entry so the shared config code finds it.
    """

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(semantic_tags=[("class", "ground")]))

    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=800.0, color=(0.75, 0.75, 0.75))
    )

    def __post_init__(self):
        """Build robot, table and cameras from the D1 defaults; the factory rebuilds them per task."""
        self.build_from_spec(ROBOT)

    def build_from_spec(self, spec, *, renderer_cfg=None):
        """(Re)build the robot, table and cameras from a :class:`RobotSpec`."""
        prim_root = spec.raw["asset"]["prim_root"]
        entity = spec.raw["asset"]["scene_entity"]
        setattr(self, entity, build_d1_articulation(spec).replace(
            prim_path=f"{{ENV_REGEX_NS}}/{prim_root}"))
        self.workstation = table_cfg(spec)
        build_cameras(self, spec, renderer_cfg=renderer_cfg)
