"""Configuration for PutChargerInDrawer task.

Two-object scene:
  charger - rigid whiteboard charger from a procedural asset factory.
  cabinet - articulated cabinet with one or more moving drawers.

Three-stage bimanual flow:
  1. Left arm picks up the charger and lifts it >= 5 cm.
  2. At least one drawer prismatic joint opens past the resolved
     ``success.drawer_open_threshold_m``.
  3. Charger stably resting in a drawer cavity (height-based; see ``_charger_placed_in_drawer``)
     AND left arm has released the charger. Latches independently of drawer state.

Task success: all three stages latched AND every drawer joint within
the resolved ``success.drawer_closed_threshold_m`` of zero. The successful
episode earns one unit of reward. The stage weights contribute to q_score.

The scene defines the default poses and yaw for the charger and cabinet.
The task YAML defines the XY spawn regions and angular ranges around those
poses. The placement sampler keeps each object's footprint inside its region.
"""

import math

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_physx.sim.schemas import (
    PhysxArticulationCfg,
    PhysxCollisionCfg,
    PhysxRigidBodyCfg,
)

from simscale.envs.task_terms import (
    SparseSuccessRewardsCfg,
    TaskTerminationsCfg,
    below_table,
    object_pose_reset,
)
from simscale.envs.task_terms import check_task_success as check_task_success

# Object randomization + task physics are read from configs/tasks/put_charger_in_drawer.yaml.
from simscale.envs.yam_bimanual_scene import YamBimanualSceneCfg
from simscale.objects.physics import existing_physics, iter_physics_fragments
from simscale.objects.rigid import rigid_task_object
from simscale.robot.yam import ROBOT
from simscale.utils.assets import (
    discover_cabinet_usd,
    exact_name_regex,
)
from simscale.utils.grasp import resolve_articulated_handle_assist
from simscale.utils.physics_events import (
    set_articulation_body_mass,
    set_articulation_body_total_mass,
    set_rigid_body_friction,
    set_rigid_body_friction_by_prim_substring,
)

from .yam_bimanual_env_cfg import BaseEventsCfg, YamBimanualEnvCfg

TASK_NAME = "PutChargerInDrawer-v0"


_UNCONFIGURED_ASSET_SELECTOR = r"(?!)"
_UNCONFIGURED_HANDLE_PATH = "/__no_detected_cabinet_handle__/"

# Stage-3 placement-detection constants.
# Uses charger world-Z trajectory instead of cabinet AABB membership:
#   (1) charger_z > charger_init_z + the resolved placement margin: clears the table state.
#       The bottom-drawer floor sits ~12 mm above charger_init_z; the configured 5 mm margin
#       splits the ±5 mm noise band evenly while staying below the 12 mm drawer-floor delta.
#   (2) charger_z < cabinet_top_z: excludes the on-top-of-cabinet state.
#   (3) max(z) - min(z) over PLACEMENT_STABILITY_WINDOW_S <= PLACEMENT_STABILITY_TOL_M:
#       excludes active falling/bouncing; a settled charger is sub-mm stable.

# Drawer-face friction zeroed at reset so fingers can plunge deep behind small handles without
# sticking to the drawer front face. The YAML object_physics block is authoritative; this is
# only the configclass construction default and is overwritten by configure_resolved_task_config.
DRAWER_FACE_FRICTION_ZERO = 0.0
CABINET_HOUSING_FRICTION = 1.0

# Drawer link mass is overridden at reset to a small value so the right gripper can
# accelerate the drawer against the slider damping without slipping on the handle.
# The non-moving cabinet structure is normalized separately.
DRAWER_LINK_MASS_KG = 0.1
CABINET_NON_MOVING_TOTAL_MASS_KG = 10.0

# Task-local contact tuning for the interacting right arm and cabinet. Isaac Lab applies file
# collision overrides recursively, so the task's right-arm and cabinet colliders share the
# contact-offset setting; the left arm, charger, workstation, global defaults, and other tasks do not.
HANDLE_CONTACT_OFFSET_M = 0.0005  # 0.5 mm
HANDLE_SOLVER_POSITION_ITERATIONS = 32
HANDLE_SOLVER_VELOCITY_ITERATIONS = 4


# ---------------------------------------------------------------------------
# Default placements
# ---------------------------------------------------------------------------

# Cabinet body-fit box: X [0.6525, 1.0025] m, Y [-0.335, 0.265] m.
_CABINET_BODY_BOX_X = 0.35
_CABINET_BODY_BOX_X_RIGHT = (
    1.0025  # far edge
)
_CABINET_BODY_BOX_X_LEFT = _CABINET_BODY_BOX_X_RIGHT - _CABINET_BODY_BOX_X  # 0.6525
_CABINET_BODY_BOX_Y_LEFT_ARM = 0.265  # +Y anchor, expanded 4 cm
_CABINET_BODY_BOX_Y_RIGHT_ARM = (
    -0.335
)  # -Y anchor, expanded 4 cm
DEFAULT_CABINET_POS_X = (_CABINET_BODY_BOX_X_LEFT + _CABINET_BODY_BOX_X_RIGHT) / 2.0  # 0.8275
DEFAULT_CABINET_POS_Y = (
    _CABINET_BODY_BOX_Y_LEFT_ARM + _CABINET_BODY_BOX_Y_RIGHT_ARM
) / 2.0  # -0.035
_CABINET_POS_BOX_X_HALF = 0.045  # fallback origin-offset half (mirrors smallest-cabinet eff_x)
_CABINET_POS_BOX_Y_HALF = 0.300  # fallback origin-offset half (60 cm / 2)

# Cabinet default yaw 195 deg = center of the [180 deg, 210 deg] range.
# Keep the minimum at 180 deg (drawer faces the arms) and put the full 30 deg sweep
# on the positive-yaw side, toward the right arm.
_DEFAULT_CABINET_YAW_RAD = math.pi + math.radians(15.0)
DEFAULT_CABINET_ROT = (
    0.0,
    0.0,
    math.sin(_DEFAULT_CABINET_YAW_RAD / 2.0),  # z ~ 0.99144
    math.cos(_DEFAULT_CABINET_YAW_RAD / 2.0),  # w ~ -0.13053
)

# Charger spawn region in the workstation XY plane (meters).
# X spans [0.4015, 0.5215]. Y spans [-0.225, 0.175] relative to the table center.
_CHARGER_POS_BOX_X_NEAR_ARMS = 0.4015  # Minimum world X.
_CHARGER_POS_BOX_X_HALF = 0.060  # = 0.12 / 2
_CHARGER_POS_BOX_Y_HALF = 0.20  # = 0.40 / 2
_CHARGER_BOX_Y_SHIFT = -0.025  # center of [-0.225, +0.175]
DEFAULT_CHARGER_POS_X = _CHARGER_POS_BOX_X_NEAR_ARMS + _CHARGER_POS_BOX_X_HALF  # 0.4615
DEFAULT_CHARGER_POS_Y = ROBOT.table_position[1] + _CHARGER_BOX_Y_SHIFT  # ~ -0.025

# Local +X points toward the cap. The default yaw centers the [-180°, -90°]
# interval. Isaac Lab takes the scene rotation in XYZW order.
_DEFAULT_CHARGER_YAW_RAD = math.radians(-135.0)
DEFAULT_CHARGER_ROT = (
    0.0,
    0.0,
    math.sin(_DEFAULT_CHARGER_YAW_RAD / 2.0),  # z ~ -0.92388
    math.cos(_DEFAULT_CHARGER_YAW_RAD / 2.0),  # w ~ 0.38268
)


@configclass
class PutChargerInDrawerSceneCfg(YamBimanualSceneCfg):
    """Bimanual workstation + charger (RigidObject) + 2-drawer cabinet (Articulation)."""

    charger = rigid_task_object(
        "charger", mass=0.02,
        pos=(DEFAULT_CHARGER_POS_X, DEFAULT_CHARGER_POS_Y, ROBOT.table_position[2] + 0.5),
        rot=DEFAULT_CHARGER_ROT,
    )

    cabinet = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/cabinet",
        spawn=sim_utils.UsdFileCfg(
            usd_path="",  # set by configure_assets_instance_paths
            rigid_props=existing_physics(
                PhysxRigidBodyCfg(
                    disable_gravity=False,
                    max_depenetration_velocity=5.0,
                )
            ),
            collision_props=existing_physics(PhysxCollisionCfg(contact_offset=HANDLE_CONTACT_OFFSET_M)),
            articulation_props=existing_physics(
                PhysxArticulationCfg(
                    enabled_self_collisions=False,
                    solver_position_iteration_count=HANDLE_SOLVER_POSITION_ITERATIONS,
                    solver_velocity_iteration_count=HANDLE_SOLVER_VELOCITY_ITERATIONS,
                )
            ),
            fix_root_link=True,  # The cabinet is secured to the workstation. Its drawers slide freely.
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            # Z is updated by configure_assets_instance_paths from asset_size.json.
            pos=(DEFAULT_CABINET_POS_X, DEFAULT_CABINET_POS_Y, ROBOT.table_position[2] + 0.5),
            rot=DEFAULT_CABINET_ROT,
            joint_pos={_UNCONFIGURED_ASSET_SELECTOR: 0.0},
            joint_vel={".*": 0.0},
        ),
        actuators={
            "drawers": ImplicitActuatorCfg(
                joint_names_expr=[_UNCONFIGURED_ASSET_SELECTOR],
                stiffness=0.0,  # no spring back - robot drives the joint
                damping=50.0,  # light damping for small teleoperation drawers
                actuator_effort_limit=200.0,
                joint_effort_limit=200.0,
                actuator_velocity_limit=1.0,
            ),
        },
    )

    def build_from_spec(self, spec, *, renderer_cfg=None) -> None:
        """Build the robot, then apply task-local right-arm contact tuning."""
        super().build_from_spec(spec, renderer_cfg=renderer_cfg)
        spawn = self.right_arm.spawn
        for articulation in iter_physics_fragments(spawn.articulation_props, PhysxArticulationCfg):
            articulation.solver_position_iteration_count = HANDLE_SOLVER_POSITION_ITERATIONS
            articulation.solver_velocity_iteration_count = HANDLE_SOLVER_VELOCITY_ITERATIONS
        spawn.collision_props = existing_physics(PhysxCollisionCfg(contact_offset=HANDLE_CONTACT_OFFSET_M))


@configclass
class PutChargerInDrawerEventsCfg(BaseEventsCfg):
    """Reset events for PutChargerInDrawer's persistent cabinet physics.

    Default ``pose_range`` values are overwritten at runtime by
    ``YamBimanualEnvCfg.configure_single_object_randomization`` when an
    ``objects_randomization`` dict is supplied via ``create_task_environment``.
    Pose ranges come from configs/tasks/put_charger_in_drawer.yaml via ``pose_range_for``.
    """

    reset_charger_position = object_pose_reset(TASK_NAME, "charger")

    reset_cabinet_position = object_pose_reset(TASK_NAME, "cabinet")

    # Ensure drawers are fully closed at episode start.
    reset_cabinet_drawer_joints = EventTermCfg(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("cabinet", joint_names=_UNCONFIGURED_ASSET_SELECTOR),
        },
    )

    # Zero friction only on moving-drawer, non-handle collision prims so fingers
    # can plunge behind small handles without making the stationary housing/base
    # slippery. The moving-body paths and handle exclusions are filled from USD
    # articulation/geometry discovery before the event manager is constructed.
    reset_drawer_face_friction = EventTermCfg(
        func=set_rigid_body_friction_by_prim_substring,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("cabinet"),
            "prim_substring": _UNCONFIGURED_ASSET_SELECTOR,
            "exclude_substring": _UNCONFIGURED_HANDLE_PATH,
            "static_friction": DRAWER_FACE_FRICTION_ZERO,
            "verbose": False,
        },
    )

    # Give every dynamically discovered stationary housing/body collider normal
    # table-contact friction. This is deliberately body-scoped and cannot affect
    # drawer faces or handle collision shapes.
    reset_cabinet_housing_friction = EventTermCfg(
        func=set_rigid_body_friction,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("cabinet"),
            "body_names": [_UNCONFIGURED_ASSET_SELECTOR],
            "static_friction": CABINET_HOUSING_FRICTION,
            "verbose": False,
        },
    )

    # Override drawer link masses to DRAWER_LINK_MASS_KG so the right gripper can
    # accelerate the drawer without slipping on the small handle. The fixed cabinet body is unchanged.
    reset_drawer_link_mass = EventTermCfg(
        func=set_articulation_body_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("cabinet", body_names=_UNCONFIGURED_ASSET_SELECTOR),
            "mass": DRAWER_LINK_MASS_KG,
            "recompute_inertia": True,
            "verbose": False,
        },
    )

    # Give the stationary cabinet structure a consistent combined mass while keeping
    # each moving drawer independently controlled by reset_drawer_link_mass.
    reset_cabinet_non_moving_mass = EventTermCfg(
        func=set_articulation_body_total_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("cabinet", body_names=_UNCONFIGURED_ASSET_SELECTOR),
            "total_mass": CABINET_NON_MOVING_TOTAL_MASS_KG,
            "recompute_inertia": True,
            "verbose": False,
        },
    )

PutChargerInDrawerRewardsCfg = SparseSuccessRewardsCfg


@configclass
class PutChargerInDrawerTerminationsCfg(TaskTerminationsCfg):
    """Termination conditions for PutChargerInDrawer."""

    # Charger can fall off the table; cabinet is fixed-base and stays put.
    charger_below_table = below_table("charger", ROBOT.table_position[2])


@configclass
class PutChargerInDrawerManagerEnvCfg(YamBimanualEnvCfg):
    """Full configuration for the PutChargerInDrawer ManagerBasedRLEnv."""

    # Spawn charger and cabinet 1 mm above the table before physics settles them.
    object_spawn_z_offset_m: float = 0.001

    scene: PutChargerInDrawerSceneCfg = PutChargerInDrawerSceneCfg(num_envs=1, env_spacing=3.0)
    events: PutChargerInDrawerEventsCfg = PutChargerInDrawerEventsCfg()
    rewards: PutChargerInDrawerRewardsCfg = PutChargerInDrawerRewardsCfg()
    terminations: PutChargerInDrawerTerminationsCfg = PutChargerInDrawerTerminationsCfg()

    obj_name_to_event_name: dict[str, str] = {
        "charger": "reset_charger_position",
        "cabinet": "reset_cabinet_position",
    }

    def configure_assets_instance_paths(self, assets_instance_paths: dict[str, str]):
        """Configure paths, then discover cabinet controls and handles from the USD."""
        super().configure_assets_instance_paths(assets_instance_paths)
        cabinet_instance = assets_instance_paths.get("cabinet")
        if cabinet_instance is None:
            raise ValueError("PutChargerInDrawer requires a cabinet asset")

        descriptor = discover_cabinet_usd(self.scene.cabinet.spawn.usd_path)
        joint_names = list(descriptor.joint_names)
        drawer_body_names = list(descriptor.drawer_body_names)
        non_moving_body_names = list(descriptor.non_moving_body_names)
        joint_selector = exact_name_regex(joint_names, label="cabinet prismatic joints")
        drawer_body_selector = exact_name_regex(drawer_body_names, label="moving drawer bodies")
        non_moving_body_selector = exact_name_regex(
            non_moving_body_names, label="non-moving cabinet bodies"
        )

        self.scene.cabinet.init_state.joint_pos = {joint_selector: 0.0}
        self.scene.cabinet.actuators["drawers"].joint_names_expr = [joint_selector]
        self.events.reset_cabinet_drawer_joints.params["asset_cfg"].joint_names = joint_selector
        self.events.reset_drawer_link_mass.params["asset_cfg"].body_names = drawer_body_selector
        self.events.reset_cabinet_non_moving_mass.params["asset_cfg"].body_names = (
            non_moving_body_selector
        )
        self.events.reset_cabinet_housing_friction.params["body_names"] = (
            non_moving_body_names
        )
        self.cabinet_descriptor = descriptor

        # Grasp detection resolves contacts at rigid-body granularity. Keep all moving drawer
        # bodies in joint-discovery order: that same order is used by dynamic fixed-joint assist,
        # including when a handle is fused into its drawer rather than authored as its own Gprim.
        self._contact_body_links["cabinet"] = list(descriptor.drawer_body_paths)

        if descriptor.handle_visual_paths:
            # Exact relative Gprim paths are still matched against each composed env path,
            # so no assumption is made about the source default-prim or runtime root name.
            self.material_prim_groups = {
                "cabinet": {"handle": list(descriptor.handle_visual_paths)}
            }
        else:
            # No separate handle (including fused handle+drawer meshes): one coherent material.
            self.material_prim_groups = {}

        if descriptor.handle_collision_paths:
            handle_paths = list(descriptor.handle_collision_paths)
            self.events.reset_drawer_face_friction.params["prim_substring"] = list(
                descriptor.drawer_body_paths
            )
            self.events.reset_drawer_face_friction.params["exclude_substring"] = handle_paths
            self.collision_prim_groups = {"cabinet": {"handle": handle_paths}}
        else:
            # Excluding an empty/no-match handle set would zero friction on the whole cabinet.
            self.events.reset_drawer_face_friction = None
            self.collision_prim_groups = {}

        print(
            "[INFO] Cabinet USD discovery: "
            f"joints={joint_names}, drawer_bodies={drawer_body_names}, "
            f"non_moving_bodies={non_moving_body_names}, "
            f"handle_bodies={list(descriptor.handle_body_names)}, "
            f"handle_visuals={len(descriptor.handle_visual_paths)}, "
            f"handle_colliders={len(descriptor.handle_collision_paths)}"
        )
        for diagnostic in descriptor.diagnostics:
            print(f"[INFO] Cabinet USD discovery: {diagnostic}")

    def configure_resolved_task_config(self, cfg_yaml: dict) -> None:
        """Apply mode/variant-resolved cabinet physics and assist configuration."""
        from copy import deepcopy

        physics = ((cfg_yaml.get("object_physics") or {}).get("cabinet") or {})
        self.events.reset_drawer_link_mass.params["mass"] = float(
            physics.get("moving_body_mass_kg", DRAWER_LINK_MASS_KG)
        )
        self.events.reset_cabinet_non_moving_mass.params["total_mass"] = float(
            physics.get(
                "non_moving_body_total_mass_kg", CABINET_NON_MOVING_TOTAL_MASS_KG
            )
        )
        if self.events.reset_drawer_face_friction is not None:
            self.events.reset_drawer_face_friction.params["static_friction"] = float(
                physics.get(
                    "moving_body_non_handle_friction",
                    physics.get("non_handle_friction", DRAWER_FACE_FRICTION_ZERO),
                )
            )
        self.events.reset_cabinet_housing_friction.params["static_friction"] = float(
            physics.get("non_moving_body_friction", CABINET_HOUSING_FRICTION)
        )

        self.grasp_assist = deepcopy(cfg_yaml.get("grasp_assist") or {})
        right_handle_assist = self.grasp_assist.get("right_handle")
        if right_handle_assist is None:
            return

        has_handle_collision_group = bool(
            getattr(self, "collision_prim_groups", {})
            .get("cabinet", {})
            .get("handle")
        )
        right_handle_assist = resolve_articulated_handle_assist(
            right_handle_assist,
            moving_body_names=self.cabinet_descriptor.drawer_body_names,
            has_target_collision_group=has_handle_collision_group,
        )
        if right_handle_assist is None:
            # A target-friction assist without separately selectable handle colliders would
            # modify the whole drawer. Preserve authored friction and disable only that assist.
            self.grasp_assist.pop("right_handle", None)
            return
        self.grasp_assist["right_handle"] = right_handle_assist


# Fallback grasp targets, used only if the task YAML has no grasp_detect block.
# Normally the per-arm grasp_detect in configs/tasks/put_charger_in_drawer.yaml drives
# this: the left arm grasps the charger, and the right arm grasps the drawer handle.
# The manager queries the robot for the charger and cabinet targets separately.
PutChargerInDrawerManagerEnvCfg.CONTACT_OBJECT_NAMES = ["charger", "cabinet"]
