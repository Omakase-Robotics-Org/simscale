"""YAM robot specification, articulation configuration, and runtime class.

Calibration and controller gains live in ``configs/robot/yam.yaml``. ``ROBOT``
exposes its shared defaults; task overrides produce a separate ``RobotSpec``.
``build_yam_articulation`` creates one arm configuration from that spec, including
its controller gains and gravity setting. The YAM arm and workstation USDs live
in this package's ``arm/`` and ``workstation/`` directories.
"""

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from simscale.objects.physics import existing_physics

from ..bimanual_robot import BimanualRobot
from ..spec import get_robot

# YAM USD directories.
_YAM_PKG_DIR = Path(__file__).resolve().parent
YAM_DIR = os.path.join(_YAM_PKG_DIR, "arm")                       # arm USD (yam.usd)
YAM_STATION_ONLY_DIR = os.path.join(_YAM_PKG_DIR, "workstation")  # workstation-only USD (table + walls)

# Shared YAM calibration. Task factories may build a spec with task overrides.
ROBOT = get_robot("yam")


def build_yam_articulation(spec, side: str | None = None) -> ArticulationCfg:
    """Build a single-arm YAM ``ArticulationCfg`` from a :class:`RobotSpec`.

    Controller gains and gravity settings come from ``spec``. Motor effort and
    velocity limits are fixed here; each joint retains its own gains.

    Args:
        spec (RobotSpec): The (possibly task-overridden) robot spec to build from.
        side (str | None): Apply left/right arm-specific gains; None uses shared gains.

    Returns:
        ArticulationCfg: A fresh single-arm config; callers ``.copy()`` per arm.
    """
    gains = spec.controller_gains(side)

    # Per-joint effort limits: DM4340 (j1-3) = 28 N·m, DM4310 (j4-6) = 10 N·m.
    EFFORT = {"joint1": 28.0, "joint2": 28.0, "joint3": 28.0,
              "joint4": 10.0, "joint5": 10.0, "joint6": 10.0}

    joint_gains = {name: gains[name] for name in EFFORT}
    for name in ("left_finger", "right_finger"):
        EFFORT[name] = 100.0
        joint_gains[name] = gains["yam_gripper"]

    # Batch the arm and finger drives in one actuator group per arm.
    actuators = {
        "yam_joints": ImplicitActuatorCfg(
            joint_names_expr=list(joint_gains),
            joint_effort_limit=EFFORT,
            joint_velocity_limit=100.0,
            actuator_velocity_limit=100.0,
            stiffness={name: gain["stiffness"] for name, gain in joint_gains.items()},
            damping={name: gain["damping"] for name, gain in joint_gains.items()},
        )
    }

    usd_path = Path(YAM_DIR, spec.gripper_usd_file)
    if usd_path.parent != Path(YAM_DIR) or not usd_path.is_file():
        raise FileNotFoundError(
            f"YAM gripper model {spec.gripper_model!r} has no robot asset: {usd_path}"
        )

    from .wrist_camera_appearance import spawn_yam_with_wrist_camera

    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            func=spawn_yam_with_wrist_camera,
            usd_path=str(usd_path),
            activate_contact_sensors=True,
            rigid_props=existing_physics(
                PhysxRigidBodyCfg(
                    disable_gravity=spec.disable_gravity,
                    max_depenetration_velocity=100.0,
                )
            ),
            articulation_props=existing_physics(
                PhysxArticulationCfg(
                    enabled_self_collisions=False,
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                )
            ),
        ),
        articulation_root_prim_path="/arm",
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                "joint1": 0.0,
                "joint2": 0.0,
                "joint3": 0.0,
                "joint4": 0.0,
                "joint5": 0.0,
                "joint6": 0.0,
                "left_finger": -0.0475,
                "right_finger": -0.0475,
            },
            pos=(0.0, 0.0, 0.0),
        ),
        actuators=actuators,
    )


class YamRobot(BimanualRobot):
    """The YAM bimanual robot: a :class:`BimanualRobot` bound to the YAM hardware spec.

    Defaults the spec to :obj:`ROBOT` (the robot's own defaults), so callers usually
    construct it with just the scene and grasp target. Pass ``spec`` to bind a task's
    overridden spec — e.g. so per-task grasp thresholds reach the runtime grasp model.
    """

    def __init__(self, scene, grasp_target: str = "obj_0", spec=None):
        """Create the YAM robot model bound to a scene.

        Args:
            scene (InteractiveScene): The live scene (holds the arms + contact sensors).
            grasp_target (str): Scene-object name the arms grasp by default (e.g. ``"obj_0"``).
            spec (RobotSpec | None): The robot spec to bind; ``None`` uses :obj:`ROBOT`.
        """
        super().__init__(scene, spec or ROBOT, grasp_target)
