"""D1 articulation configuration and runtime robot.

Calibration, gains and the held body pose live in ``configs/robot/d1.yaml``.
``build_d1_articulation`` spawns the whole-body USD (base, lift, neck, both arms
and AG-100 hands) as one articulation; both runtime arms bind to it through the
spec's ``arms.<side>.articulation``.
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
from .model import D1Model

_D1_PKG_DIR = Path(__file__).resolve().parent
D1_USD_DIR = Path(os.environ.get("SIMSCALE_D1_USD_DIR", _D1_PKG_DIR / "usd"))

ROBOT = get_robot("d1")

_BASE_JOINTS = ("base_x_joint", "base_y_joint", "base_yaw_joint")


def _usd_path(spec) -> Path:
    return D1_USD_DIR / spec.gripper_usd_file


def require_d1_asset(usd_path) -> None:
    """Fail with setup instructions when the D1 USD has not been imported.

    Checked when an environment is built rather than when its configuration is
    imported, so registering D1 tasks needs no assets.
    """
    if not Path(usd_path).is_file():
        raise FileNotFoundError(
            f"D1 asset {usd_path} is missing; run scripts/d1/import_d1_assets.py "
            "--d1-isaaclab <checkout with LFS objects> or set SIMSCALE_D1_USD_DIR"
        )


def build_d1_articulation(spec) -> ArticulationCfg:
    """Whole-body D1 ``ArticulationCfg`` from a :class:`RobotSpec`.

    The planar base joints are held stiff (fixed base); lift and neck are driven to
    ``body``; arms start at ``home``; jaws start open. The second jaw and the linkage
    bars are PhysX mimic joints in the asset and get zero-gain drives so the
    importer's default drives do not fight the constraint.
    """
    gains = spec.controller_gains()
    effort = spec.raw.get("actuator_effort", {})
    articulation = spec.raw.get("articulation", {})
    arm_joints = [j for arm in spec.arm_names for j in spec.arm_joint_names(arm)]
    drive_joints = [spec.gripper_drive_joint(arm) for arm in spec.arm_names]

    def group(names, key, **extra):
        return ImplicitActuatorCfg(
            joint_names_expr=list(names),
            stiffness=gains[key]["stiffness"],
            damping=gains[key]["damping"],
            **({"joint_effort_limit": float(effort[key])} if key in effort else {}),
            **extra,
        )

    actuators = {
        "arms": group(arm_joints, "arm"),
        "jaws": group(drive_joints, "gripper"),
        "jaw_mimic": ImplicitActuatorCfg(
            joint_names_expr=[r"(left|right)_ee_(jaw_l|inner_bar_[lr]|outer_bar_[lr])_joint"],
            stiffness=0.0, damping=0.0),
        "lift": group(["lift_joint"], "lift"),
        "neck": group(["neck_pan_joint", "neck_tilt_joint"], "neck"),
        "base": group(_BASE_JOINTS, "planar_base"),
    }

    model = D1Model(spec)
    joint_pos = model.body_joint_positions()
    joint_pos.update(model.home_joint_positions())
    for arm in spec.arm_names:
        joint_pos[spec.gripper_drive_joint(arm)] = spec.finger_open(spec.arm_side(arm))

    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(_usd_path(spec)),
            activate_contact_sensors=True,
            rigid_props=existing_physics(
                PhysxRigidBodyCfg(
                    disable_gravity=spec.disable_gravity,
                    max_depenetration_velocity=5.0,
                )
            ),
            articulation_props=existing_physics(
                PhysxArticulationCfg(
                    enabled_self_collisions=bool(articulation.get("enabled_self_collisions", False)),
                    solver_position_iteration_count=int(articulation.get("solver_position_iteration_count", 64)),
                    solver_velocity_iteration_count=int(articulation.get("solver_velocity_iteration_count", 4)),
                )
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), joint_pos=joint_pos),
        actuators=actuators,
    )


class D1Robot(BimanualRobot):
    """The D1 bound to a scene: both arms resolve to the whole-body articulation."""

    def __init__(self, scene, grasp_target: str = "obj_0", spec=None):
        super().__init__(scene, spec or ROBOT, grasp_target)
