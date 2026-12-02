"""Rigid USD objects for tabletop manipulation scenes."""

from isaaclab.assets import RigidObjectCfg
from isaaclab.sim import UsdFileCfg
from isaaclab.sim.schemas import MassCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from .physics import existing_physics


def rigid_task_object(
    name: str, *, mass: float, pos: tuple[float, float, float], rot: tuple[float, float, float, float]
) -> RigidObjectCfg:
    """Configure a gravity-driven object whose USD instance is selected by the task.

    Each call returns independent physics fragments. Supply the scene object name,
    mass in kilograms, environment-local position in meters, and an XYZW quaternion.
    """
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=UsdFileCfg(
            usd_path="",
            rigid_props=existing_physics(
                PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=100.0)
            ),
            mass_props=existing_physics(MassCfg(mass=mass)),
            articulation_props=existing_physics(
                PhysxArticulationCfg(
                    articulation_enabled=False,
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                )
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=rot),
    )
