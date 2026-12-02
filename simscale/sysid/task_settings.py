"""Resolve free-air arm fixtures from shared robot defaults or task settings."""

from copy import deepcopy
import importlib
import math

from simscale.configs import loader
from simscale.robot.spec import get_robot

TASKS = {
    "pot": ("PutPotOnCooktop-v0", "put_pot_on_cooktop", "PutPotOnCooktopManagerEnvCfg"),
    "mug": ("HangMugOnTree-v0", "hang_mug_on_tree", "HangMugOnTreeManagerEnvCfg"),
    "drawer": ("PutChargerInDrawer-v0", "put_charger_in_drawer", "PutChargerInDrawerManagerEnvCfg"),
}


def plain(value):
    """Convert simulator configuration values into JSON-compatible provenance."""
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if callable(value):
        return f"{value.__module__}.{value.__qualname__}"
    return str(value)


def resolve_robot_settings(side, device, physics_hz=None):
    """Build an isolated YAM arm using the shared robot and PhysX configuration.

    Args:
        side (str | None): Arm whose controller defaults to load, or shared gains.
        device (str): Physics device, such as ``cpu`` or ``cuda:0``.
        physics_hz (float | None): Integration rate; None uses the shared timestep.

    Returns:
        tuple: Simulation config, arm config, robot spec, and reproducibility metadata.
    """
    from isaaclab.sim import SimulationCfg
    from isaaclab_physx.physics import PhysxCfg
    from simscale.robot.yam import build_yam_articulation

    if side not in (None, "left", "right"):
        raise ValueError("Arm side must be 'left' or 'right'")
    resolved = loader.resolve()
    settings = resolved["sim"]
    physics_hz = 1 / settings["dt"] if physics_hz is None else physics_hz
    if not math.isfinite(physics_hz) or physics_hz <= 0:
        raise ValueError("--physics_hz must be positive and finite")
    spec = get_robot("yam", overrides={"physics": {"disable_gravity": True}})
    sim = SimulationCfg(
        dt=1 / physics_hz, device=device, use_newton_actuators=False,
        enable_scene_query_support=settings["enable_scene_query_support"],
        physics=PhysxCfg(**settings["physx"]),
    )
    sim.visualizers = {}
    arm = build_yam_articulation(spec, side=side)
    metadata = dict(
        task="yam", side=side, physics_hz=physics_hz,
        shared_sim_config=deepcopy(settings), robot_config=deepcopy(spec.raw),
        fixture_physics=plain(sim.physics.to_dict()), arm_config=plain(arm.to_dict()),
        fixture="Isolated YAM arm with gravity disabled; no task objects or contacts.",
    )
    return sim, arm, spec, metadata


def resolve_task_settings(task, side, device, mode="replay", config_overrides=None):
    """Preserve task gains, arm physics, and configured GPU solver iteration budget.

    Task objects and contacts are omitted. Gravity stays enabled in the scene;
    the resolved robot spec must disable gravity on the arm itself.
    """
    from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg
    from simscale.envs.tasks.yam_bimanual_env import _apply_resolved_config
    from simscale.objects.physics import iter_physics_fragments

    env_name, stem, class_name = TASKS[task]
    module = importlib.import_module(f"simscale.envs.tasks.{stem}_manager_cfg")
    cfg = getattr(module, class_name)()
    resolved = loader.resolve(env_name, mode, overrides=config_overrides)
    _apply_resolved_config(cfg, resolved)
    spec = get_robot("yam", overrides=resolved.get("robot"))
    if spec.gripper_model != "yam" or not spec.disable_gravity:
        raise ValueError("This fixture requires the linear YAM gripper and gravity-disabled arm")
    cfg._robot_spec = spec
    cfg.scene.build_from_spec(spec)
    cfg.sim.device = device
    hook = getattr(cfg, "configure_device_physics", None)
    if hook:
        hook()
    requests = []
    for name, asset in vars(cfg.scene).items():
        spawn = getattr(asset, "spawn", None)
        for slot, kind in (("rigid_props", PhysxRigidBodyCfg), ("articulation_props", PhysxArticulationCfg)):
            for fragment in iter_physics_fragments(getattr(spawn, slot, None), kind):
                requests.append(dict(actor=name, **{f"solver_{axis}_iteration_count":
                    getattr(fragment, f"solver_{axis}_iteration_count", None) for axis in ("position", "velocity")}))
    sim = deepcopy(cfg.sim)
    if str(device).startswith("cuda"):
        for axis in ("position", "velocity"):
            low, high = f"min_{axis}_iteration_count", f"max_{axis}_iteration_count"
            values = [row[f"solver_{axis}_iteration_count"] for row in requests
                      if row[f"solver_{axis}_iteration_count"] is not None]
            setattr(sim.physics, low, min(getattr(sim.physics, high), max([getattr(sim.physics, low), *values])))
    sim.visualizers = {}
    arm = deepcopy(getattr(cfg.scene, side + "_arm"))
    metadata = dict(task=task, side=side, mode=mode, resolved_config=resolved,
                    task_physics=plain(cfg.sim.physics.to_dict()), fixture_physics=plain(sim.physics.to_dict()),
                    arm_config=plain(arm.to_dict()), actor_iteration_requests=requests,
                    task_action_hz=1 / (cfg.sim.dt * cfg.decimation),
                    fixture="Isolated free-air arm. GPU budget includes configured scene actors; task contact behavior is not tested.")
    return sim, arm, spec, metadata
