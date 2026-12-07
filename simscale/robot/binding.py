"""Resolve a runtime arm name to its articulation, joints and action columns.

A robot either spawns one articulation per arm (YAM) or one whole-body articulation
that carries both arms (D1). Code outside the robot package addresses an arm by its
runtime name (``"left_arm"``) and goes through these helpers, which read the bindings
from the environment's :class:`~simscale.robot.spec.RobotSpec`.
"""

from simscale.robot.spec import RobotSpec, get_robot


def env_robot_spec(env) -> RobotSpec:
    """The robot specification an environment was built with (YAM when unset)."""
    robot = getattr(env, "robot", None)
    spec = getattr(robot, "spec", None)
    if spec is None:
        spec = getattr(getattr(env, "cfg", None), "_robot_spec", None)
    return spec if spec is not None else get_robot("yam")


def arm_asset(env, arm_name: str):
    """The scene articulation that carries ``arm_name``."""
    return env.scene[env_robot_spec(env).arm_articulation(arm_name)]


def arm_joint_ids(env, arm_name: str) -> list[int]:
    """Articulation joint indices of the arm joints, in action order."""
    cache = env.__dict__.setdefault("_arm_joint_id_cache", {})
    if arm_name not in cache:
        asset = arm_asset(env, arm_name)
        names = env_robot_spec(env).arm_joint_names(arm_name)
        cache[arm_name] = [asset.joint_names.index(n) for n in names]
    return cache[arm_name]


def gripper_joint_id(env, arm_name: str) -> int:
    """Articulation joint index of the joint the gripper action column drives."""
    asset = arm_asset(env, arm_name)
    return asset.joint_names.index(env_robot_spec(env).gripper_drive_joint(arm_name))


def arm_joint_pos(env, arm_name: str):
    """Arm joint positions, shape ``(num_envs, dof)``."""
    return arm_asset(env, arm_name).data.joint_pos.torch[:, arm_joint_ids(env, arm_name)]


def arm_joint_limits(env, arm_name: str):
    """Arm joint position limits, shape ``(num_envs, dof, 2)``."""
    return arm_asset(env, arm_name).data.joint_pos_limits.torch[:, arm_joint_ids(env, arm_name), :]


def action_columns(spec: RobotSpec) -> dict:
    """Action column layout: ``{arm_name: (arm slice, gripper index)}``.

    Arms are laid out in ``spec.arm_names`` order, each as its joints followed by one
    gripper column. For YAM this is ``left [0:6], 6, right [7:13], 13``.
    """
    columns, offset = {}, 0
    for arm_name in spec.arm_names:
        dof = spec.arm_dof(arm_name)
        columns[arm_name] = (slice(offset, offset + dof), offset + dof)
        offset += dof + 1
    return columns
