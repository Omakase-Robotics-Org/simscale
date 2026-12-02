"""Absolute joint-position targets for the two YAM arms."""


class YamActionLayout:
    """Column indices for a batch of YAM actions with shape ``(num_envs, 14)``.

    Each side has six target joint angles in radians and one finger target in
    meters. The left arm occupies the first seven columns.
    """

    DIM = 14
    ARM_DOF = 6

    LEFT_ARM = slice(0, 6)
    LEFT_GRIPPER = 6
    RIGHT_ARM = slice(7, 13)
    RIGHT_GRIPPER = 13

    # Within a single arm's joint vector ``[joint1..6, finger]``, the gripper joint index.
    ARM_GRIPPER_JOINT_INDEX = 6
    # The gripper command drives this finger joint; the opposing finger mirrors it.
    GRIPPER_DRIVE_JOINT = "left_finger"
    MIRROR_JOINT = "right_finger"

    _PER_ARM = {
        "left_arm": (LEFT_ARM, LEFT_GRIPPER),
        "right_arm": (RIGHT_ARM, RIGHT_GRIPPER),
    }

    @classmethod
    def arm_slice(cls, arm_name: str) -> slice:
        """Slice of an arm's six joint targets in the action vector.

        Args:
            arm_name (str): ``"left_arm"`` or ``"right_arm"``.

        Returns:
            slice: The arm's joint-target columns.
        """
        return cls._PER_ARM[arm_name][0]

    @classmethod
    def gripper_index(cls, arm_name: str) -> int:
        """Column index of an arm's gripper command in the action vector.

        Args:
            arm_name (str): ``"left_arm"`` or ``"right_arm"``.

        Returns:
            int: The gripper command column.
        """
        return cls._PER_ARM[arm_name][1]

    @classmethod
    def hold_position(cls, env):
        """Build absolute joint targets that hold each YAM arm and gripper at its measured position."""
        import torch

        action = torch.empty((env.num_envs, cls.DIM), device=env.device)
        for name, (joints, gripper) in cls._PER_ARM.items():
            arm = env.scene[name]
            arm_ids = [arm.joint_names.index(f"joint{i}") for i in range(1, cls.ARM_DOF + 1)]
            positions = arm.data.joint_pos.torch
            action[:, joints] = positions[:, arm_ids]
            action[:, gripper] = positions[:, arm.joint_names.index(cls.GRIPPER_DRIVE_JOINT)]
        return action
