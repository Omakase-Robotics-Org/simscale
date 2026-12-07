"""The arm bindings reproduce the YAM layout the framework hard-coded before.

Runs without Isaac Sim: only the robot specification and the action layout module
are imported.
"""

import importlib.util
from pathlib import Path

from simscale.robot.binding import action_columns
from simscale.robot.spec import get_robot

ROOT = Path(__file__).resolve().parents[1]


def _yam_action_layout():
    path = ROOT / "simscale" / "robot" / "yam" / "action.py"
    module_spec = importlib.util.spec_from_file_location("yam_action", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module.YamActionLayout


def test_yam_action_columns_match_layout():
    layout = _yam_action_layout()
    spec = get_robot("yam")
    columns = action_columns(spec)
    assert spec.action_dim == layout.DIM
    assert columns["left_arm"] == (layout.LEFT_ARM, layout.LEFT_GRIPPER)
    assert columns["right_arm"] == (layout.RIGHT_ARM, layout.RIGHT_GRIPPER)


def test_yam_joint_bindings():
    layout = _yam_action_layout()
    spec = get_robot("yam")
    for arm in ("left_arm", "right_arm"):
        assert spec.arm_articulation(arm) == arm
        assert spec.arm_joint_names(arm) == [f"joint{i}" for i in range(1, 7)]
        assert spec.gripper_drive_joint(arm) == layout.GRIPPER_DRIVE_JOINT
        assert spec.gripper_mirror_joints(arm) == [layout.MIRROR_JOINT]
        assert spec.eef_link(arm) == "link_6"
        assert [spec.finger_link(k, arm) for k in spec.fingers] == ["left_finger", "right_finger"]
    assert spec.articulation_names == ["left_arm", "right_arm"]
    assert spec.attach_link_name.format(side="left") == "link_6"


def test_yam_lerobot_names_unchanged():
    spec = get_robot("yam")
    expected = [
        "left_joint1.pos", "left_joint2.pos", "left_joint3.pos",
        "left_joint4.pos", "left_joint5.pos", "left_joint6.pos",
        "left_finger.pos",
        "right_joint1.pos", "right_joint2.pos", "right_joint3.pos",
        "right_joint4.pos", "right_joint5.pos", "right_joint6.pos",
        "right_finger.pos",
    ]
    names = [n for arm in spec.arm_names for n in spec.lerobot_joint_names(arm)]
    assert names == expected


def test_yam_contact_topology_unchanged():
    topology = get_robot("yam").contact_sensor_topology()
    assert topology == {
        "left_arm": [("left_arm_lf_contact", "LeftArm/arm/left_finger"),
                     ("left_arm_rf_contact", "LeftArm/arm/right_finger")],
        "right_arm": [("right_arm_lf_contact", "RightArm/arm/left_finger"),
                      ("right_arm_rf_contact", "RightArm/arm/right_finger")],
    }
