"""Dataset jaw closedness <-> jaw joint, and the coupled wrist limit."""

import math

import numpy as np

from simscale.robot.d1 import gripper, wrist


def test_closedness_map_endpoints(spec):
    assert gripper.closedness_to_joint(spec, "right", 0.0) == 0.0
    assert math.isclose(gripper.closedness_to_joint(spec, "right", 1.0), 0.0503791)
    assert math.isclose(gripper.closedness_to_joint(spec, "right", 0.70), 0.70 * 0.0503791)
    c = np.linspace(0, 1, 11)
    assert np.allclose(gripper.joint_to_closedness(spec, "left", gripper.closedness_to_joint(spec, "left", c)), c)


def test_closedness_matches_pad_gap_scale(spec, model):
    """Dataset closedness is 1 - gap / 100 mm (the AG hand's own stroke)."""
    for c in (0.70, 0.856, 0.877, 1.0):
        q = gripper.closedness_to_joint(spec, "right", c)
        gap = model.urdf.link_pose("right_ee_jaw_r_pad", {"right_ee_jaw_r_joint": q}, root="right_ee_base")[:3, 3] \
            - model.urdf.link_pose("right_ee_jaw_l_pad", {"right_ee_jaw_r_joint": q}, root="right_ee_base")[:3, 3]
        assert math.isclose(np.linalg.norm(gap), 0.100 * (1 - c), abs_tol=1e-6)


def test_hardware_convention_is_inverted():
    assert gripper.closedness_to_hardware(1.0) == 0.0
    assert gripper.hardware_to_closedness(0.0) == 1.0


def test_wrist_limit_measured_points(spec):
    assert math.isclose(math.degrees(wrist.joint7_limit(spec, math.radians(30.0))), 65.0, abs_tol=1e-9)
    assert math.isclose(math.degrees(wrist.joint7_limit(spec, math.radians(-55.0))), 39.0, abs_tol=1e-9)
    assert math.isclose(math.degrees(wrist.joint7_limit(spec, 0.0)), 90.0, abs_tol=1e-9)


def test_wrist_clamp(spec):
    q6 = np.radians([0.0, 30.0, 30.0, 55.0])
    q7 = np.radians([80.0, 70.0, -70.0, 20.0])
    out = np.degrees(wrist.clamp_joint7(spec, q6, q7))
    assert np.allclose(out, [80.0, 65.0, -65.0, 20.0])
    assert wrist.enforced(spec)


def test_wrist_coupling_is_per_gripper_model(spec):
    from simscale.robot.spec import get_robot
    assert wrist.coupling_config(spec) == spec.gripper_model_config["wrist_coupling"]
    off = get_robot("d1", overrides={"gripper": {"models": {"ag100": {"wrist_coupling": {"enforce": False}}}}})
    assert not wrist.enforced(off)
