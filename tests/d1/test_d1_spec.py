"""The SimScale D1 config names exactly the URDF's joints, links and limits."""

import json
import math
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from conftest import CAMERAS, URDF

ARMS = ("left_arm", "right_arm")


def _joints():
    root = ET.parse(URDF).getroot()
    out = {}
    for j in root.findall("joint"):
        lim = j.find("limit")
        mimic = j.find("mimic")
        out[j.get("name")] = {
            "type": j.get("type"),
            "limit": None if lim is None or j.get("type") not in ("revolute", "prismatic")
            else (float(lim.get("lower")), float(lim.get("upper"))),
            "mimic": None if mimic is None else (mimic.get("joint"), float(mimic.get("multiplier"))),
        }
    return out


def _links():
    return {link.get("name") for link in ET.parse(URDF).getroot().findall("link")}


def test_urdf_loads_with_independent_parser(yurdf):
    assert yurdf.base_link == "world"
    assert len(yurdf.actuated_joint_names) == 22


def test_arm_and_gripper_joints_exist(spec):
    joints = _joints()
    for arm in ARMS:
        names = spec.arm_joint_names(arm)
        assert len(names) == 7
        assert all(joints[n]["type"] == "revolute" for n in names)
        assert joints[spec.gripper_drive_joint(arm)]["type"] == "prismatic"
        assert joints[spec.gripper_drive_joint(arm)]["mimic"] is None
    assert spec.action_dim == 16


def test_joint_limits_match_urdf_exactly(spec):
    joints = _joints()
    limits = spec.raw["joint_limits"]
    checked = 0
    for key, (lo, hi) in limits.items():
        names = [key] if key in joints else [f"{side}_{key}" for side in ("left", "right")]
        for name in names:
            assert joints[name]["limit"] == (lo, hi), name
            checked += 1
    actuated = {n for n, j in joints.items() if j["limit"] is not None and j["mimic"] is None}
    covered = set()
    for key in limits:
        covered |= {key} if key in joints else {f"left_{key}", f"right_{key}"}
    assert actuated - {"base_x_joint", "base_y_joint"} == covered
    assert checked == 19   # lift, neck pan, neck tilt, 2 x 7 arm joints, 2 driven jaws


def test_body_pose_inside_limits(spec):
    joints = _joints()
    for name in ("lift_joint", "neck_pan_joint", "neck_tilt_joint"):
        lo, hi = joints[name]["limit"]
        assert lo <= spec.raw["body"][name] <= hi, name
    for name, value in spec.raw["home"].items():
        lo, hi = joints[name]["limit"]
        assert lo <= value <= hi, name


def test_second_jaw_is_coupled_in_the_asset(spec):
    """mirror_joints is empty because the URDF/USD couples the jaws (mimic -1)."""
    joints = _joints()
    assert spec.gripper_mirror_joints("right_arm") == []
    for side in ("left", "right"):
        assert joints[f"{side}_ee_jaw_l_joint"]["mimic"] == (f"{side}_ee_jaw_r_joint", -1.0)
        assert joints[f"{side}_ee_jaw_r_joint"]["limit"] == (0.0, spec.finger_closed(side))


def test_links_named_by_config_exist(spec):
    links = _links()
    for arm in ARMS:
        assert spec.eef_link(arm) in links
        assert spec.attach_link.format(side=spec.arm_side(arm)) in links
        for key in spec.fingers:
            assert spec.finger_link(key, arm) in links
    for name in spec.camera_names:
        parent = spec.camera_prim_path(name).split("/")[-2]
        assert parent in links, parent
    _, sensor_path = spec.contact_sensor_topology()["right_arm"][0]
    assert sensor_path.split("/")[-1] in links


def test_head_camera_matches_calibration_file(spec):
    head = json.loads(CAMERAS.read_text())["cameras"]["head"]
    assert np.allclose(spec.camera_position("top"), head["position_m"], atol=1e-6)
    x, y, z, w = spec.camera_quaternion_opengl("top")
    ros = Rotation.from_quat([x, y, z, w]) * Rotation.from_euler("x", 180, degrees=True)
    assert np.allclose(ros.as_matrix(), head["rotation_matrix"], atol=2e-6)
    k = spec.camera_intrinsics("top")
    assert (k["fx"], k["fy"], k["cx"], k["cy"]) == tuple(head["intrinsics"][n] for n in ("fx", "fy", "cx", "cy"))
    assert spec.camera_prim_path("top").split("/")[-2] == head["parent_link"]


def test_wrist_cameras_match_calibration_file(spec):
    cams = json.loads(CAMERAS.read_text())["cameras"]
    for name in ("left_wrist", "right_wrist"):
        k = spec.camera_intrinsics(name)
        assert (k["fx"], k["fy"], k["cx"], k["cy"]) == tuple(cams[name]["intrinsics"][n] for n in ("fx", "fy", "cx", "cy"))
        assert spec.camera_position(name) == tuple(cams[name]["position_m"])
        lens = spec.camera_distortion(name)
        assert lens["model"] == cams[name]["intrinsics"]["distortion_model"]
        assert lens["coefficients"] == cams[name]["intrinsics"]["distortion"]
        assert (cams[name]["intrinsics"]["width"], cams[name]["intrinsics"]["height"]) == spec.intrinsic_resolution
        x, y, z, w = spec.camera_quaternion_opengl(name)
        flip = Rotation.from_quat([x, y, z, w]) * Rotation.from_euler("x", 180, degrees=True)
        assert np.allclose(flip.as_matrix(), np.eye(3), atol=1e-9)


def test_finger_keypoints_lie_on_inner_pad_faces(spec, model):
    for key, jaw in (("lf", "l"), ("rf", "r")):
        pad = model.urdf.link_pose(f"right_ee_jaw_{jaw}_pad", {}, root=f"right_ee_jaw_{jaw}_link")[:3, 3]
        tip, b1, b2 = (np.asarray(p) for p in spec.fingers[key]["keypoints"])
        assert math.isclose(tip[0], pad[0], abs_tol=1e-9) and math.isclose(b1[0], pad[0], abs_tol=1e-9)
        assert tip[2] > pad[2] > b1[2]


def test_controller_gains_resolve_for_every_actuator_group(spec):
    gains = spec.controller_gains()
    assert set(gains) == {"arm", "gripper", "lift", "neck", "planar_base"}
    assert set(spec.raw["actuator_effort"]) <= set(gains)


def test_head_camera_near_plane_clears_the_head_shell(spec):
    assert spec.camera_clipping_range("top") == (0.05, 12.0)
    assert spec.camera_clipping_range("left_wrist") is None
