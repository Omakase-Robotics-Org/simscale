"""Reachability of the coffee-pour layouts by the D1 right arm at the configured lift.

Targets use the TCP (``right_ee_tcp``, within 1 mm of the pad midpoint at the
grip closedness) as the hand point:

* grasp: the handle bar centre (server pose + landmarks ``grip_center_m``), with the
  squeeze axis along the handle's radial direction and the approach axis horizontal
  or tilted down (6-D, any of 12 approach directions);
* lift: the grasp point raised 0.10 m (position);
* pour: the hand point while the spout lip is 0.02 m above the cup rim and the
  server tilts 60 deg toward the cup (position).

Checked on every accepted fitted layout and on uniform samples of the task's
randomization ranges.
"""

import math

import numpy as np
import pytest

from simscale.configs import get_task_config, pose_range_for
from simscale.robot.d1 import wrist

TASK = "D1-CoffeePour-v0"
ARM = "right_arm"
TCP = "right_ee_tcp"
POS_TOL = 0.01
ROT_TOL = math.radians(5.0)
MIN_FRACTION = 0.95


def _rz(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def grasp_point(server_xy_yaw, table_z, lm):
    x, y, yaw = server_xy_yaw
    return np.array([x, y, table_z]) + _rz(math.radians(yaw)) @ np.asarray(lm["grip_center_m"])


def pour_point(server_yaw_deg, cup_xy, table_z, cup_h, lm, tilt_deg=60.0):
    """Hand point when the server, turned toward the cup, pours at ``tilt_deg``."""
    spout = np.asarray(lm["spout_m"])
    grip = np.asarray(lm["grip_center_m"])
    lip_world = np.array([cup_xy[0], cup_xy[1], table_z + cup_h + 0.02])
    R = _rz(math.radians(server_yaw_deg)) @ _ry(math.radians(tilt_deg))
    return lip_world + R @ (grip - spout)


def grasp_orientations(server_yaw_deg):
    """TCP frames: x = squeeze along the handle radial, z = approach, 12 approach directions."""
    radial = _rz(math.radians(server_yaw_deg)) @ np.array([-1.0, 0.0, 0.0])
    out = []
    for k in range(12):
        a = 2 * math.pi * k / 12
        perp1 = np.cross([0, 0, 1.0], radial)
        perp1 /= np.linalg.norm(perp1)
        z = math.cos(a) * perp1 + math.sin(a) * np.array([0, 0, -1.0])
        if z[2] > 0.2:
            continue
        x = radial
        y = np.cross(z, x)
        out.append(np.column_stack([x, y, z]))
    return out


def reach_position(model, p, seed=None):
    T = np.eye(4)
    T[:3, 3] = p
    q, dp, _, ok = model.reach(ARM, TCP, T, seed=seed, position_only=True, iters=200)
    return ok and dp < POS_TOL, q


def reach_grasp(model, p, yaw, seed=None):
    """6-D grasp IK from the given seed, then from three fixed random seeds."""
    limits = model.joint_limits(ARM)
    seeds = [seed] + [np.random.default_rng(i).uniform(limits[:, 0], limits[:, 1]) for i in range(3)]
    for start in seeds:
        for R in grasp_orientations(yaw):
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, p
            q, dp, dr, _ = model.reach(ARM, TCP, T, seed=start, position_only=False, iters=300)
            if dp < POS_TOL and dr < ROT_TOL:
                return True, q
    return False, None


def _check(model, cases, table_z, lm, cup_h):
    hits = {"grasp_6d": 0, "lift": 0, "pour": 0, "all": 0, "grasp_wrist_coupling_ok": 0}
    for server, cup in cases:
        g = grasp_point(server, table_z, lm)
        ok_g, q = reach_grasp(model, g, server[2])
        ok_l, _ = reach_position(model, g + [0, 0, 0.10], seed=q)
        pour_yaw = math.degrees(math.atan2(cup[1] - server[1], cup[0] - server[0]))
        ok_p, _ = reach_position(model, pour_point(pour_yaw, cup, table_z, cup_h, lm), seed=q)
        hits["grasp_6d"] += ok_g
        hits["grasp_wrist_coupling_ok"] += bool(ok_g and not wrist.violations(model.spec, q[5], q[6]))
        hits["lift"] += ok_l
        hits["pour"] += ok_p
        hits["all"] += ok_g and ok_l and ok_p
    return {k: v / len(cases) for k, v in hits.items()}


@pytest.fixture(scope="module")
def setting(coffee_spec, landmarks):
    task = get_task_config(TASK)
    assert math.isclose(coffee_spec.raw["body"]["lift_joint"], 0.115)
    return task, coffee_spec.table_position[2], task["kwargs"]["cups"]["kraft"]["height_m"]


def test_grasp_point_model_matches_fitted_pads(layouts, landmarks, setting):
    """The landmarks grip centre lands near the recorded pad midpoint at the hold."""
    _, table_z, _ = setting
    errs = [np.linalg.norm(grasp_point(e["server"], table_z, landmarks) - np.asarray(e["pad_at_hold_m"]))
            for e in layouts["episodes"].values() if e["ok"]]
    print(f"grip-centre vs recorded pad: median {np.median(errs) * 1e3:.1f} mm, max {np.max(errs) * 1e3:.1f} mm")
    assert np.median(errs) < 0.03


def test_fitted_layouts_reachable(coffee_model, layouts, landmarks, setting):
    _, table_z, cup_h = setting
    cases = [(e["server"], e["cup"]) for e in layouts["episodes"].values() if e["ok"]]
    frac = _check(coffee_model, cases, table_z, landmarks, cup_h)
    print(f"fitted layouts ({len(cases)}): {frac}")
    assert frac["all"] >= MIN_FRACTION


def test_randomized_layouts_reachable(coffee_model, landmarks, setting):
    task, table_z, cup_h = setting
    rng = np.random.default_rng(1)
    sx, sy, syaw = task["kwargs"]["server_pose"]
    cx, cy, _ = task["kwargs"]["cup_pose"]
    rs, rc = pose_range_for(TASK, "server"), pose_range_for(TASK, "cup")
    cases = []
    for _ in range(300):
        server = (sx + rng.uniform(*rs["x"]), sy + rng.uniform(*rs["y"]),
                  syaw + math.degrees(rng.uniform(*rs["yaw"])))
        cup = (cx + rng.uniform(*rc["x"]), cy + rng.uniform(*rc["y"]))
        cases.append((server, cup))
    frac = _check(coffee_model, cases, table_z, landmarks, cup_h)
    print(f"randomized layouts ({len(cases)}): {frac}")
    assert frac["all"] >= MIN_FRACTION


def test_negative_control_far_server_is_unreachable(coffee_model, landmarks, setting):
    """The check rejects a server beyond the arm's reach (1.3 m ahead)."""
    _, table_z, cup_h = setting
    frac = _check(coffee_model, [((1.3, -0.15, 92.0), (1.3, 0.05))], table_z, landmarks, cup_h)
    assert frac["all"] == 0.0
