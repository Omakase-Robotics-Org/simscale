"""Coffee-pour judge stages on synthetic trajectories."""

import math

import numpy as np
import pytest

from simscale.configs import get_task_config
from simscale.utils.coffee_pour_logic import CoffeePourJudge

DT = 1 / 30


def _quat_y(deg, yaw_deg=0.0):
    """Server tilted about its local y by ``deg`` (spout down), turned by ``yaw_deg``."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_euler("zy", [yaw_deg, deg], degrees=True).as_quat()


@pytest.fixture()
def judge_setup(landmarks):
    task = get_task_config("D1-CoffeePour-v0")
    return landmarks, task["kwargs"]["cups"]["kraft"], dict(task["success"])


def _run(judge_setup, *, lift=0.12, tilt=60.0, knock_cup=False, slip=False, pour=True, n=1):
    lm, cup, rules = judge_setup
    judge = CoffeePourJudge(n, lm, cup, rules, DT)
    table = 0.745
    cup_pos = np.array([0.55, 0.05, table + cup["height_m"] / 2])
    server0 = np.array([0.55, -0.15, table])
    grip = np.asarray(lm["grip_center_m"])
    spout = np.asarray(lm["spout_m"])
    from scipy.spatial.transform import Rotation

    def step(server_pos, q, pad_offset=0.0, gap=0.013, close=1.0, cup_q=(0, 0, 0, 1), cup_p=cup_pos):
        R = Rotation.from_quat(q).as_matrix()
        pad = server_pos + R @ grip + np.array([pad_offset, 0, 0])
        judge.sample(np.tile(np.r_[server_pos, q], (n, 1)), np.tile(np.r_[cup_p, cup_q], (n, 1)),
                     np.tile(pad, (n, 1)), np.full(n, gap), np.full((n, 2), 2.0), np.full(n, close))

    yaw = 90.0   # spout (+x local) toward +y, the cup side
    q0 = _quat_y(0.0, yaw)
    for _ in range(20):
        step(server0, q0, close=0.70, gap=0.03)
    for _ in range(20):
        step(server0, q0)
    for k in range(30):
        step(server0 + [0, 0, lift * (k + 1) / 30], q0)
    lifted = server0 + [0, 0, lift]
    # Put the lip over the cup at the pour tilt and hold for 2.7 s
    # (1.0 s to latch pour_over_cup, then 1.0 s accumulated into the cup).
    if not pour:
        return judge.stages()
    qp = _quat_y(tilt, yaw)
    Rp = Rotation.from_quat(qp).as_matrix()
    lip_target = cup_pos + [0, 0, cup["height_m"] / 2 + 0.03]
    pour_pos = lip_target - Rp @ spout
    for k in range(80):
        step(pour_pos, qp, pad_offset=0.03 if (slip and k > 5) else 0.0,
             cup_q=(_quat_y(30.0) if knock_cup and k > 10 else (0, 0, 0, 1)))
    for _ in range(10):
        step(lifted, q0)
    return judge.stages()


def test_full_pour_succeeds(judge_setup):
    s = _run(judge_setup)
    assert all(bool(s[k][0]) for k in ("grasp", "lift", "pour_over_cup", "into_cup", "cup_ok", "success"))


def test_no_lift_fails(judge_setup):
    s = _run(judge_setup, lift=0.0, pour=False)
    assert bool(s["grasp"][0]) and not bool(s["lift"][0]) and not bool(s["success"][0])


def test_shallow_tilt_does_not_pour_into_cup(judge_setup):
    s = _run(judge_setup, tilt=25.0)
    assert not bool(s["pour_over_cup"][0]) and not bool(s["success"][0])


def test_knocked_cup_fails(judge_setup):
    s = _run(judge_setup, knock_cup=True)
    assert not bool(s["cup_ok"][0]) and not bool(s["success"][0])


def test_slip_breaks_hold(judge_setup):
    s = _run(judge_setup, slip=True)
    assert bool(s["lift"][0]) and not bool(s["into_cup"][0])


def test_onset_from_landmarks(judge_setup):
    lm, cup, rules = judge_setup
    judge = CoffeePourJudge(2, lm, cup, rules, DT)
    assert math.isclose(judge.onset, lm["pour_onset_deg"])


def test_weld_counts_as_contact(judge_setup):
    """Pad forces drop to zero while welded: the hold still counts (served twin rule)."""
    lm, cup, rules = judge_setup
    judge = CoffeePourJudge(1, lm, cup, rules, DT)
    from scipy.spatial.transform import Rotation
    q = Rotation.from_euler("z", 90, degrees=True).as_quat()
    pos = np.array([0.55, -0.15, 0.745])
    pad = pos + Rotation.from_quat(q).as_matrix() @ np.asarray(lm["grip_center_m"])
    cup_pose = np.r_[0.55, 0.05, 0.791, 0, 0, 0, 1][None]
    for k in range(40):
        forces = np.full((1, 2), 2.0 if k < 20 else 0.0)
        judge.sample(np.r_[pos + [0, 0, 0.002 * max(0, k - 20)], q][None], cup_pose, pad[None] + [0, 0, 0.002 * max(0, k - 20)],
                     np.array([0.013]), forces, np.array([1.0]), welded=np.array([k >= 20]))
    s = judge.stages()
    assert bool(s["grasp"][0]) and bool(s["lift"][0])
