"""FK through the SimScale D1 config path equals an independent FK of the URDF."""

import numpy as np
import pytest

POS_TOL = 1e-3
ROT_TOL = np.radians(0.5)


def _independent(yurdf, model, spec, arm_q: dict, link: str):
    cfg = {name: 0.0 for name in yurdf.actuated_joint_names}
    cfg.update(model.body_joint_positions())
    cfg.update(model.home_joint_positions())
    cfg.update(arm_q)
    yurdf.update_cfg(cfg)
    return yurdf.get_transform(link, "world")


def _errors(a, b):
    dp = np.linalg.norm(a[:3, 3] - b[:3, 3])
    R = a[:3, :3].T @ b[:3, :3]
    dr = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    return dp, dr


@pytest.mark.parametrize("arm", ["left_arm", "right_arm"])
def test_eef_pose_matches_independent_fk(spec, model, yurdf, arm):
    rng = np.random.default_rng(0)
    limits = model.joint_limits(arm)
    names = spec.arm_joint_names(arm)
    configs = [np.array([spec.raw["home"][n] for n in names]), np.zeros(7)]
    configs += [rng.uniform(limits[:, 0], limits[:, 1]) for _ in range(8)]
    worst = (0.0, 0.0)
    for q in configs:
        ours = model.eef_pose(arm, q)
        ref = _independent(yurdf, model, spec, dict(zip(names, q)), spec.eef_link(arm))
        dp, dr = _errors(ours, ref)
        worst = (max(worst[0], dp), max(worst[1], dr))
    print(f"{arm}: worst {worst[0] * 1e3:.2e} mm, {np.degrees(worst[1]):.2e} deg over {len(configs)} configs")
    assert worst[0] < POS_TOL and worst[1] < ROT_TOL


def test_jaw_pads_and_head_match_independent_fk(spec, model, yurdf):
    side_q = {"right_arm_joint2": 0.4, "right_arm_joint4": -1.2, "right_ee_jaw_r_joint": 0.03}
    for link in ("right_ee_jaw_r_pad", "right_ee_jaw_l_pad", "head_link",
                 "head_camera_color_optical_frame", "right_wrist_camera_color_optical_frame"):
        ours = model.link_pose(link, side_q)
        ref = _independent(yurdf, model, spec, side_q, link)
        dp, dr = _errors(ours, ref)
        assert dp < POS_TOL and dr < ROT_TOL, (link, dp, dr)


def test_pad_gap_is_linear_in_jaw(model):
    """The jaw slides on an inclined axis: the gap falls 100 mm over the 50.38 mm stroke."""
    for c in (0.0, 0.5, 0.87, 1.0):
        q = c * 0.0503791
        a = model.urdf.link_pose("right_ee_jaw_r_pad", {"right_ee_jaw_r_joint": q}, root="right_ee_base")
        b = model.urdf.link_pose("right_ee_jaw_l_pad", {"right_ee_jaw_r_joint": q}, root="right_ee_base")
        assert np.isclose(np.linalg.norm(a[:3, 3] - b[:3, 3]), 0.100 * (1 - c), atol=1e-6)
