"""Coffee-pour success judge, batched over environments, in numpy.

Port of d1-isaaclab ``scenes/coffee_pour.py`` ``CoffeePourJudge`` (0da1da42).
Ordered stages from ground-truth poses, sampled every control step:

* grasp: both pads press the server above ``grasp_force_n`` with the jaw commanded
  closed, the pad gap inside ``[grasp_gap_min_m, grasp_gap_max_m]`` and the pad
  midpoint inside the handle bar's section, for ``grasp_hold_s`` without a break.
  The pad midpoint in the server frame at that instant is the grasp reference.
* held: grasp contact and the pad midpoint within ``max_slip_m`` of the reference.
* lift: held and the server base above ``lift_m`` over its start height.
* pour_over_cup: after lift, held, tilt > ``pour_tilt_deg`` with the spout leading,
  lip above the rim and inside the rim radius, for ``pour_hold_s`` without a break.
* into_cup: after pour_over_cup, held, tilt >= the fill's pour-onset tilt, lip inside
  the rim radius minus ``into_margin_m`` and 0..``into_max_height_m`` above the rim,
  ``into_s`` accumulated.
* cup_ok: the cup never tilts past ``cup_max_tilt_deg`` nor moves ``cup_max_move_m``.

success = grasp, lift, pour_over_cup and into_cup in that order, and cup_ok.
Poses are ``[x, y, z, qx, qy, qz, qw]`` (Isaac Lab 3 order) in one common frame.
Differences from the source: the "jaw stalled" test is replaced by the jaw command
being above ``closure_threshold``, and the pad-face straddle metrics of the weld are
not ported (the bar-section test is).
"""

from __future__ import annotations

import numpy as np

STAGES = ("grasp", "lift", "pour_over_cup", "into_cup")


def quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    """``(..., 4)`` xyzw quaternions -> ``(..., 3, 3)`` rotation matrices."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def tilt_deg(R: np.ndarray) -> np.ndarray:
    """Angle between the body z axis and world up, degrees."""
    return np.degrees(np.arccos(np.clip(R[..., 2, 2], -1.0, 1.0)))


def pad_on_bar(server_pose, pad_mid, landmarks: dict, margins) -> np.ndarray:
    """Pad midpoint inside the handle bar's section (``pinch_on_bar`` geometry)."""
    R = quat_xyzw_to_matrix(server_pose[..., 3:7])
    local = np.einsum("...ji,...j->...i", R, pad_mid - server_pose[..., :3])
    b, t = (np.asarray(v, float) for v in landmarks["handle_endpoints_m"])
    d = t - b
    u = ((local - b) @ d) / (d @ d)
    axis = d / np.linalg.norm(d)
    off = local - (b + u[..., None] * d)
    radial = np.abs(off @ np.array([axis[2], 0.0, -axis[0]]))
    tangential = np.abs(off[..., 1])
    margin_t, margin_w = margins
    thickness, width = landmarks["grip_size_m"][0], landmarks["grip_size_m"][1]
    return (u >= -0.05) & (u <= 1.05) & (radial <= thickness / 2 + margin_t) & (tangential <= width / 2 + margin_w)


class CoffeePourJudge:
    """Per-environment stage tracker. ``num_envs`` rows; ``reset(rows)`` clears them."""

    def __init__(self, num_envs: int, landmarks: dict, cup: dict, rules: dict, control_dt: float):
        self.n = int(num_envs)
        self.lm = landmarks
        self.rules = dict(rules)
        self.dt = float(control_dt)
        self.spout = np.asarray(landmarks["spout_m"], float)
        self.onset = float(rules.get("pour_onset_deg", landmarks["pour_onset_deg"]))
        self.rim_r = float(cup["rim_d_m"]) / 2.0
        self.rim_dz = float(cup["height_m"]) / 2.0
        self.reset(np.arange(self.n))

    def reset(self, rows) -> None:
        rows = np.asarray(rows, dtype=int)
        if not hasattr(self, "first"):
            self.first = {k: np.full(self.n, -1, dtype=np.int64) for k in STAGES}
            self.grasp_run = np.zeros(self.n, dtype=np.int64)
            self.over_run = np.zeros(self.n, dtype=np.int64)
            self.into_ticks = np.zeros(self.n, dtype=np.int64)
            self.ref = np.full((self.n, 3), np.nan)
            self.z0 = np.full(self.n, np.nan)
            self.cup0 = np.full((self.n, 2), np.nan)
            self.cup_max_tilt = np.zeros(self.n)
            self.cup_max_move = np.zeros(self.n)
            self.tick = np.zeros(self.n, dtype=np.int64)
            self.last_tilt = np.zeros(self.n)
            self.last_rise = np.zeros(self.n)
        for v in self.first.values():
            v[rows] = -1
        for arr in (self.grasp_run, self.over_run, self.into_ticks, self.tick):
            arr[rows] = 0
        self.ref[rows] = np.nan
        self.z0[rows] = np.nan
        self.cup0[rows] = np.nan
        self.cup_max_tilt[rows] = 0.0
        self.cup_max_move[rows] = 0.0

    def sample(self, server_pose, cup_pose, pad_mid, pad_gap, pad_forces, jaw_closedness,
               welded=None) -> dict:
        """Advance one control step for every environment.

        Args:
            server_pose, cup_pose: ``(n, 7)`` poses.
            pad_mid: ``(n, 3)`` pad midpoint of the pouring hand.
            pad_gap: ``(n,)`` pad-to-pad distance (m).
            pad_forces: ``(n, 2)`` per-pad normal force on the server (N).
            jaw_closedness: ``(n,)`` commanded closedness of the pouring jaw (1.0 = closed).
            welded: ``(n,)`` the server is held by the weld assist; counts as grasp contact.
        """
        r = self.rules
        server_pose = np.asarray(server_pose, float)
        cup_pose = np.asarray(cup_pose, float)
        pad_mid = np.asarray(pad_mid, float)
        first_tick = np.isnan(self.z0)
        self.z0[first_tick] = server_pose[first_tick, 2]
        self.cup0[first_tick] = cup_pose[first_tick, :2]

        R = quat_xyzw_to_matrix(server_pose[:, 3:7])
        pos = server_pose[:, :3]
        tilt = tilt_deg(R)
        rise = pos[:, 2] - self.z0
        local = np.einsum("nji,nj->ni", R, pad_mid - pos)

        pinch = ((np.min(pad_forces, axis=1) > r["grasp_force_n"])
                 & (np.asarray(jaw_closedness) >= r["closure_threshold"])
                 & (pad_gap >= r["grasp_gap_min_m"]) & (pad_gap <= r["grasp_gap_max_m"])
                 & pad_on_bar(server_pose, pad_mid, self.lm,
                              (r["bar_margin_thickness_m"], r["bar_margin_width_m"])))

        contact = pinch if welded is None else (pinch | np.asarray(welded, dtype=bool))
        no_grasp = self.first["grasp"] < 0
        self.grasp_run = np.where(no_grasp & contact, self.grasp_run + 1, np.where(no_grasp, 0, self.grasp_run))
        latch = no_grasp & (self.grasp_run * self.dt >= r["grasp_hold_s"] - 1e-9)
        self.first["grasp"][latch] = self.tick[latch]
        self.ref[latch] = local[latch]

        slip = np.linalg.norm(local - self.ref, axis=1)
        held = (self.first["grasp"] >= 0) & contact & (np.nan_to_num(slip, nan=np.inf) <= r["max_slip_m"])

        lift = held & (self.first["lift"] < 0) & (rise > r["lift_m"])
        self.first["lift"][lift] = self.tick[lift]

        lip = pos + np.einsum("nij,j->ni", R, self.spout)
        Rc = quat_xyzw_to_matrix(cup_pose[:, 3:7])
        rim = cup_pose[:, :3] + Rc[:, :, 2] * self.rim_dz
        xy = np.linalg.norm(lip[:, :2] - rim[:, :2], axis=1)
        above = lip[:, 2] - rim[:, 2]
        leading = R[:, 2, 0] < 0

        over = ((self.first["lift"] >= 0) & held & (tilt > r["pour_tilt_deg"]) & leading
                & (above >= 0) & (xy <= self.rim_r))
        self.over_run = np.where(over, self.over_run + 1, 0)
        latch = (self.first["pour_over_cup"] < 0) & over & (self.over_run * self.dt >= r["pour_hold_s"] - 1e-9)
        self.first["pour_over_cup"][latch] = self.tick[latch]

        into = ((self.first["pour_over_cup"] >= 0) & held & leading & (tilt >= self.onset)
                & (xy <= self.rim_r - r["into_margin_m"]) & (above >= 0) & (above <= r["into_max_height_m"]))
        self.into_ticks += into.astype(np.int64)
        latch = (self.first["into_cup"] < 0) & (self.into_ticks * self.dt >= r["into_s"] - 1e-9)
        self.first["into_cup"][latch] = self.tick[latch]

        self.cup_max_tilt = np.maximum(self.cup_max_tilt, tilt_deg(Rc))
        self.cup_max_move = np.maximum(self.cup_max_move, np.linalg.norm(cup_pose[:, :2] - self.cup0, axis=1))
        self.last_tilt, self.last_rise = tilt, rise
        self.tick += 1
        return {"tilt_deg": tilt, "rise_m": rise, "lip_xy_m": xy, "lip_above_rim_m": above,
                "pinch": pinch, "held": held, "over": over, "into": into}

    def stages(self) -> dict:
        """Boolean ``(n,)`` per stage, ``cup_ok`` and ``success``."""
        r = self.rules
        reached = {k: v >= 0 for k, v in self.first.items()}
        ordered = (reached["grasp"] & reached["lift"] & reached["pour_over_cup"] & reached["into_cup"]
                   & (self.first["grasp"] <= self.first["lift"])
                   & (self.first["lift"] <= self.first["pour_over_cup"])
                   & (self.first["pour_over_cup"] <= self.first["into_cup"]))
        cup_ok = (self.cup_max_tilt <= r["cup_max_tilt_deg"]) & (self.cup_max_move <= r["cup_max_move_m"])
        returned = (self.last_tilt < 15.0) & (np.abs(self.last_rise) < 0.01)
        return {**reached, "cup_ok": cup_ok, "returned": returned, "success": ordered & cup_ok}
