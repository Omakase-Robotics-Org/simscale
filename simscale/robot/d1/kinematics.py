"""Forward kinematics of the D1 URDF in numpy, without a simulator.

The D1 embodiment holds the base, torso lift and neck at the pose given in
``configs/robot/d1.yaml`` (``body``). This module turns that pose and arm joint values
into world-frame link poses: it places the head camera, provides the offline FK and
Jacobian used by the verification tests, and checks reachability of task layouts.
URDF mimic joints follow their leader.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw rotation, ``Rz(yaw) Ry(pitch) Rx(roll)``."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation about a unit ``axis`` by ``angle`` (Rodrigues)."""
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


def transform(R: np.ndarray, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


@dataclass(frozen=True)
class Joint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float | None
    upper: float | None
    mimic: tuple[str, float, float] | None


@dataclass
class UrdfModel:
    """Kinematic tree of a URDF file."""

    path: Path
    joints: dict[str, Joint] = field(default_factory=dict)
    by_child: dict[str, Joint] = field(default_factory=dict)

    @classmethod
    def load(cls, path) -> "UrdfModel":
        root = ET.parse(path).getroot()
        model = cls(Path(path))
        for el in root.findall("joint"):
            origin = el.find("origin")
            xyz = [float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
            rpy = [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
            axis_el = el.find("axis")
            axis = np.array([float(v) for v in (axis_el.get("xyz") if axis_el is not None else "1 0 0").split()])
            if np.linalg.norm(axis) > 0:
                axis = axis / np.linalg.norm(axis)
            limit = el.find("limit")
            lower = upper = None
            if limit is not None and el.get("type") in ("revolute", "prismatic"):
                lower, upper = float(limit.get("lower")), float(limit.get("upper"))
            mimic_el = el.find("mimic")
            mimic = None
            if mimic_el is not None:
                mimic = (mimic_el.get("joint"), float(mimic_el.get("multiplier", "1")),
                         float(mimic_el.get("offset", "0")))
            joint = Joint(el.get("name"), el.get("type"), el.find("parent").get("link"),
                          el.find("child").get("link"), transform(rpy_matrix(*rpy), xyz),
                          axis, lower, upper, mimic)
            model.joints[joint.name] = joint
            model.by_child[joint.child] = joint
        return model

    @cached_property
    def root_link(self) -> str:
        parents = {j.parent for j in self.joints.values()}
        children = set(self.by_child)
        (root,) = parents - children
        return root

    def chain(self, tip: str, root: str | None = None) -> list[Joint]:
        """Joints from ``root`` (default: the URDF root) down to ``tip``."""
        root = root or self.root_link
        out, link = [], tip
        while link != root:
            joint = self.by_child[link]
            out.append(joint)
            link = joint.parent
        return out[::-1]

    def joint_value(self, joint: Joint, q: dict) -> float:
        if joint.mimic is not None:
            leader, multiplier, offset = joint.mimic
            return multiplier * float(q.get(leader, 0.0)) + offset
        return float(q.get(joint.name, 0.0))

    def joint_motion(self, joint: Joint, value: float) -> np.ndarray:
        if joint.type in ("revolute", "continuous"):
            return transform(axis_angle_matrix(joint.axis, value), np.zeros(3))
        if joint.type == "prismatic":
            return transform(np.eye(3), joint.axis * value)
        return np.eye(4)

    def link_pose(self, tip: str, q: dict, root: str | None = None) -> np.ndarray:
        """Pose of ``tip`` in ``root`` for joint values ``q`` (missing joints are 0)."""
        T = np.eye(4)
        for joint in self.chain(tip, root):
            T = T @ joint.origin @ self.joint_motion(joint, self.joint_value(joint, q))
        return T

    def jacobian(self, tip: str, q: dict, joint_names: list[str], root: str | None = None) -> np.ndarray:
        """Geometric Jacobian ``(6, n)`` of ``tip`` in ``root`` for revolute ``joint_names``."""
        T = np.eye(4)
        axes, origins = {}, {}
        for joint in self.chain(tip, root):
            T = T @ joint.origin
            if joint.name in joint_names:
                axes[joint.name] = T[:3, :3] @ joint.axis
                origins[joint.name] = T[:3, 3].copy()
            T = T @ self.joint_motion(joint, self.joint_value(joint, q))
        p_tip = T[:3, 3]
        J = np.zeros((6, len(joint_names)))
        for i, name in enumerate(joint_names):
            if name in axes:
                J[:3, i] = np.cross(axes[name], p_tip - origins[name])
                J[3:, i] = axes[name]
        return J


def rotation_error(R_current: np.ndarray, R_goal: np.ndarray) -> np.ndarray:
    """Axis-angle vector rotating ``R_current`` onto ``R_goal``, world frame."""
    R = R_goal @ R_current.T
    angle = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0)))
    if angle < 1e-9:
        return np.zeros(3)
    if abs(angle - math.pi) < 1e-6:
        w, V = np.linalg.eigh((R + np.eye(3)) / 2.0)
        return V[:, -1] * angle
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * math.sin(angle))
    return axis * angle


def solve_ik(model: UrdfModel, tip: str, target: np.ndarray, joint_names: list[str],
             base_q: dict, seed: np.ndarray, limits: np.ndarray, *,
             position_only: bool = False, iters: int = 200, damping: float = 0.05,
             pos_tol: float = 1e-3, rot_tol: float = math.radians(1.0)):
    """Damped least-squares IK with joint-limit clamping.

    Returns ``(q, position error m, rotation error rad, converged)``.
    """
    q = np.array(seed, dtype=float)
    for _ in range(iters):
        full = dict(base_q, **dict(zip(joint_names, q)))
        T = model.link_pose(tip, full)
        dp = target[:3, 3] - T[:3, 3]
        dr = rotation_error(T[:3, :3], target[:3, :3])
        J = model.jacobian(tip, full, joint_names)
        if position_only:
            err, J = dp, J[:3]
        else:
            err = np.concatenate([dp, dr])
        if np.linalg.norm(dp) < pos_tol and (position_only or np.linalg.norm(dr) < rot_tol):
            return q, float(np.linalg.norm(dp)), float(np.linalg.norm(dr)), True
        dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(J.shape[0]), err)
        q = np.clip(q + dq, limits[:, 0], limits[:, 1])
    full = dict(base_q, **dict(zip(joint_names, q)))
    T = model.link_pose(tip, full)
    dp = np.linalg.norm(target[:3, 3] - T[:3, 3])
    dr = np.linalg.norm(rotation_error(T[:3, :3], target[:3, :3]))
    ok = dp < pos_tol and (position_only or dr < rot_tol)
    return q, float(dp), float(dr), bool(ok)
