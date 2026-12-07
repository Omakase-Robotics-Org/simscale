"""The D1 as SimScale configures it: URDF plus the held body pose from the robot spec.

``D1Model`` answers the kinematic questions the embodiment needs without a
simulator: world poses of the end-effector and camera links for given arm joints,
with base, lift and neck at ``body`` from ``configs/robot/d1.yaml``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .kinematics import UrdfModel, solve_ik

DESCRIPTION_DIR = Path(__file__).resolve().parent / "description"


class D1Model:
    def __init__(self, spec, urdf_path: str | Path | None = None):
        self.spec = spec
        self.urdf_path = Path(urdf_path or DESCRIPTION_DIR / spec.raw["asset"]["urdf_file"])
        self.urdf = UrdfModel.load(self.urdf_path)

    def body_joint_positions(self) -> dict:
        """Base, lift and neck joint values held by the embodiment."""
        body = self.spec.raw["body"]
        q = dict(body.get("base", {}))
        for key in ("lift_joint", "neck_pan_joint", "neck_tilt_joint"):
            q[key] = float(body[key])
        return q

    def home_joint_positions(self) -> dict:
        return {k: float(v) for k, v in self.spec.raw["home"].items()}

    def joint_limits(self, arm_name: str) -> np.ndarray:
        """``(dof, 2)`` URDF limits of the arm joints, in spec order."""
        return np.array([[self.urdf.joints[j].lower, self.urdf.joints[j].upper]
                         for j in self.spec.arm_joint_names(arm_name)])

    def full_q(self, arm_q: dict | None = None) -> dict:
        q = self.body_joint_positions()
        q.update(self.home_joint_positions())
        q.update(arm_q or {})
        return q

    def eef_pose(self, arm_name: str, arm_joints, other: dict | None = None) -> np.ndarray:
        """World pose of ``spec.eef_link(arm_name)`` for the arm's joint vector."""
        names = self.spec.arm_joint_names(arm_name)
        q = self.full_q(other)
        q.update(dict(zip(names, np.asarray(arm_joints, dtype=float))))
        return self.urdf.link_pose(self.spec.eef_link(arm_name), q)

    def link_pose(self, link: str, q: dict | None = None) -> np.ndarray:
        return self.urdf.link_pose(link, self.full_q(q))

    def pad_midpoint(self, arm_name: str, arm_joints, closedness_joint: float = 0.0) -> np.ndarray:
        """World position of the midpoint between the two jaw pad frames."""
        side = self.spec.arm_side(arm_name)
        q = dict(zip(self.spec.arm_joint_names(arm_name), np.asarray(arm_joints, dtype=float)))
        q[self.spec.gripper_drive_joint(arm_name)] = closedness_joint
        a = self.link_pose(f"{side}_ee_jaw_r_pad", q)[:3, 3]
        b = self.link_pose(f"{side}_ee_jaw_l_pad", q)[:3, 3]
        return 0.5 * (a + b)

    def reach(self, arm_name: str, link: str, target: np.ndarray, *, seed=None,
              position_only: bool = True, iters: int = 300):
        """IK of ``link`` to ``target`` (4x4) over the arm joints; body held."""
        names = self.spec.arm_joint_names(arm_name)
        base = self.full_q()
        seed = np.array([base[n] for n in names]) if seed is None else np.asarray(seed, float)
        return solve_ik(self.urdf, link, target, names, base, seed, self.joint_limits(arm_name),
                        position_only=position_only, iters=iters)
