"""The D1 recorded-dataset layout (``OmakaseAI/coffee-pour-20261127-eyhd``, LeRobot v3.0).

``observation.state`` and ``action`` are 19 float32 values::

    [left arm 7, left_gripper, right arm 7, right_gripper, lift_height, neck_pan, neck_tilt]

with grippers as closedness (1.0 = closed) and the neck tilt in the daemon sign
(URDF tilt negated). Gripper commands are snapped to the recorded command levels
(0.70 open, 1.00 closed). Lift and neck are the held body pose in both rows.
Unrendered cameras are written as black frames so the feature set equals the
recorded one; ``subtask_index`` is the recorded constant.
"""

from __future__ import annotations

import numpy as np

from simscale.datasets.lerobot_schema import JointVectorSchema

from .gripper import joint_to_closedness


class D1RecordedSchema(JointVectorSchema):
    def __init__(self, spec):
        super().__init__(spec)
        self.cfg = dict(spec.raw["lerobot"])
        self.names = list(self.cfg["state_names"])
        body = spec.raw["body"]
        self._body = np.array([body["lift_joint"], body["neck_pan_joint"], -body["neck_tilt_joint"]],
                              dtype=np.float64)
        self._levels = np.asarray(self.cfg.get("gripper_command_levels") or [], dtype=np.float64)

    @property
    def robot_type(self) -> str:
        return self.cfg["robot_type"]

    def lowdim_features(self) -> dict:
        return {
            key: {"dtype": "float32", "shape": (len(self.names),), "names": {"axes": list(self.names)}}
            for key in ("action", "observation.state")
        }

    def extra_features(self) -> dict:
        return {key: {"dtype": "int64", "shape": (1,), "names": None}
                for key in self.cfg.get("constant_int_features", {})}

    def extra_values(self) -> dict:
        return {key: np.array([value], dtype=np.int64)
                for key, value in self.cfg.get("constant_int_features", {}).items()}

    def unrendered_video_keys(self) -> list[str]:
        return list(self.cfg.get("unrendered_video_keys", []))

    def _encode(self, joint_vector, snap: bool) -> np.ndarray:
        v = np.asarray(joint_vector, dtype=np.float64)
        left = joint_to_closedness(self.spec, "left", v[7])
        right = joint_to_closedness(self.spec, "right", v[15])
        if snap and self._levels.size:
            left = self._levels[np.argmin(np.abs(self._levels - left))]
            right = self._levels[np.argmin(np.abs(self._levels - right))]
        row = np.concatenate([v[0:7], [left], v[8:15], [right], self._body])
        return row.astype(np.float32)

    def encode_state(self, joint_vector):
        return self._encode(joint_vector, snap=False)

    def encode_action(self, joint_vector):
        return self._encode(joint_vector, snap=True)

    def modality_slices(self) -> dict:
        n = self.names
        return {"left_arm": (0, 7, n[0:7]), "left_gripper": (7, 8, n[7:8]),
                "right_arm": (8, 15, n[8:15]), "right_gripper": (15, 16, n[15:16]),
                "body": (16, 19, n[16:19])}
