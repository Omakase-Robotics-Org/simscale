"""LeRobot feature layout of a robot's recorded datasets.

A schema turns SimScale's per-arm joint vector (arm joints and one gripper column
per arm, :func:`simscale.robot.binding.action_columns`) into the dataset's
``observation.state`` and ``action`` rows, names those features, lists the video
keys, and adds any constant per-frame features. ``robot.lerobot.schema`` in the
robot YAML selects it; the default is the joint vector itself.
"""

from __future__ import annotations

import importlib

import numpy as np

SCHEMAS = {
    "joint_vector": "simscale.datasets.lerobot_schema:JointVectorSchema",
    "d1_recorded": "simscale.robot.d1.lerobot_schema:D1RecordedSchema",
}


class JointVectorSchema:
    """State and action are the joint vector; names from ``spec.lerobot_joint_names``."""

    def __init__(self, spec):
        self.spec = spec
        self.names = [n for arm in spec.arm_names for n in spec.lerobot_joint_names(arm)]

    @property
    def robot_type(self) -> str:
        return self.spec.raw.get("lerobot", {}).get("robot_type", "bimanual_yam")

    def lowdim_features(self) -> dict:
        return {
            key: {"dtype": "float32", "shape": (len(self.names),), "names": list(self.names)}
            for key in ("action", "observation.state")
        }

    def extra_features(self) -> dict:
        return {}

    def video_keys(self) -> list[str]:
        """Rendered keys (``observation.images.<key>``), in camera order."""
        return [self.spec.camera_lerobot_key(name) for name in self.spec.camera_names]

    def unrendered_video_keys(self) -> list[str]:
        return []

    def encode_state(self, joint_vector: np.ndarray) -> np.ndarray:
        return np.asarray(joint_vector, dtype=np.float32)

    def encode_action(self, joint_vector: np.ndarray) -> np.ndarray:
        return np.asarray(joint_vector, dtype=np.float32)

    def extra_values(self) -> dict:
        return {}

    def dataset_features(self, *, width: int, height: int, fps: float) -> dict:
        """Every feature passed to ``LeRobotDataset.create``: low-dim, video, constants."""
        video = {
            "dtype": "video",
            "shape": [height, width, 3],
            "names": ["height", "width", "channels"],
            "video_info": {
                "video.height": height,
                "video.width": width,
                "video.codec": "libx264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "video.fps": fps,
                "video.channels": 3,
                "has_audio": False,
            },
        }
        keys = self.video_keys() + self.unrendered_video_keys()
        return {
            **self.lowdim_features(),
            **{f"observation.images.{key}": dict(video, video_info=dict(video["video_info"])) for key in keys},
            **self.extra_features(),
        }

    def modality_slices(self) -> dict:
        """``{"left_arm": (start, end, names), "left_gripper": ...}`` of the state vector."""
        slices, offset = {}, 0
        for arm in self.spec.arm_names:
            names = self.spec.lerobot_joint_names(arm)
            side, dof = self.spec.arm_side(arm), len(names) - 1
            slices[f"{side}_arm"] = (offset, offset + dof, names[:dof])
            slices[f"{side}_gripper"] = (offset + dof, offset + dof + 1, names[dof:])
            offset += dof + 1
        return slices


def schema_for(spec):
    """The LeRobot schema selected by ``spec.raw["lerobot"]["schema"]``."""
    name = spec.raw.get("lerobot", {}).get("schema", "joint_vector")
    module, _, attr = SCHEMAS[name].partition(":")
    return getattr(importlib.import_module(module), attr)(spec)
