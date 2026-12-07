"""Jaw closedness of the recorded datasets <-> the D1 jaw joint the action drives.

SimScale actions and observations carry the driven jaw joint position in meters
(``gripper.drive_joint``; 0 = open, ``finger_closed`` = closed). Recorded D1
datasets carry closedness ``c`` in [0, 1] with 1.0 = closed, on the hand's own
stroke (``gripper.dataset_closedness``). The hardware CAN value is 0 = closed,
which is ``1 - c``. Every conversion between these goes through this module.
"""

from __future__ import annotations

import numpy as np


def _stroke(spec, side: str) -> tuple[float, float]:
    block = spec.gripper.get("dataset_closedness") or {}
    if block.get("scale", "stroke") != "stroke":
        raise ValueError(f"unsupported dataset closedness scale {block.get('scale')!r}")
    return spec.finger_open(side), float(block.get("joint_at_closed", spec.finger_closed(side)))


def closedness_to_joint(spec, side: str, closedness):
    """Dataset closedness (1.0 = closed) -> jaw joint position (m), clipped to [0, 1] first."""
    open_q, closed_q = _stroke(spec, side)
    c = np.clip(np.asarray(closedness, dtype=np.float64), 0.0, 1.0)
    return open_q + c * (closed_q - open_q)


def joint_to_closedness(spec, side: str, joint):
    """Jaw joint position (m) -> dataset closedness (1.0 = closed)."""
    open_q, closed_q = _stroke(spec, side)
    return (np.asarray(joint, dtype=np.float64) - open_q) / (closed_q - open_q)


def closedness_to_hardware(closedness):
    """Dataset closedness -> hardware CAN convention (0 = closed, 1 = open)."""
    return 1.0 - np.asarray(closedness, dtype=np.float64)


def hardware_to_closedness(value):
    """Hardware CAN convention (0 = closed) -> dataset closedness (1.0 = closed)."""
    return 1.0 - np.asarray(value, dtype=np.float64)
