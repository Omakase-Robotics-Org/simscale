"""Coupled D1 wrist limit: the joint-7 range shrinks as joint 6 bends.

``|q7| <= min(nominal, y0 + (|q6| - x0) (y1 - y0) / (x1 - x0)) - margin`` in degrees,
from ``wrist_coupling`` in ``configs/robot/d1.yaml`` (per gripper model, else the
robot default). Works on numpy arrays and
torch tensors.
"""

from __future__ import annotations

import math


def coupling_config(spec) -> dict:
    """The selected gripper model's ``wrist_coupling``, else the robot default."""
    block = spec.gripper_model_config.get("wrist_coupling")
    return dict(block if block is not None else spec.raw.get("wrist_coupling") or {})


def _params(spec):
    block = coupling_config(spec)
    (x0, y0), (x1, y1) = block["points_deg"]
    return (math.radians(x0), math.radians(y0), (y1 - y0) / (x1 - x0),
            math.radians(block.get("nominal_deg", 90.0)), math.radians(block.get("margin_deg", 0.0)),
            bool(block.get("enforce", False)))


def joint7_limit(spec, q6):
    """Largest allowed ``|q7|`` (rad) at joint-6 position ``q6`` (rad)."""
    x0, y0, slope, nominal, margin, _ = _params(spec)
    if hasattr(q6, "abs"):
        bound = y0 + (q6.abs() - x0) * slope
        return bound.clamp(max=nominal) - margin
    import numpy as np
    bound = y0 + (np.abs(q6) - x0) * slope
    return np.minimum(bound, nominal) - margin


def enforced(spec) -> bool:
    return _params(spec)[5]


def clamp_joint7(spec, q6, q7):
    """``q7`` clipped to the coupled limit at ``q6``."""
    limit = joint7_limit(spec, q6)
    if hasattr(q7, "clamp"):
        import torch
        return torch.maximum(torch.minimum(q7, limit), -limit)
    import numpy as np
    return np.clip(q7, -limit, limit)


def violations(spec, q6, q7):
    """Boolean mask of samples whose ``|q7|`` exceeds the coupled limit."""
    limit = joint7_limit(spec, q6)
    return (q7.abs() if hasattr(q7, "abs") else __import__("numpy").abs(q7)) > limit
