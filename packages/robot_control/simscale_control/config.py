"""Validated hardware settings and model provenance."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import I2RT_REVISION

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = PACKAGE_DIR / "yam.json"
DEFAULT_MODEL = PACKAGE_DIR / "models/yam_linear_4310.xml"


def vector(value, name: str, minimum: float = 0.0) -> np.ndarray:
    """Validate a finite, nonnegative value for each of the six arm joints."""
    result = np.asarray(value, dtype=float)
    if result.shape != (6,) or not np.isfinite(result).all() or np.any(result < minimum):
        raise ValueError(f"{name} must contain six finite values >= {minimum}")
    return result


def gravity_factors(value) -> np.ndarray:
    """Validate six gravity multipliers in the supported calibration range [0, 2]."""
    result = vector(value, "gravity_compensation")
    if np.any(result > 2):
        raise ValueError("Gravity factors must lie between 0 and 2; check the entered joint values")
    return result


@dataclass(frozen=True)
class RobotConfig:
    """Controller gains, gravity scales, and a six-axis YAM dynamics model.

    Args:
        kp (np.ndarray): Position gains in N m/rad, in joint1..joint6 order.
        kd (np.ndarray): Velocity gains in N m s/rad.
        gravity_compensation (np.ndarray): Per-joint inverse-dynamics multipliers.
        mjcf (Path): Model including the linear gripper and wrist camera payload.
        source (Path | None): Configuration file from which these settings were loaded.
    """

    kp: np.ndarray
    kd: np.ndarray
    gravity_compensation: np.ndarray
    mjcf: Path
    source: Path | None = None

    @classmethod
    def load(cls, path: str | None = None, mjcf: str | None = None) -> "RobotConfig":
        """Load a JSON calibration, resolving custom model paths beside that file."""
        source = Path(path or os.environ.get("SIMSCALE_ROBOT_CONFIG") or DEFAULT_CONFIG).expanduser().resolve()
        data = json.loads(source.read_text())
        if not isinstance(data, dict):
            raise ValueError("Controller configuration must be a JSON object")
        unknown = set(data) - {"kp", "kd", "gravity_compensation", "mjcf"}
        if unknown:
            raise ValueError(f"Unknown controller settings: {sorted(unknown)}")
        missing = {"kp", "kd", "gravity_compensation"} - set(data)
        if missing:
            raise ValueError(f"Controller configuration is missing: {', '.join(sorted(missing))}")
        model = DEFAULT_MODEL
        if "mjcf" in data:
            if not isinstance(data["mjcf"], str) or not data["mjcf"]:
                raise ValueError("mjcf must be a nonempty model filename")
            model = source.parent / Path(data["mjcf"]).expanduser()
        if mjcf:
            model = Path(mjcf).expanduser()
        if not model.is_file():
            raise FileNotFoundError(model)
        return cls(vector(data["kp"], "kp"), vector(data["kd"], "kd"),
                   gravity_factors(data["gravity_compensation"]), model.resolve(), source)

    def metadata(self) -> dict:
        """Return serializable calibration and dependency provenance."""
        return dict(kp=self.kp.tolist(), kd=self.kd.tolist(),
                    gravity_compensation=self.gravity_compensation.tolist(),
                    mjcf=str(self.mjcf), mjcf_sha256=hashlib.sha256(self.mjcf.read_bytes()).hexdigest(),
                    i2rt_revision=I2RT_REVISION)
