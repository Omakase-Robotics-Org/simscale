"""Sinusoidal excitation and trajectory validation, without hardware access."""

import numpy as np


def chirp(times, center, amplitude: float, start_hz: float, end_hz: float,
          duration: float, ramp: float, joints=range(6)) -> np.ndarray:
    """Generate a smoothly windowed chirp around the selected arm pose.

    Args:
        times (np.ndarray): Seconds from the start of excitation.
        center (np.ndarray): Six arm joint angles around which to oscillate, in radians.
        amplitude (float): Maximum joint displacement in radians.
        start_hz (float): Initial sinusoid frequency.
        end_hz (float): Final sinusoid frequency.
        duration (float): Excitation duration in seconds.
        ramp (float): Raised-cosine ramp duration at each end.
        joints (Iterable[int]): Zero-based joints to excite.

    Returns:
        np.ndarray: Position commands of shape (T, 6).
    """
    values = np.asarray([amplitude, start_hz, end_hz, duration, ramp])
    if not np.isfinite(values).all() or np.any(values <= 0) or 2 * ramp > duration:
        raise ValueError("Use positive finite chirp parameters with 2 * ramp <= duration")
    center = np.asarray(center, dtype=float)
    if center.shape != (6,) or not np.isfinite(center).all():
        raise ValueError("Center must contain six finite joint positions")
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or not np.isfinite(t).all() or np.any((t < 0) | (t > duration)):
        raise ValueError("Chirp times must be a vector within [0, duration]")
    indices = np.asarray(list(joints), dtype=int)
    if len(indices) == 0 or np.any((indices < 0) | (indices >= 6)):
        raise ValueError("Joint indices must lie in [0, 5]")
    edge = np.clip(np.minimum(t, duration - t) / ramp, 0, 1)
    envelope = 0.5 - 0.5 * np.cos(np.pi * edge)
    phase = 2 * np.pi * (start_hz * t + 0.5 * (end_hz - start_hz) / duration * t**2)
    result = np.tile(center, (len(t), 1))
    result[:, indices] += (amplitude * envelope * np.sin(phase))[:, None]
    return result


def validate_trajectory(commands, limits, sample_hz: float, max_velocity: float,
                        margin: float = 0.05) -> None:
    """Reject a command trajectory outside joint or finite-difference speed limits."""
    if not np.isfinite([sample_hz, max_velocity, margin]).all() or sample_hz <= 0 or max_velocity <= 0 or margin < 0:
        raise ValueError("Invalid trajectory validation limits")
    commands, limits = np.asarray(commands), np.asarray(limits)
    if commands.ndim != 2 or commands.shape[1] != 6 or len(commands) < 2 or not np.isfinite(commands).all():
        raise ValueError("Commands must have finite shape (T, 6), with T >= 2")
    if np.any(commands < limits[:, 0] + margin) or np.any(commands > limits[:, 1] - margin):
        raise ValueError("Trajectory exceeds the model joint limits or their requested margin")
    if np.max(np.abs(np.diff(commands, axis=0))) * sample_hz > max_velocity:
        raise ValueError("Trajectory exceeds --max-velocity; reduce amplitude/frequency or increase the raise duration")
