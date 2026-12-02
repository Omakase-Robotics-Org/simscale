"""Simulator teleoperation and recording for i2rt and JoyLo leaders."""

__all__ = ["TeleopManagerWrapper", "BimanualRPCServer", "TeleopRecorderManager"]


def __getattr__(name):
    """Load simulator wrappers only when requested after runtime initialization."""
    if name in __all__:
        from . import teleop_server
        return getattr(teleop_server, name)
    raise AttributeError(name)
