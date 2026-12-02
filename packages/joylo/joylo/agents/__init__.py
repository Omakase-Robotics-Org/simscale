"""JoyLo agents and shared gripper constants for bimanual YAM teleoperation."""

# Match the simulated YAM finger limits in the standalone JoyLo environment.
GRIPPER_OPEN_POS = -0.0475    # fully open finger joint position (m)
GRIPPER_CLOSED_POS = 0.0      # fully closed finger joint position (m)
GRIPPER_RANGE = abs(GRIPPER_OPEN_POS - GRIPPER_CLOSED_POS)
GRIPPER_DELTA_PER_STEP = GRIPPER_RANGE / 20  # finger travel per step at 30 Hz (m)
GRIPPER_SPEED_M_S = 30 * GRIPPER_DELTA_PER_STEP

from .agent import JoyConAgent, YAMGelloAgent
