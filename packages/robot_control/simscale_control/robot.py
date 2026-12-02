"""Construct YAM controllers with calibrated dynamics before starting control.

Motor topology and encoder setup follow the MIT-licensed public i2rt factory.
See LICENSE-i2rt for attribution. No robot is connected at module import time.
"""

from contextlib import contextmanager
import logging
import threading
import time

import numpy as np

from .config import RobotConfig


def dynamics(path):
    """Load the public i2rt inverse-dynamics adapter and verify arm joint order."""
    import mujoco
    from i2rt.utils.mujoco_utils import MuJoCoKDL

    model = MuJoCoKDL(str(path))
    names = [mujoco.mj_id2name(model.model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(6)]
    if names != [f"joint{i}" for i in range(1, 7)]:
        raise ValueError(f"Expected joint1..joint6 first in the MJCF, got {names}")
    return model


def check_health(robot) -> None:
    """Fail if either public i2rt control thread has stopped."""
    if not robot.motor_chain.running or not robot._server_thread.is_alive():
        raise RuntimeError("i2rt control loop stopped; inspect CAN and motor errors")


@contextmanager
def connect_arm(channel: str, config: RobotConfig | None = None, *, leader: bool = False):
    """Connect an explicitly selected CAN bus and close it on every exit path.

    Opening a connection enables motors. Follower gripper initialization follows
    the public i2rt factory, including automatic endpoint calibration when needed.
    Applications use normalized gripper positions without supplying raw angles.
    Leaders use the public teaching-handle model, not the follower's payload.
    """
    if leader and config is not None:
        raise ValueError("Teaching handles use i2rt settings; do not supply a follower profile")
    if not leader and config is None:
        config = RobotConfig.load()
    from i2rt.motor_drivers.dm_driver import DMChainCanInterface, ReceiveMode
    from i2rt.robots.get_robot import get_encoder_chain
    from i2rt.robots.motor_chain_robot import MotorChainRobot
    from i2rt.robots.utils import GripperType

    class ManagedMotorChain(DMChainCanInterface):
        """Finish CAN writes before disabling motors and closing the bus.

        The pinned upstream close() only changes its running flag. Keep a handle
        to its writer thread so shutdown cannot race the final motor commands.
        """

        _writer = None
        _closed = False

        def __init__(self, *args, **kwargs):
            try:
                super().__init__(*args, **kwargs)
            except BaseException:
                self.close()
                raise

        def _set_torques_and_update_state(self):
            self._writer = threading.current_thread()
            super()._set_torques_and_update_state()

        def close(self):
            if self._closed:
                return
            self._closed = True
            super().close()
            if self._writer is not None:
                self._writer.join()
            if not hasattr(self, "motor_interface"):
                return
            try:
                for motor_id, _ in self.motor_list:
                    try:
                        self.motor_interface.motor_off(motor_id)
                    except Exception:
                        logging.exception("Could not disable motor %s", motor_id)
            finally:
                self.motor_interface.close()

    kind = GripperType.YAM_TEACHING_HANDLE if leader else GripperType.LINEAR_4310
    model_path = kind.get_xml_path() if leader else str(config.mjcf)
    limits = dynamics(model_path).joint_limits[:6].copy()
    motors = [(i, "DM4340" if i <= 3 else "DM4310") for i in range(1, 7 + int(not leader))]
    offsets = np.zeros(len(motors))

    def make_chain(with_encoder=False):
        return ManagedMotorChain(
            motors, offsets, np.ones(len(motors)), channel,
            motor_chain_name="simscale_yam", receive_mode=ReceiveMode.p16,
            start_thread=False, use_buffered_reader=False,
            get_same_bus_device_driver=get_encoder_chain if with_encoder else None,
        )

    # Match upstream's power-cycle angle unwrapping without commanding a pose.
    probe = make_chain()
    try:
        q = np.array([state.pos for state in probe.read_states()])
        offsets[q < -np.pi] = -2 * np.pi
        offsets[q > np.pi] = 2 * np.pi
    finally:
        probe.close()
    time.sleep(0.5)
    chain, robot = make_chain(with_encoder=leader), None
    try:
        kp = config.kp if not leader else np.zeros(6)
        kd = config.kd if not leader else np.zeros(6)
        # Teaching handles have different mass/payload; retain the pinned public
        # factory's scalar gravity factor rather than using follower calibration.
        gravity = np.full(6, 1.3) if leader else config.gravity_compensation
        kwargs = {}
        if not leader:
            gripper_kp, gripper_kd = kind.get_motor_kp_kd()
            kp, kd, gravity = np.r_[kp, gripper_kp], np.r_[kd, gripper_kd], np.r_[gravity, 1.0]
            kwargs = dict(gripper_index=6, gripper_type=kind,
                          gripper_limits=kind.get_gripper_limits(),
                          enable_gripper_calibration=kind.get_gripper_needs_calibration(),
                          limit_gripper_force=50.0)
            if kwargs["enable_gripper_calibration"]:
                print("Initializing gripper: i2rt will move it to measure its opening range.")
        robot = MotorChainRobot(
            motor_chain=chain, xml_path=model_path, use_gravity_comp=True,
            gravity_comp_factor=gravity, kp=kp, kd=kd, joint_limits=limits,
            zero_gravity_mode=True, **kwargs,
        )
        if not leader:
            robot.command_joint_pos(robot.get_joint_pos().copy())
        yield robot
    finally:
        if robot is None:
            chain.close()
        else:
            robot.close()
