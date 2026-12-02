"""Serve simulator teleoperation on the simulation thread through Portal RPC."""

from collections import deque
from concurrent.futures import Future
from functools import partial
from queue import Empty, Queue
import threading

import numpy as np
import portal


class PortalSimServer:
    """Serve leader RPCs and apply their effects on the simulation thread.

    The network thread keeps the latest motion target. The simulation loop
    services queries and recording requests, then picks up that target.

    Args:
        rpc_server: Bimanual joint controller wrapping the task environment.
        port (int): Portal listener port on a trusted local network.
        teleop_wrapper: Optional HDF5 demonstration recorder.
    """

    def __init__(self, rpc_server, port: int, teleop_wrapper=None):
        self._rpc = rpc_server
        self._recorder = teleop_wrapper
        self._requests = Queue()
        self._latest_target = deque(maxlen=1)
        self._server = portal.Server(port, errors=False)
        self._server.bind("command_bimanual_joint_pos", self._queue_target)
        self._server.bind(
            "command_joint_state",
            lambda state: self._queue_target(state["pos"] if isinstance(state, dict) else state),
        )
        methods = dict(num_dofs=lambda: 14, get_joint_pos=self._joint_positions,
                       get_gripper_limits=self._gripper_limits,
                       get_observations=self._observations)
        if teleop_wrapper is not None:
            methods.update(reset_task=teleop_wrapper.reset_task,
                           get_task_info=teleop_wrapper.get_current_task_info,
                           start_recording=teleop_wrapper.start_recording,
                           save_trajectory=teleop_wrapper.save_trajectory,
                           is_recording=teleop_wrapper.is_recording,
                           close_data_collector=teleop_wrapper.close_data_collector)
        for name, method in methods.items():
            self._server.bind(name, partial(self._request, name, method))

    def _request(self, name, method, *args, **kwargs):
        future = Future()
        self._requests.put((name, method, args, kwargs, future))
        try:
            return future.result(timeout=10)
        except TimeoutError:
            future.cancel()
            raise

    def process_pending_requests(self) -> bool:
        """Service requests and apply the newest leader target before the physics step.

        Return True after servicing a save or reset so the caller skips this
        step. Both requests clear pending motion before the next episode.
        """
        interrupted = False
        # Bound each drain so a fast client cannot starve physics stepping.
        for _ in range(100):
            try:
                name, method, args, kwargs, future = self._requests.get_nowait()
            except Empty:
                break
            if not future.set_running_or_notify_cancel():
                continue
            try:
                result = method(*args, **kwargs)
                if name in ("reset_task", "save_trajectory"):
                    self._clear_commands()
                    interrupted = True
                future.set_result(result)
            except Exception as error:
                future.set_exception(error)
        if not interrupted and self._latest_target:
            self._rpc.command_bimanual_joint_pos(self._latest_target.popleft())
        return interrupted

    def _clear_commands(self):
        self._latest_target.clear()
        for side in ("left", "right"):
            setattr(self._rpc, f"{side}_arm_command", None)
            setattr(self._rpc, f"{side}_gripper_command", None)

    def _queue_target(self, positions):
        """Replace the pending target with a copy of the latest absolute joint positions."""
        positions = np.asarray(positions, dtype=float)
        if positions.shape != (14,) or not np.isfinite(positions).all():
            raise ValueError("Expected 14 finite joint/finger positions")
        self._latest_target.append(positions.copy())

    def _joint_positions(self):
        return np.r_[self._rpc.get_left_joint_pos(), self._rpc.get_left_gripper_pos(),
                     self._rpc.get_right_joint_pos(), self._rpc.get_right_gripper_pos()]

    def _gripper_limits(self):
        spec = self._rpc.task_env.cfg._robot_spec
        return {side: [spec.finger_closed(side), spec.finger_open(side)]
                for side in ("left", "right")}

    def _observations(self):
        positions, velocities = [], []
        for side in ("left", "right"):
            arm = self._rpc.task_env.scene[f"{side}_arm"]
            indices = [arm.joint_names.index(f"joint{i}") for i in range(1, 7)]
            indices.append(arm.joint_names.index("left_finger"))
            positions.append(arm.data.joint_pos.torch[0, indices].cpu().numpy().copy())
            velocities.append(arm.data.joint_vel.torch[0, indices].cpu().numpy().copy())
        return dict(joint_pos=np.concatenate(positions), joint_vel=np.concatenate(velocities),
                    left_joint_pos=positions[0], right_joint_pos=positions[1],
                    left_joint_vel=velocities[0], right_joint_vel=velocities[1])

    def start_server_thread(self) -> threading.Thread:
        """Start the network listener; call process_pending_requests from the sim loop."""
        thread = threading.Thread(target=self._server.start, daemon=True)
        thread.start()
        return thread

    def close(self) -> None:
        """Close the network listener."""
        self._server.close()


def apply_teleop_render_optimizations(task_env):
    """Remove Kit viewport frame limits without changing camera quality settings."""
    import carb

    settings = carb.settings.get_settings()
    for loop in ("present", "main", "rendering_0"):
        settings.set_bool(f"/app/runLoops/{loop}/rateLimitEnabled", False)
