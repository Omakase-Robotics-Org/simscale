"""Bimanual joint control and HDF5 demonstration recording for JoyLo and YAM Leader."""

import torch
from typing import Dict, Any, Tuple

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import RecorderManager
from simscale.datasets.metadata import write_asset_paths
from simscale.utils.recorders import StreamingRecorderManager
from simscale.robot.yam import YamActionLayout


def _serialize_task_info(data: Any) -> Any:
    """Recursively convert torch.Tensors in a data structure to plain Python types.

    Scalars become Python numbers and larger tensors become nested lists so the
    result is JSON-serializable; dicts/lists/tuples are walked recursively.
    """
    if isinstance(data, torch.Tensor):
        return data.item() if data.numel() == 1 else data.cpu().numpy().tolist()
    if isinstance(data, dict):
        return {key: _serialize_task_info(value) for key, value in data.items()}
    if isinstance(data, (list, tuple)):
        return type(data)(_serialize_task_info(item) for item in data)
    return data


class TeleopRecorderManager(StreamingRecorderManager):
    """Buffer teleoperation steps during an operator-started episode and export on save."""

    def __init__(self, cfg, env):
        """Initialize the recorder and enable manual (operator-triggered) export.

        Args:
            cfg: RecorderManager config (``env.cfg.recorders``).
            env (ManagerBasedRLEnv): The wrapped task environment.
        """
        super().__init__(cfg, env)
        self._manual_control = True

    def record_pre_step(self) -> None:
        """Capture the action and observations before physics advances."""
        if self._env.is_recording():
            self._env_steps_record += 1
            # Run the Isaac Lab recorder terms directly. The streaming hook also
            # flushes partial episodes, which would write data before a save.
            RecorderManager.record_pre_step(self)

    def record_post_physics_decimation_step(self) -> None:
        """Run any configured substep recorder terms during an active recording."""
        if self._env.is_recording():
            super().record_post_physics_decimation_step()

    def record_post_step(self) -> None:
        """Capture the resulting scene state during an active recording."""
        if self._env.is_recording():
            super().record_post_step()

    def export_episodes_manual(self, env_ids=None):
        """Export buffered episodes on operator request.

        Args:
            env_ids (Sequence[int] | None): Indices to export. None selects all environments.
        """
        return self.export_episodes(env_ids, from_step=False)

    def record_pre_reset(self, env_ids):
        """Record the pre-reset snapshot, tolerating envs without an open episode.

        Args:
            env_ids (Sequence[int]): Environment indices being reset.
        """
        super().record_pre_reset(env_ids)

    def set_success_to_episodes(self, env_ids, success_values):
        """Tag episodes with their success flag, skipping envs with no open episode.

        Args:
            env_ids (Sequence[int]): Environment indices to tag.
            success_values (Sequence[bool]): Success flag per ``env_ids`` entry.
        """
        if not hasattr(self, '_episodes') or self._episodes is None:
            return
            
        existing_env_ids = []
        success_values_subset = []
        
        for i, env_id in enumerate(env_ids):
            if env_id in self._episodes:
                existing_env_ids.append(env_id)
                success_values_subset.append(success_values[i])
        
        if not existing_env_ids:
            return
            
        success_values_tensor = torch.tensor(success_values_subset, dtype=torch.bool, device=self._env.device)
        
        super().set_success_to_episodes(existing_env_ids, success_values_tensor)


class TeleopManagerWrapper:
    """Manage operator-controlled HDF5 episodes and track the demo count for the current assets."""

    def __init__(self,
                 task_env: ManagerBasedRLEnv,
                 output_dir: str = "./datasets",
                 output_filename: str = "teleop_demos",
                 demos_per_asset: int = 3,
                 flush_every_n_steps: int = 100):
        """Initialize the wrapper and configure the environment for data collection.

        Args:
            task_env (ManagerBasedRLEnv): The task environment to wrap.
            output_dir (str): Directory to store dataset files.
            output_filename (str): Base filename for datasets (without extension).
            demos_per_asset (int): Number of demonstrations to collect per asset.
            flush_every_n_steps (int): HDF5 dataset chunk length in samples. The
                teleoperation recorder writes the buffered episode when the operator saves.
        """
        self.task_env = task_env
        self.output_dir = output_dir
        self.output_filename = output_filename
        self.flush_every_n_steps = flush_every_n_steps
        
        self.demos_per_asset = demos_per_asset
        self.current_demo_count = 0
        self.total_demos_collected = 0
        
        self._setup_data_collection()
        
        print(f"[INFO] TeleopManagerWrapper initialized")
        print(f"[INFO] - Using IsaacLab's RecorderManager system")
        print(f"[INFO] - Output directory: {output_dir}")
        print(f"[INFO] - Demos per asset: {demos_per_asset}")
    
    def _setup_data_collection(self):
        """Configure HDF5 output and install the operator-controlled recorder."""
        self.task_env.configure_for_data_collection(
            output_dir=self.output_dir,
            filename=self.output_filename
        )
        
        if self.task_env.recorder_manager is not None:
            del self.task_env.recorder_manager
            
        self.task_env.recorder_manager = TeleopRecorderManager(
            self.task_env.cfg.recorders,
            self.task_env,
        )
        self.task_env.recorder_manager.flush_steps = self.flush_every_n_steps
        self.task_env.recorder_manager.compression = 'lzf'
        
        print("[INFO] TeleopRecorderManager configured")
    
    def set_recording_assets(self, asset_paths: dict[str, str]) -> None:
        """Record the scene roles and instance paths that replay uses to rebuild this scene."""
        data_group = self.task_env.recorder_manager._dataset_file_handler._hdf5_data_group
        write_asset_paths(data_group, asset_paths)

    def step(self, action: torch.Tensor, metadata: Dict[str, Any] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Apply a bimanual action and record the step when a demonstration is active.

        Args:
            action (torch.Tensor): Action to apply, float tensor of shape (num_envs, 14).
            metadata (Dict[str, Any] | None): Extra key/values merged into the returned info dict.

        Returns:
            Tuple: ``(obs_dict, reward, terminated, truncated, info)`` from the env step.
        """
        obs_dict, reward, terminated, truncated, info = self.task_env.step(action)
        
        if metadata is not None:
            info.update(metadata)
        
        return obs_dict, reward, terminated, truncated, info
    
    def start_recording(self) -> bool:
        """Reset task progress and start an episode at the current robot and object poses.

        Returns:
            bool: True if recording started.
        """
        self.task_env.reset_success_check()
        return self.task_env.start_recording()

    def save_trajectory(self) -> bool:
        """Save the current trajectory and increment the demo counters.

        If a pose schedule is enabled, the environment also advances to the next
        pose for the following demo.

        Returns:
            bool: True if a trajectory was saved.
        """
        success = self.task_env.save_trajectory()
        if success:
            self.current_demo_count += 1
            self.total_demos_collected += 1
            print(f"[INFO] Trajectory saved (Demo {self.current_demo_count}/{self.demos_per_asset})")
        return success
    
    def reset_task(self) -> Tuple[Dict[str, Any], bool]:
        """Reset the task, discarding any in-progress episode without saving it.

        The next attempt starts from the same scheduled pose.

        Returns:
            Tuple: ``(demo_info, is_complete)`` where ``demo_info`` is the task info
            plus demo-tracking fields and ``is_complete`` flags that the target demo
            count has been reached.
        """
        self.task_env.reset_task()
        
        # Get updated task info
        task_info = self.task_env.get_current_task_info()
        
        # Add teleoperation-specific demo tracking info
        demo_info = {
            **_serialize_task_info(task_info),  # Include task environment info (serialized)
            "demo_count": self.current_demo_count,
            "demos_per_asset": self.demos_per_asset,
            "total_demos_collected": self.total_demos_collected,
            "progress_percent": (self.total_demos_collected / (_serialize_task_info(task_info).get("total_objects", 1) * self.demos_per_asset)) * 100,
            "demos_remaining": self.demos_per_asset - self.current_demo_count,
        }
        
        # Check if data collection is complete
        is_complete = self.current_demo_count >= self.demos_per_asset
        
        return demo_info, is_complete
    
    def is_data_collection_complete(self) -> bool:
        """Whether the target demo count for the current asset has been reached.

        Returns:
            bool: True if collection is complete.
        """
        return self.current_demo_count >= self.demos_per_asset

    def is_recording(self) -> bool:
        """Whether an episode is currently being recorded.

        Returns:
            bool: True if recording is active.
        """
        return self.task_env.is_recording()

    def close_data_collector(self):
        """Close the recorder and discard any episode the operator has not saved."""
        self.task_env.close_data_collector()

    def save_and_close(self):
        """Close the data collector after the operator has saved the desired episodes."""
        self.close_data_collector()

    def close(self):
        """Release the recorder at the end of a teleoperation session."""
        self.save_and_close()

    def get_current_task_info(self) -> Tuple[Dict[str, Any], bool]:
        """Return the current task info plus teleop demo-tracking fields.

        Returns:
            Tuple: ``(demo_info, is_complete)`` where ``is_complete`` reflects both the
            demo count and (if enabled) exhaustion of the pose schedule.
        """
        task_info = self.task_env.get_current_task_info()
        
        # Add teleoperation-specific demo tracking info
        demo_info = {
            **_serialize_task_info(task_info),  # Include task environment info (serialized)
            "demo_count": self.current_demo_count,
            "demos_per_asset": self.demos_per_asset,
            "total_demos_collected": self.total_demos_collected,
            "progress_percent": (self.total_demos_collected / (_serialize_task_info(task_info).get("total_objects", 1) * self.demos_per_asset)) * 100,
            "demos_remaining": self.demos_per_asset - self.current_demo_count,
        }
        
        # Check if data collection is complete
        # Consider both demo count AND pose schedule exhaustion
        is_complete = self.current_demo_count >= self.demos_per_asset
        
        # Also check if pose schedule is exhausted (if enabled)
        if hasattr(self.task_env, 'get_pose_schedule_info'):
            pose_info = self.task_env.get_pose_schedule_info()
            if pose_info.get("enabled", False) and pose_info.get("is_exhausted", False):
                is_complete = True
        
        return demo_info, is_complete
    
    def __getattr__(self, name):
        """Delegate unknown attribute access to the wrapped task environment.

        Args:
            name (str): Attribute name.

        Returns:
            The attribute resolved on ``self.task_env``.
        """
        return getattr(self.task_env, name)


class BimanualRPCServer:
    """RPC-facing controller exposing 14-dim bimanual joint commands over a task environment.

    The leader pushes a 14-dim command ``[left_arm(6), left_gripper(1),
    right_arm(6), right_gripper(1)]``; the server caches it and assembles the
    action tensor that drives the next env step. Optionally records via a
    :class:`TeleopManagerWrapper`.
    """

    def __init__(self, task_env: ManagerBasedRLEnv, teleop_wrapper: TeleopManagerWrapper = None):
        """Initialize the RPC server.

        Args:
            task_env (ManagerBasedRLEnv): The task environment to control.
            teleop_wrapper (TeleopManagerWrapper | None): Recorder wrapper; if None,
                steps go straight to the env and recording calls are no-ops.
        """
        self.task_env = task_env
        self.teleop_wrapper = teleop_wrapper
        
        # Command storage for bimanual control
        self.left_arm_command = None
        self.right_arm_command = None
        self.left_gripper_command = None
        self.right_gripper_command = None
        
    def get_left_joint_pos(self):
        """Read the left arm's six joint positions (arm DOF only, gripper excluded).

        Returns:
            np.ndarray: Joint positions, float32 array of shape (6,).
        """
        left_arm = self.task_env.scene["left_arm"]
        return left_arm.data.joint_pos.torch[0, :6].cpu().numpy()  # First 6 joints (arm only)

    def get_right_joint_pos(self):
        """Read the right arm's six joint positions (arm DOF only, gripper excluded).

        Returns:
            np.ndarray: Joint positions, float32 array of shape (6,).
        """
        right_arm = self.task_env.scene["right_arm"]
        return right_arm.data.joint_pos.torch[0, :6].cpu().numpy()  # First 6 joints (arm only)

    def get_left_gripper_pos(self):
        """Read the left gripper's continuous finger-joint position.

        Returns:
            float: Measured prismatic finger position in meters.
        """
        left_arm = self.task_env.scene["left_arm"]
        return float(
            left_arm.data.joint_pos.torch[
                0, YamActionLayout.ARM_GRIPPER_JOINT_INDEX
            ].item()
        )

    def get_right_gripper_pos(self):
        """Read the right gripper's continuous finger-joint position.

        Returns:
            float: Measured prismatic finger position in meters.
        """
        right_arm = self.task_env.scene["right_arm"]
        return float(
            right_arm.data.joint_pos.torch[
                0, YamActionLayout.ARM_GRIPPER_JOINT_INDEX
            ].item()
        )

    def command_bimanual_joint_pos(self, joint_pos):
        """Cache a 14-dim bimanual joint command for the next step.

        Args:
            joint_pos (Sequence[float]): Length-14 command
                ``[left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)]``.
                Gripper entries are absolute finger joint positions (continuous).

        Raises:
            ValueError: if ``joint_pos`` does not have length 14.
        """
        if len(joint_pos) != YamActionLayout.DIM:
            raise ValueError(
                f"Expected {YamActionLayout.DIM} DOF for bimanual control, "
                f"got {len(joint_pos)}"
            )

        # Set individual commands
        self.left_arm_command = joint_pos[YamActionLayout.LEFT_ARM]
        self.right_arm_command = joint_pos[YamActionLayout.RIGHT_ARM]
        # Gripper values are absolute finger joint positions (continuous control)
        self.left_gripper_command = float(joint_pos[YamActionLayout.LEFT_GRIPPER])
        self.right_gripper_command = float(joint_pos[YamActionLayout.RIGHT_GRIPPER])

    def get_combined_action(self):
        """Assemble the 14-dim bimanual action tensor from cached commands.

        Any command not yet set falls back to the arm/gripper's current measured state.

        Returns:
            torch.Tensor: Action of shape (1, 14),
            ``[left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)]``.
        """
        # Get current positions if no commands set
        if self.left_arm_command is None:
            self.left_arm_command = self.get_left_joint_pos()
        if self.right_arm_command is None:
            self.right_arm_command = self.get_right_joint_pos()
        if (
            not hasattr(self, "left_gripper_command")
            or self.left_gripper_command is None
        ):
            self.left_gripper_command = self.get_left_gripper_pos()
        if (
            not hasattr(self, "right_gripper_command")
            or self.right_gripper_command is None
        ):
            self.right_gripper_command = self.get_right_gripper_pos()

        # Assemble [left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)].
        combined_action = torch.zeros(1, YamActionLayout.DIM, device=self.task_env.device)
        combined_action[0, YamActionLayout.LEFT_ARM] = torch.from_numpy(self.left_arm_command).float()
        combined_action[0, YamActionLayout.LEFT_GRIPPER] = self.left_gripper_command
        combined_action[0, YamActionLayout.RIGHT_ARM] = torch.from_numpy(self.right_arm_command).float()
        combined_action[0, YamActionLayout.RIGHT_GRIPPER] = self.right_gripper_command

        return combined_action
    
    def step_with_commands(self, metadata: Dict[str, Any] = None):
        """Step the environment using the currently cached commands.

        Args:
            metadata (Dict[str, Any] | None): Extra metadata to record with this step.

        Returns:
            Tuple: ``(obs_dict, reward, terminated, truncated, info)`` from the env step.
        """
        action = self.get_combined_action()

        if self.teleop_wrapper:
            return self.teleop_wrapper.step(action, metadata)
        else:
            return self.task_env.step(action)

    # Expose teleop wrapper methods if available; no-op fallbacks when unwrapped.
    def reset_task(self):
        """Discard the in-progress episode and reset the task.

        Returns:
            Tuple: ``(info, is_complete)``; when no recorder is attached, ``info`` is
            the env reset info and ``is_complete`` is False.
        """
        if self.teleop_wrapper:
            return self.teleop_wrapper.reset_task()
        else:
            obs_dict, info = self.task_env.reset()
            return info, False
    
    def start_recording(self):
        """Start a new recording episode, or no-op if unwrapped.

        Returns:
            bool: True if recording started, else False.
        """
        if self.teleop_wrapper:
            return self.teleop_wrapper.start_recording()
        return False

    def save_trajectory(self):
        """Save the current trajectory, or no-op if unwrapped.

        Returns:
            bool: True if a trajectory was saved, else False.
        """
        if self.teleop_wrapper:
            return self.teleop_wrapper.save_trajectory()
        return False

    def is_recording(self):
        """Whether an episode is currently being recorded.

        Returns:
            bool: True if recording is active (always False when unwrapped).
        """
        if self.teleop_wrapper:
            return self.teleop_wrapper.is_recording()
        return False

    def is_data_collection_complete(self):
        """Whether the target demo count has been reached.

        Returns:
            bool: True if collection is complete (always False when unwrapped).
        """
        if self.teleop_wrapper:
            return self.teleop_wrapper.is_data_collection_complete()
        return False

    def close_data_collector(self):
        """Flush and close the data collector, or no-op if unwrapped."""
        if self.teleop_wrapper:
            self.teleop_wrapper.close_data_collector()

    def get_current_task_info(self):
        """Return current task info as an ``(info, is_complete)`` tuple.

        Returns:
            Tuple: ``(task_info, is_complete)``; ``is_complete`` is always False when
            no recorder is attached.
        """
        if self.teleop_wrapper:
            return self.teleop_wrapper.get_current_task_info()
        else:
            # Return tuple format for consistency
            task_info = self.task_env.get_current_task_info()
            return task_info, False
