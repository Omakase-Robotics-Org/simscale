"""Batched Isaac Lab 3 rollouts for free-air gain identification.

Import this module after launching the simulator runtime.
"""

import numpy as np
import torch

from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext


class ArmRollout:
    """Simulate candidate gains against one timestamped command trajectory.

    Args:
        sim_cfg: Resolved PhysX simulation configuration without cameras.
        arm_cfg: Articulation configuration for one robot arm.
        num_envs (int): Maximum number of candidates evaluated in one batch.
    """

    def __init__(self, sim_cfg, arm_cfg, num_envs: int = 13):
        self.num_envs = num_envs
        self.sim = SimulationContext(sim_cfg)
        cfg = InteractiveSceneCfg(num_envs=num_envs, env_spacing=2.5)
        cfg.arm = arm_cfg.copy().replace(prim_path="{ENV_REGEX_NS}/Arm")
        cfg.arm.init_state.pos = (0, 0, 0)
        self.scene = InteractiveScene(cfg)
        self.sim.reset()
        self.arm = self.scene["arm"]
        self.ids = [self.arm.joint_names.index(f"joint{i}") for i in range(1, 7)]
        self.device = sim_cfg.device
        self.dt = sim_cfg.dt
        self.default_kp = self.arm.data.joint_stiffness.torch[0, self.ids].cpu().numpy().copy()
        self.default_kd = self.arm.data.joint_damping.torch[0, self.ids].cpu().numpy().copy()

    def __call__(self, gains, recording):
        """Return positions/velocities at t=0 and each exact post-step sample time.

        Args:
            gains (np.ndarray): Shape (K, 12), six kp followed by six kd values.
            recording (dict): A preprocessed recording from prepare_recording.

        Returns:
            tuple[np.ndarray, np.ndarray]: Position and velocity arrays (K, T, 6).
        """
        gains = np.atleast_2d(gains)
        count = len(gains)
        if gains.shape != (count, 12) or not 0 < count <= self.num_envs or not np.isfinite(gains).all() or np.any(gains < 0):
            raise ValueError("Invalid gain batch")
        full = np.repeat(gains[:1], self.num_envs, axis=0)
        full[:count] = gains
        values = torch.as_tensor(full, dtype=torch.float32, device=self.device)
        arm = self.arm
        arm.write_joint_stiffness_to_sim(values[:, :6], joint_ids=self.ids)
        arm.write_joint_damping_to_sim(values[:, 6:], joint_ids=self.ids)
        # Reset passive fingers and actuator state as well as the six driven axes.
        q = arm.data.default_joint_pos.torch.clone()
        qd = torch.zeros_like(q)
        q[:, self.ids] = torch.as_tensor(recording["q0"], dtype=q.dtype, device=self.device)
        qd[:, self.ids] = torch.as_tensor(recording["qd0"], dtype=q.dtype, device=self.device)
        arm.reset()
        arm.write_joint_state_to_sim(q, qd)
        arm.set_joint_position_target(q)
        arm.set_joint_velocity_target(torch.zeros_like(q))
        arm.set_joint_effort_target(torch.zeros_like(q))
        self.scene.write_data_to_sim()
        self.sim.forward()
        positions = np.zeros((count, len(recording["t"]), 6))
        velocities = np.zeros_like(positions)
        positions[:, 0], velocities[:, 0] = recording["q0"], recording["qd0"]
        commands = torch.as_tensor(recording["commands"], dtype=q.dtype, device=self.device)
        for step, command in enumerate(commands, 1):
            arm.set_joint_position_target(command.expand(self.num_envs, -1), joint_ids=self.ids)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.dt)
            if step % recording["decimation"] == 0:
                index = step // recording["decimation"]
                positions[:, index] = arm.data.joint_pos.torch[:count, self.ids].cpu().numpy()
                velocities[:, index] = arm.data.joint_vel.torch[:count, self.ids].cpu().numpy()
        return positions, velocities

    def metadata(self) -> dict:
        """Snapshot effective arm properties for a reproducible fit report."""
        return {name: getattr(self.arm.data, name).torch[0, self.ids].cpu().tolist()
                for name in ("joint_armature", "joint_friction_coeff", "joint_effort_limits")}
