"""D1CoffeePour task environment: lift the server by its handle, pour into the cup, set it down.

Stages are judged by :class:`simscale.utils.coffee_pour_logic.CoffeePourJudge` from
ground-truth poses every control step.
"""
__all__ = ["D1CoffeePourManager", "make_d1_coffee_pour_env"]


from typing import Any, Dict

import gymnasium as gym
import numpy as np
import torch

from simscale.robot.binding import action_columns
from simscale.robot.d1.gripper import joint_to_closedness
from simscale.utils.coffee_pour_logic import STAGES, CoffeePourJudge
from simscale.utils.grasp import build_grasp_assists

from .d1_bimanual_env import D1BimanualEnv
from .d1_coffee_pour_manager_cfg import TASK_NAME, D1CoffeePourManagerEnvCfg, cup_geometry
from .yam_bimanual_env import make_task_env

_POUR_ARM = "right_arm"


def make_d1_coffee_pour_env(**kwargs):
    """Create ``D1-CoffeePour-v0`` through the shared task factory."""
    kwargs.setdefault("env_name", TASK_NAME)
    return make_task_env(D1CoffeePourManagerEnvCfg, D1CoffeePourManager, **kwargs)


class D1CoffeePourManager(D1BimanualEnv):
    """Right-arm pour with the left arm idle."""

    def __init__(self, cfg: D1CoffeePourManagerEnvCfg, render_mode: str | None = None, **kwargs):
        for key in ("server_pose", "cup_pose", "cups", "server_spawn_clearance_m"):
            kwargs.pop(key, None)
        cup_kind = kwargs.pop("cup_kind", "kraft")
        kwargs.pop("is_evaluation_mode", None)
        super().__init__(cfg, render_mode, **kwargs)

        landmarks = getattr(cfg, "_server_landmarks", None)
        if landmarks is None:
            raise RuntimeError("D1-CoffeePour needs the server asset (--asset server=<dir> with landmarks.json)")
        rules = cfg.task_settings("success")
        self.judge = CoffeePourJudge(self.num_envs, landmarks, cup_geometry(cup_kind), rules, self.step_dt)
        self._closure_threshold = float(rules["closure_threshold"])
        side = self.robot.spec.arm_side(_POUR_ARM)
        arm = self.scene[self.robot.spec.arm_articulation(_POUR_ARM)]
        self._pad_body_ids = [arm.body_names.index(f"{side}_ee_jaw_r_pad"),
                              arm.body_names.index(f"{side}_ee_jaw_l_pad")]
        self._gripper_column = action_columns(self.robot.spec)[_POUR_ARM][1]
        self.grasp_assists = build_grasp_assists(self, cfg.grasp_assist)
        self._stage_flags = {k: torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                             for k in (*STAGES, "cup_ok", "success")}

    # ---- judge inputs -------------------------------------------------
    def _local_pose(self, name: str) -> np.ndarray:
        asset = self.scene[name]
        pose = asset.data.root_pose_w.torch.clone()
        pose[:, :3] -= self.scene.env_origins
        return pose.cpu().numpy()

    def _pad_state(self):
        spec = self.robot.spec
        arm = self.scene[spec.arm_articulation(_POUR_ARM)]
        pads = arm.data.body_link_pose_w.torch[:, self._pad_body_ids, :3] - self.scene.env_origins[:, None, :]
        pads = pads.cpu().numpy()
        mid = pads.mean(axis=1)
        gap = np.linalg.norm(pads[:, 0] - pads[:, 1], axis=1)
        gripper = self.robot.arms[_POUR_ARM].end_effector
        env_ids = torch.arange(self.num_envs, device=self.device)
        if gripper.has_contact_sensors:
            forces = torch.stack([f.contact_force("server", env_ids) for f in gripper.fingers], dim=1)
            forces = forces.cpu().numpy()
        else:
            forces = np.zeros((self.num_envs, 2))
        return mid, gap, forces

    def _jaw_closedness(self) -> np.ndarray:
        command = self.action_manager.action[:, self._gripper_column].cpu().numpy()
        return joint_to_closedness(self.robot.spec, self.robot.spec.arm_side(_POUR_ARM), command)

    # ---- task progress ------------------------------------------------
    def _reset_task_progress(self, env_ids: torch.Tensor) -> None:
        rows = torch.as_tensor(env_ids, device="cpu").reshape(-1).numpy() if env_ids is not None \
            else np.arange(self.num_envs)
        if hasattr(self, "judge"):
            self.judge.reset(rows)
        if hasattr(self, "_stage_flags"):
            for flags in self._stage_flags.values():
                flags[torch.as_tensor(rows, device=self.device)] = False
        for assist in getattr(self, "grasp_assists", {}).values():
            assist.reset(env_ids if env_ids is not None else torch.arange(self.num_envs, device=self.device))

    def update_stage_success(self) -> None:
        mid, gap, forces = self._pad_state()
        closedness = self._jaw_closedness()
        self.judge.sample(self._local_pose("server"), self._local_pose("cup"), mid, gap, forces, closedness)
        for key, value in self.judge.stages().items():
            if key in self._stage_flags:
                self._stage_flags[key] = torch.as_tensor(value, device=self.device)
        grasping = self.robot.arms[_POUR_ARM].is_grasping("server")
        jaw_open = torch.as_tensor(closedness < self._closure_threshold, device=self.device)
        for assist in self.grasp_assists.values():
            assist.update(engage=grasping & ~jaw_open, disable=jaw_open)

    def get_task_success(self) -> torch.Tensor:
        return self._stage_flags["success"].clone()

    def get_current_task_info(self) -> Dict[str, Any]:
        server, cup = self._local_pose("server")[0], self._local_pose("cup")[0]
        return {
            "server_pose": server.tolist(),
            "cup_pose": cup.tolist(),
            "total_objs": 2,
            "episode_count": self._episode_count,
            "intermediate_success": {k: bool(v[0]) for k, v in self._stage_flags.items()},
        }

    def step(self, actions):
        pre_step_success = self.get_task_success()
        obs, reward, terminated, truncated, info = super().step(actions)
        if hasattr(self, "reset_buf") and torch.any(self.reset_buf):
            self.reset_success_check(self.reset_buf.nonzero(as_tuple=False).squeeze(-1))
        self.update_stage_success()
        current = self.get_task_success()
        done = terminated | truncated
        info["success"] = torch.where(terminated, pre_step_success, current)
        info["q_score"] = torch.where(done, pre_step_success.float(), current.float())
        for key, flags in self._stage_flags.items():
            info[f"stage_{key}"] = flags
        return obs, reward, terminated, truncated, info

    def reset(self, warm_up=True, seed=None, env_ids=None, options=None):
        self.reset_success_check(env_ids)
        return super().reset(warm_up=warm_up, seed=seed, env_ids=env_ids, options=options)


gym.register(
    id=TASK_NAME,
    entry_point="simscale.envs.tasks.d1_coffee_pour_manager:make_d1_coffee_pour_env",
)
