"""MimicGen environment for the D1 coffee pour: subtask signals and object poses."""

from collections.abc import Sequence

import gymnasium as gym
import numpy as np
import torch

import isaaclab.utils.math as PoseUtils

from simscale.envs.mimic.yam_mimic_env import YamMimicEnv
from simscale.envs.tasks.d1_coffee_pour_manager import D1CoffeePourManager
from simscale.envs.tasks.yam_bimanual_env import make_mimic_env
from simscale.utils.coffee_pour_logic import quat_xyzw_to_matrix, tilt_deg

from .d1_coffee_pour_mimic_env_cfg import D1CoffeePourMimicEnvCfg

MIMIC_TASK_ID = "D1-CoffeePour-Mimic-v0"
SIGNALS = ("grasped", "over_cup", "pour_done")


def make_d1_coffee_pour_mimic_env(**kwargs):
    return make_mimic_env(MIMIC_TASK_ID, D1CoffeePourMimicEnvCfg, D1CoffeePourMimicEnv, **kwargs)


class D1CoffeePourMimicEnv(D1CoffeePourManager, YamMimicEnv):
    """Coffee pour with the Isaac Lab Mimic interface.

    ``YamMimicEnv`` supplies the robot half (end-effector poses and IK) through the
    spec's arm bindings; this class supplies latched, ordered subtask signals:
    grasped -> over_cup -> pour_done.
    """

    def __init__(self, cfg, **kwargs):
        signals = cfg.task_settings("mimic_signals", required=(
            "lift_clearance_m", "over_cup_radius_m", "pour_tilt_deg", "pour_end_tilt_deg"))
        self._signal_cfg = {k: float(v) for k, v in signals.items()}
        super().__init__(cfg, **kwargs)
        self._latched = {k: torch.zeros(self.num_envs, dtype=torch.bool, device=self.device) for k in SIGNALS}
        self._poured = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._server_z0 = torch.full((self.num_envs,), float("nan"), device=self.device)

    def _reset_task_progress(self, env_ids) -> None:
        super()._reset_task_progress(env_ids)
        if hasattr(self, "_latched"):
            rows = slice(None) if env_ids is None else env_ids
            for flags in self._latched.values():
                flags[rows] = False
            self._poured[rows] = False
            self._server_z0[rows] = float("nan")

    def get_subtask_term_signals(self) -> dict[str, torch.Tensor]:
        s = self._signal_cfg
        server = self._local_pose("server")
        cup = self._local_pose("cup")
        z = torch.as_tensor(server[:, 2], device=self.device, dtype=torch.float32)
        fresh = torch.isnan(self._server_z0)
        self._server_z0[fresh] = z[fresh]

        R = quat_xyzw_to_matrix(server[:, 3:7])
        tilt = torch.as_tensor(tilt_deg(R), device=self.device, dtype=torch.float32)
        lip = server[:, :3] + np.einsum("nij,j->ni", R, self.judge.spout)
        lip_xy = torch.as_tensor(np.linalg.norm(lip[:, :2] - cup[:, :2], axis=1), device=self.device)

        grasping = self.robot.arms["right_arm"].is_grasping("server")
        lifted = (z - self._server_z0) > s["lift_clearance_m"]

        self._latched["grasped"] |= grasping
        self._latched["over_cup"] |= self._latched["grasped"] & grasping & lifted & (lip_xy <= s["over_cup_radius_m"])
        self._poured |= self._latched["over_cup"] & (tilt > s["pour_tilt_deg"])
        self._latched["pour_done"] |= self._poured & (tilt < s["pour_end_tilt_deg"])
        return {k: v.clone() for k, v in self._latched.items()}

    def get_object_poses(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        rows = slice(None) if env_ids is None else env_ids
        poses = {}
        for name in ("server", "cup"):
            obj = self.scene[name]
            poses[name] = PoseUtils.make_pose(obj.data.root_pos_w.torch[rows],
                                              PoseUtils.matrix_from_quat(obj.data.root_quat_w.torch[rows]))
        origins = self.scene.env_origins[rows]
        eye = torch.eye(3, device=self.device).expand(origins.shape[0], 3, 3)
        poses["fixed_ref"] = PoseUtils.make_pose(origins, eye)
        return poses


gym.register(
    id=MIMIC_TASK_ID,
    entry_point=make_d1_coffee_pour_mimic_env,
    disable_env_checker=True,
)
