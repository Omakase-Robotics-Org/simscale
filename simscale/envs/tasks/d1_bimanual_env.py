"""D1 base task environment: the shared base environment bound to :class:`D1Robot`.

Adds the coupled wrist limit to every action before it reaches the articulation.
"""
__all__ = ["D1BimanualEnv"]


import torch

from simscale.robot.binding import action_columns
from simscale.robot.d1 import wrist
from simscale.robot.d1.d1 import D1Robot, require_d1_asset

from .yam_bimanual_env import YamBimanualEnv


class D1BimanualEnv(YamBimanualEnv):
    """Base environment for D1 tasks."""

    ROBOT_CLS = D1Robot

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        spec = cfg.resolved_robot_spec()
        require_d1_asset(getattr(cfg.scene, spec.raw["asset"]["scene_entity"]).spawn.usd_path)
        super().__init__(cfg, render_mode, **kwargs)

    def step(self, actions):
        """Clamp each arm's joint-7 target to the limit at its joint-6 target, then step."""
        if isinstance(actions, torch.Tensor):
            actions = actions.to(self.device)
        else:
            actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        spec = self.robot.spec
        if wrist.enforced(spec):
            actions = actions.clone()
            for arm_slice, _ in action_columns(spec).values():
                q6 = actions[:, arm_slice.start + 5]
                q7 = actions[:, arm_slice.start + 6]
                actions[:, arm_slice.start + 6] = wrist.clamp_joint7(spec, q6, q7)
        return super().step(actions)
