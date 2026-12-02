"""Prepare YAM observations and execute predicted action chunks per environment."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import importlib
from typing import Any, Mapping

import torch

_STATE_KEYS = (
    "left_arm_joint_pos", "left_gripper_state",
    "right_arm_joint_pos", "right_gripper_state",
)
_ACTION_KEYS = ("left_arm", "left_gripper", "right_arm", "right_gripper")
_ACTION_WIDTHS = (6, 1, 6, 1)
_ACTION_DIM = sum(_ACTION_WIDTHS)  # Same public layout as YamActionLayout.DIM.


@dataclass(frozen=True)
class YamPolicyInputs:
    """A batch of camera images and measured YAM joints for selected env slots.

    ``images`` retains the evaluator's uint8 NHWC camera names. ``state`` is
    [batch, 14] in YAM action order, with the two measured finger positions.
    ``slots`` identifies the original vector-environment rows in this batch.
    ``task_description`` is one instruction shared by the selected environments.
    """

    images: dict[str, torch.Tensor]
    state: torch.Tensor
    slots: tuple[int, ...]
    task_description: str | None = None
    image_history: dict[str, torch.Tensor] | None = None
    state_history: torch.Tensor | None = None

    @classmethod
    def from_observations(
        cls, observations: Mapping[str, Any], slots: tuple[int, ...] | None = None,
    ) -> YamPolicyInputs:
        """Select camera images and measured joints from the requested slots."""
        policy = observations["policy"]
        task_description = observations.get("task_description")
        if task_description is not None and not isinstance(task_description, str):
            raise TypeError("task_description must be a string")
        state = torch.cat(tuple(policy[key] for key in _STATE_KEYS), dim=-1)
        if state.ndim != 2 or state.shape[1] != _ACTION_DIM:
            raise ValueError(f"YAM state must be [batch, 14], got {tuple(state.shape)}")
        if slots is None:
            return cls(
                images={name: value for name, value in policy.items()
                        if name.endswith("_camera_rgb")},
                state=state, slots=tuple(range(state.shape[0])),
                task_description=task_description,
            )
        if not slots or min(slots) < 0 or max(slots) >= state.shape[0]:
            raise ValueError(f"Invalid environment slots {slots} for batch {state.shape[0]}")
        indices = torch.tensor(slots, device=state.device)
        images = {
            name: value.index_select(0, indices.to(value.device))
            for name, value in policy.items() if name.endswith("_camera_rgb")
        }
        return cls(images=images, state=state.index_select(0, indices), slots=slots,
                   task_description=task_description)


def _action_chunks(output: Any, *, batch: int, device: torch.device) -> torch.Tensor:
    """Accept [batch, horizon, 14] or the four named YAM action components."""
    if isinstance(output, Mapping):
        components = []
        for name, width in zip(_ACTION_KEYS, _ACTION_WIDTHS):
            key = name if name in output else f"action.{name}"
            if key not in output:
                raise ValueError(f"Missing predicted action component {name}")
            part = torch.as_tensor(output[key], dtype=torch.float32, device=device)
            if part.ndim == 2:
                part = part.unsqueeze(1)
            if part.ndim != 3 or part.shape[0] != batch or part.shape[2] != width:
                raise ValueError(f"{key} must have shape [{batch}, horizon, {width}]")
            components.append(part)
        if len({part.shape[1] for part in components}) != 1:
            raise ValueError("Predicted action components have different horizons")
        chunks = torch.cat(components, dim=-1)
    else:
        chunks = torch.as_tensor(output, dtype=torch.float32, device=device)
        if chunks.ndim == 2:
            chunks = chunks.unsqueeze(1)
    if chunks.ndim != 3 or chunks.shape[0] != batch or chunks.shape[2] != _ACTION_DIM:
        raise ValueError(f"Predicted actions must have shape [{batch}, horizon, 14]")
    return chunks


class YamActionChunkPolicy:
    """Execute model-predicted YAM action chunks independently in each env.

    ``model.predict(inputs)`` receives only slots needing a fresh prediction.
    It returns absolute joint targets as [batch, horizon, 14] or a mapping of
    left_arm, left_gripper, right_arm, and right_gripper chunks. A single-step
    policy may return [batch, 14] with ``n_action_steps=1``. The evaluator calls
    ``on_episode_end(slot)`` after each auto-reset, clearing only that slot.
    """

    def __init__(
        self, model: Any, *, num_envs: int, device: str | torch.device,
        n_action_steps: int = 1, warmup_steps: int = 0,
        image_history_offsets: tuple[int, ...] = (0,),
        state_history_offsets: tuple[int, ...] = (0,),
    ) -> None:
        """Configure per-slot action chunks and observation history.

        Args:
            model: Object with ``predict(YamPolicyInputs)``.
            num_envs: Positive number of parallel environment slots.
            device: Device for returned action tensors.
            n_action_steps: Positive number of predicted actions to execute before
                requesting another chunk; the model horizon must cover this count.
            warmup_steps: Nonnegative steps to hold measured joint positions at
                the start of each episode.
            image_history_offsets: Frame offsets for image history.
            state_history_offsets: Frame offsets for joint-state history.

        Both offset sequences must be nonempty, strictly increasing sequences of
        nonpositive integers ending in 0. Missing past frames use the earliest
        available observation.
        """
        if num_envs <= 0 or n_action_steps <= 0 or warmup_steps < 0:
            raise ValueError("num_envs and n_action_steps must be positive; warmup_steps cannot be negative")
        if not callable(getattr(model, "predict", None)):
            raise TypeError("Model must provide predict(YamPolicyInputs)")
        for name, offsets in (("image_history_offsets", image_history_offsets),
                              ("state_history_offsets", state_history_offsets)):
            if (not offsets or offsets[-1] != 0
                    or any(type(value) is not int or value > 0 for value in offsets)
                    or any(a >= b for a, b in zip(offsets, offsets[1:]))):
                raise ValueError(f"{name} must be increasing non-positive integers ending in zero")
        self.model = model
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.n_action_steps = n_action_steps
        self.warmup_steps = warmup_steps
        self.image_history_offsets = image_history_offsets
        self.state_history_offsets = state_history_offsets
        self._history: deque[YamPolicyInputs] = deque(
            maxlen=max(1 - image_history_offsets[0], 1 - state_history_offsets[0]))
        self._reset_slots: set[int] = set()
        self._cursor = [n_action_steps] * num_envs
        self._warmup = [warmup_steps] * num_envs
        self._chunks: torch.Tensor | None = None

    @torch.no_grad()
    def act(self, observations: Mapping[str, Any]) -> torch.Tensor:
        """Predict new chunks as needed and return one action per environment."""
        inputs = YamPolicyInputs.from_observations(observations)
        if inputs.state.shape[0] != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} environments, got {inputs.state.shape[0]}")
        if self._reset_slots:
            for previous in self._history:
                for slot in self._reset_slots:
                    previous.state[slot] = inputs.state[slot]
                    for name, image in inputs.images.items():
                        previous.images[name][slot] = image[slot]
            self._reset_slots.clear()
        if self._history.maxlen > 1:
            self._history.append(YamPolicyInputs(
                images={name: image.clone() for name, image in inputs.images.items()},
                state=inputs.state.clone(), slots=inputs.slots,
                task_description=inputs.task_description,
            ))
        else:
            self._history.append(inputs)
        needs = tuple(i for i in range(self.num_envs)
                      if not self._warmup[i] and self._cursor[i] == self.n_action_steps)
        if needs:
            indices = torch.tensor(needs, device=inputs.state.device)

            def frame(offset: int) -> YamPolicyInputs:
                return self._history[max(0, len(self._history) - 1 + offset)]

            selected = YamPolicyInputs.from_observations(observations, needs)
            selected = YamPolicyInputs(
                images=selected.images, state=selected.state, slots=needs,
                task_description=selected.task_description,
                image_history={
                    name: torch.stack([
                        frame(offset).images[name].index_select(0, indices.to(image.device))
                        for offset in self.image_history_offsets
                    ], dim=1)
                    for name, image in selected.images.items()
                },
                state_history=torch.stack([
                    frame(offset).state.index_select(0, indices)
                    for offset in self.state_history_offsets
                ], dim=1),
            )
            predicted = _action_chunks(
                self.model.predict(selected),
                batch=len(needs), device=self.device,
            )
            if predicted.shape[1] < self.n_action_steps:
                raise ValueError(
                    f"Model horizon {predicted.shape[1]} is shorter than n_action_steps={self.n_action_steps}"
                )
            if self._chunks is None:
                self._chunks = torch.empty(
                    (self.num_envs, self.n_action_steps, _ACTION_DIM),
                    device=self.device, dtype=torch.float32,
                )
            self._chunks[list(needs)] = predicted[:, :self.n_action_steps]
            for slot in needs:
                self._cursor[slot] = 0

        actions = inputs.state.to(device=self.device, dtype=torch.float32).clone()
        active = [i for i in range(self.num_envs) if not self._warmup[i]]
        if active:
            assert self._chunks is not None
            row = torch.tensor(active, device=self.device)
            position = torch.tensor([self._cursor[i] for i in active], device=self.device)
            actions[row] = self._chunks[row, position]
            for slot in active:
                self._cursor[slot] += 1
        for slot in range(self.num_envs):
            if self._warmup[slot]:
                self._warmup[slot] -= 1
        return actions

    def on_episode_end(self, slot: int) -> None:
        """Clear one slot's action chunk and mark its history for reset."""
        if not 0 <= slot < self.num_envs:
            raise ValueError(f"Invalid environment slot {slot}")
        self._cursor[slot] = self.n_action_steps
        self._warmup[slot] = self.warmup_steps
        self._reset_slots.add(slot)
        if hasattr(self.model, "on_episode_end"):
            self.model.on_episode_end(slot)

    def diagnostics(self) -> dict[str, int | float]:
        """Return model diagnostics together with action execution settings."""
        model_diagnostics = self.model.diagnostics() if hasattr(self.model, "diagnostics") else {}
        return {**model_diagnostics, "n_action_steps": self.n_action_steps,
                "warmup_steps": self.warmup_steps}

    def close(self) -> None:
        """Release the wrapped model if it provides a close method."""
        if hasattr(self.model, "close"):
            self.model.close()


def create_policy(*, env: Any, assets: Mapping[str, str], config: Mapping[str, Any]) -> YamActionChunkPolicy:
    """Create a YAM policy wrapper from a model class named in the config.

    ``config['model']`` is ``MODULE:CLASS``. The class is constructed with the
    full config mapping and must expose ``predict(YamPolicyInputs)``.
    """
    specification = config.get("model")
    if not isinstance(specification, str) or specification.count(":") != 1:
        raise ValueError("Policy config needs model=MODULE:CLASS")
    module_name, class_name = specification.split(":")
    if not module_name or not class_name:
        raise ValueError("Policy config needs model=MODULE:CLASS")
    model_class = getattr(importlib.import_module(module_name), class_name)
    model = model_class(config)
    return YamActionChunkPolicy(
        model, num_envs=env.num_envs, device=env.device,
        n_action_steps=int(config.get("n_action_steps", 1)),
        warmup_steps=int(config.get("warmup_steps", 0)),
        image_history_offsets=tuple(config.get("image_history_offsets", (0,))),
        state_history_offsets=tuple(config.get("state_history_offsets", (0,))),
    )
