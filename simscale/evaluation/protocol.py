"""Run vectorized policy evaluation for SimScale tasks.

An adapter supplies an environment and a callable policy. The environment uses
Gymnasium's reset/step contract and automatically resets finished vector slots,
as Isaac Lab's manager environments do. Policy implementations remain outside
this module and receive the observations emitted by their adapter.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np


class Policy(Protocol):
    """Map a batch of environment observations to a batch of actions."""

    def __call__(self, observations: Any) -> Any: ...


@dataclass(frozen=True)
class Episode:
    """Outcome and action count for one completed vector-environment episode."""

    environment: int
    local_index: int
    success: bool
    q_score: float | None
    action_calls: int


@dataclass(frozen=True)
class Evaluation:
    """Results collected across all assigned parallel environment slots."""

    seed: int | None
    requested_episodes: int
    parallel_environments: int
    episodes: tuple[Episode, ...]

    @property
    def success_rate(self) -> float:
        """Fraction of counted episodes that met the task success condition."""
        return sum(item.success for item in self.episodes) / len(self.episodes)

    @property
    def mean_q_score(self) -> float | None:
        """Mean Q score over episodes that reported one, if any."""
        scores = [item.q_score for item in self.episodes if item.q_score is not None]
        return float(np.mean(scores)) if scores else None

    def save(
        self, path: str | Path, *, assets_instance_paths: dict[str, str],
        model_path: str | None, timeout_steps: int, n_action_steps: int,
    ) -> None:
        """Write the per-asset rollout result without replacing an existing file."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(destination)
        payload = {
            "success_rate": self.success_rate,
            "q_score": self.mean_q_score,
            "model_path": model_path,
            "assets_instance_paths": assets_instance_paths,
            "timeout_steps": timeout_steps,
            "n_action_steps": n_action_steps,
            "n_episodes": len(self.episodes),
        }
        destination.write_text(json.dumps(payload, indent=2) + "\n")


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize success and Q scores across asset selections."""
    if not results:
        raise ValueError("No evaluation results to summarize")
    first = results[0]
    shared = ("model_path", "timeout_steps", "n_action_steps")
    if any(any(result[key] != first[key] for key in shared) for result in results):
        raise ValueError("Per-asset results have different model or rollout settings")
    n_total = sum(result["n_episodes"] for result in results)
    if n_total <= 0:
        raise ValueError("Evaluation results contain no episodes")
    scores = [result["q_score"] for result in results if result["q_score"] is not None]
    return {
        "n_total_episodes": n_total,
        "global_success_rate": sum(result["success_rate"] * result["n_episodes"]
                                   for result in results) / n_total,
        "global_q_score": float(np.mean(scores)) if scores else None,
        "model_path": first["model_path"],
        "timeout_steps": first["timeout_steps"],
        "n_action_steps": first["n_action_steps"],
        "results": [
            {key: result[key] for key in (
                "timestamp", "assets_instance_paths", "success_rate", "q_score", "n_episodes")}
            for result in results
        ],
    }


def _array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _slot(value: Any, index: int, count: int) -> np.ndarray:
    """Select one vector slot from scalar, [N, ...], or [T, N, ...] info."""
    array = _array(value)
    if array.ndim == 0:
        return array
    if array.shape[0] == count:
        return array[index]
    if array.ndim > 1 and array.shape[1] == count:
        return array[:, index]
    if count == 1:
        return array
    raise ValueError(f"Cannot select slot {index}/{count} from shape {array.shape}")


def _flag(value: Any, index: int, count: int) -> bool:
    if value is None:
        return False
    return bool(np.any(_slot(value, index, count)))


def _score(value: Any, index: int, count: int) -> float | None:
    if value is None:
        return None
    selected = _slot(value, index, count)
    return float(np.max(selected)) if selected.size else None


def episode_targets(episodes: int, parallel_environments: int) -> tuple[int, ...]:
    """Divide episodes evenly across vector slots, assigning remainders by slot index."""
    if episodes <= 0 or parallel_environments <= 0:
        raise ValueError("episodes and parallel_environments must be positive")
    per_slot, remainder = divmod(episodes, parallel_environments)
    return tuple(per_slot + (index < remainder) for index in range(parallel_environments))


def evaluate(
    environment: Any,
    policy: Policy,
    *,
    episodes: int,
    parallel_environments: int,
    seed: int | None = None,
    prepare_actions: Callable[[Any, np.ndarray], Any] | None = None,
    episode_finished: Callable[[Episode], None] | None = None,
    episode_reset: Callable[[int], None] | None = None,
) -> Evaluation:
    """Collect each vector slot's assigned share of the requested episodes.

    ``prepare_actions`` receives the raw policy output and the local episode
    count for each slot. ``episode_finished`` receives counted episodes, while
    ``episode_reset`` runs for every completed slot so policies can clear
    episode-specific state. Vector slots continue stepping after meeting their
    quota; their additional episodes are excluded from the result.
    """
    targets = episode_targets(episodes, parallel_environments)
    observations, _ = environment.reset(seed=seed)
    local_counts = np.zeros(parallel_environments, dtype=np.int64)
    call_counts = np.zeros(parallel_environments, dtype=np.int64)
    completed: list[Episode] = []

    while len(completed) < episodes:
        actions = policy(observations)
        if prepare_actions is not None:
            actions = prepare_actions(actions, local_counts.copy())
        observations, _, terminated, truncated, info = environment.step(actions)
        call_counts += 1
        done = np.logical_or(_array(terminated), _array(truncated)).reshape(-1)
        if done.size != parallel_environments:
            raise ValueError(f"Expected {parallel_environments} done flags, got {done.shape}")
        for index in np.flatnonzero(done):
            local_counts[index] += 1
            if local_counts[index] <= targets[index]:
                episode = Episode(
                    environment=int(index),
                    local_index=int(local_counts[index]),
                    success=_flag(info.get("success"), int(index), parallel_environments),
                    q_score=_score(info.get("q_score"), int(index), parallel_environments),
                    action_calls=int(call_counts[index]),
                )
                completed.append(episode)
                if episode_finished is not None:
                    episode_finished(episode)
            call_counts[index] = 0
            if episode_reset is not None:
                episode_reset(int(index))
    return Evaluation(seed, episodes, parallel_environments, tuple(completed))
