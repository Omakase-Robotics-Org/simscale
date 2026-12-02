"""Evaluate one asset selection with a vectorized SimScale task and policy."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import random
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from simscale.envs.launcher import add_simulation_args, launch_app
from simscale.rendering.settings import add_camera_resolution_args


def _asset(value: str) -> tuple[str, str]:
    role, separator, path = value.partition("=")
    if not separator or not role or not path:
        raise argparse.ArgumentTypeError("Use ROLE=INSTANCE_DIRECTORY")
    directory = Path(path).expanduser().resolve()
    if not directory.is_dir():
        raise argparse.ArgumentTypeError(f"Asset instance does not exist: {directory}")
    return role, str(directory)


def _factory(specification: str):
    module_name, separator, name = specification.partition(":")
    if not separator or not module_name or not name:
        raise ValueError("--policy must be MODULE:FACTORY, e.g. my_policy:create_policy")
    module = importlib.import_module(module_name)
    factory = getattr(module, name)
    if not callable(factory):
        raise TypeError(f"{specification} is not callable")
    return factory


def main() -> int:
    """Run one asset selection and save its per-asset evaluation result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, help="Registered SimScale task ID")
    parser.add_argument("--asset", action="append", type=_asset, required=True,
                        help="ROLE=INSTANCE_DIRECTORY; repeat for every task object")
    parser.add_argument("--policy", required=True, help="Import path MODULE:FACTORY")
    parser.add_argument("--policy-config", type=Path, help="JSON passed to the policy factory")
    parser.add_argument("--task-description", help="Text instruction passed to every policy observation")
    parser.add_argument("--task-overrides", type=Path, help="JSON merged over task evaluation settings")
    parser.add_argument("--output", type=Path, required=True, help="Result JSON path")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--num-envs", type=int, default=50)
    parser.add_argument("--timeout-steps", type=int, default=540,
                        help="Control steps per episode; 540 is 18 s at 30 Hz")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--observations", default="rgb,proprioception",
                        help="Comma-separated observation modalities")
    parser.add_argument("--record-video-dir", type=Path,
                        help="Save every completed episode as a separate MP4 here")
    parser.add_argument("--video-camera", default="top_camera_rgb",
                        help="Observation key to record when --record-video-dir is set")
    parser.add_argument("--enable-domain-randomization", action="store_true")
    parser.add_argument("--hdris-path")
    parser.add_argument("--materials-path")
    parser.add_argument("--use-unseen-materials", action="store_true")
    add_camera_resolution_args(parser)
    add_simulation_args(parser)
    args = parser.parse_args()
    if min(args.episodes, args.num_envs, args.timeout_steps) <= 0:
        parser.error("--episodes, --num-envs and --timeout-steps must be positive")
    assets = dict(args.asset)
    if len(assets) != len(args.asset):
        parser.error("Pass each asset role exactly once")
    modalities = [part.strip() for part in args.observations.split(",")]
    if not modalities or any(not part for part in modalities):
        parser.error("--observations requires one or more modalities")
    if args.record_video_dir and "rgb" not in modalities:
        parser.error("--record-video-dir requires rgb observations")
    args.enable_cameras |= any(m in {"rgb", "depth", "background_mask"} for m in modalities)
    if args.output.exists():
        raise FileExistsError(f"Result already exists: {args.output}")

    from simscale.configs import resolve_device

    args.device = resolve_device(args.task, "evaluation", args.device)
    policy_config = json.loads(args.policy_config.read_text()) if args.policy_config else {}
    task_overrides = json.loads(args.task_overrides.read_text()) if args.task_overrides else {}
    if not isinstance(policy_config, dict) or not isinstance(task_overrides, dict):
        raise TypeError("Policy config and task overrides must be JSON objects")
    session = launch_app(args)
    try:
        import numpy as np
        import torch

        from simscale.evaluation.protocol import episode_targets, evaluate
        from simscale.evaluation.observations import downsample_policy_rgb
        from simscale.utils.task_creation import create_task_environment

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        env = create_task_environment(
            task_name=args.task,
            assets_instance_paths=assets,
            mode="evaluation",
            num_envs=args.num_envs,
            device=args.device,
            timeout_steps=args.timeout_steps,
            observation_modalities=modalities,
            enable_camera_rendering=args.enable_cameras,
            camera_width=args.camera_width,
            camera_height=args.camera_height,
            image_downsample_factor=args.image_downsample_factor,
            enable_domain_randomization=args.enable_domain_randomization,
            hdris_path=args.hdris_path,
            materials_path=args.materials_path,
            use_unseen_materials=args.use_unseen_materials,
            config_overrides=task_overrides,
            seed=args.seed,
        )
        policy = None
        recorder = None
        try:
            policy = _factory(args.policy)(env=env, assets=assets, config=policy_config)
            act = policy.act if hasattr(policy, "act") else policy
            if not callable(act):
                raise TypeError("Policy factory must return a callable or an object with act(observations)")
            if args.record_video_dir:
                from simscale.evaluation.video import EpisodeVideoRecorder

                recorder = EpisodeVideoRecorder(
                    args.record_video_dir, environments=args.num_envs,
                    fps=round(1 / env.step_dt), camera=args.video_camera,
                    max_episodes_per_slot=episode_targets(args.episodes, args.num_envs),
                )

            def act_and_record(observations):
                observations = downsample_policy_rgb(
                    observations, int(env.cfg._image_downsample_factor))
                if recorder is not None:
                    recorder.record(observations)
                if args.task_description is not None:
                    observations = {**observations, "task_description": args.task_description}
                with torch.no_grad():
                    return act(observations)

            def finished(episode):
                if recorder is not None:
                    recorder.finish(
                        episode.environment, episode.local_index,
                        success=episode.success, q_score=episode.q_score,
                    )
                print(f"[evaluation] slot={episode.environment} episode={episode.local_index} "
                      f"success={int(episode.success)} steps={episode.action_calls}", flush=True)

            def reset_slot(slot):
                if hasattr(policy, "on_episode_end"):
                    policy.on_episode_end(slot)

            started = time.monotonic()
            result = evaluate(env, act_and_record, episodes=args.episodes,
                              parallel_environments=args.num_envs,
                              seed=args.seed, episode_finished=finished,
                              episode_reset=reset_slot)
            elapsed = time.monotonic() - started
            model_path = policy_config.get("model_path", policy_config.get("checkpoint"))
            if model_path is not None and not isinstance(model_path, str):
                raise TypeError("model_path or checkpoint in policy config must be a string")
            n_action_steps = int(getattr(policy, "n_action_steps",
                                         policy_config.get("n_action_steps", 1)))
            result.save(
                args.output, assets_instance_paths=assets, model_path=model_path,
                timeout_steps=args.timeout_steps, n_action_steps=n_action_steps,
            )
            print(f"[evaluation] {len(result.episodes)} episodes; success={result.success_rate:.3f}; "
                  f"elapsed={elapsed:.1f}s; output={args.output}", flush=True)
        finally:
            if recorder is not None:
                recorder.close()
            if policy is not None and hasattr(policy, "close"):
                policy.close()
            env.close()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
