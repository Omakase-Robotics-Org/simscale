"""Evaluate a policy across task object selections in GPU batches.

Each GPU runs one worker process at a time. Every worker evaluates 50 (or the
requested number of) simulator environments together; no per-episode process
or per-episode model call is launched.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from simscale.configs import get_task_config
from simscale.evaluation.assets import discover_asset_selections, task_roles
from simscale.evaluation.protocol import summarize_results
from simscale.robot.spec import get_robot


def _asset_category(value: str) -> tuple[str, str]:
    role, separator, category = value.partition("=")
    if not separator or not role or not category:
        raise argparse.ArgumentTypeError("Use TASK_OBJECT=CATEGORY")
    return role, category


def _module_source_hash(specification: str | None) -> str | None:
    """Hash an importable policy module without importing the model."""
    if not isinstance(specification, str) or not specification:
        return None
    module_name = specification.partition(":")[0]
    relative = Path(*module_name.split("."))
    for entry in sys.path:
        root = Path(entry or os.curdir)
        for source in (root / relative.with_suffix(".py"), root / relative / "__init__.py"):
            if source.is_file():
                return sha256(source.read_bytes()).hexdigest()
    return None


def _run_signature(args, assets: dict[str, str], policy_config: dict, task_overrides: dict) -> str:
    """Identify the policy and rollout settings used for one asset selection."""
    excluded = {
        "asset_category", "assets_root", "devices", "dry_run", "output_root",
        "pairing", "policy_config", "resume", "task_overrides",
    }
    settings = {key: value for key, value in vars(args).items() if key not in excluded}
    settings["assets"] = {
        role: str(Path(path).expanduser().resolve()) for role, path in assets.items()
    }
    settings["policy_config_contents"] = policy_config
    settings["task_overrides_contents"] = task_overrides
    settings["policy_module_source"] = _module_source_hash(args.policy)
    settings["model_module_source"] = _module_source_hash(policy_config.get("model"))
    task_config = get_task_config(args.task, "evaluation", task_overrides)
    settings["task_config"] = task_config
    settings["robot_config"] = get_robot("yam", overrides=task_config.get("robot")).raw
    encoded = json.dumps(settings, sort_keys=True, separators=(",", ":"), default=str)
    return sha256(encoded.encode()).hexdigest()


def _prepare_video_directory(directory: Path, *, resume: bool) -> None:
    """Keep recordings from an incomplete pair when starting its evaluation again."""
    if not directory.is_dir() or not any(directory.iterdir()):
        return
    if not resume:
        raise FileExistsError(
            f"Recordings already exist in {directory}; pass --resume or choose a new output root"
        )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive = directory.with_name(f"videos_interrupted_{timestamp}")
    suffix = 1
    while archive.exists():
        archive = directory.with_name(f"videos_interrupted_{timestamp}_{suffix}")
        suffix += 1
    directory.rename(archive)
    print(f"Saved incomplete recordings in {archive}")


def main() -> int:
    """Distribute asset selections across devices and write the rollout summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--assets-root", type=Path,
                        help="Objects root (default: ./objects)")
    parser.add_argument("--asset-category", action="append", type=_asset_category,
                        metavar="TASK_OBJECT=CATEGORY",
                        help="Category folder for a task object; repeat for every object to override task YAML categories")
    parser.add_argument("--pairing", choices=["by-index", "cartesian"], default="by-index")
    parser.add_argument("--policy", required=True, help="Python MODULE:FACTORY")
    parser.add_argument("--policy-config", type=Path)
    parser.add_argument("--task-description", help="Text instruction passed to every policy observation")
    parser.add_argument("--task-overrides", type=Path)
    parser.add_argument("--output-root", type=Path,
                        help="Generated output (default: ./results/<task>)")
    parser.add_argument("--devices", default="0", help="Comma-separated GPU IDs, e.g. 0,1,2; or cpu")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--num-envs", type=int, default=50)
    parser.add_argument("--timeout-steps", type=int, default=540)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--observations", default="rgb,proprioception")
    parser.add_argument("--camera-width", type=int)
    parser.add_argument("--camera-height", type=int)
    parser.add_argument("--image-downsample-factor", type=int)
    parser.add_argument("--enable-domain-randomization", action="store_true")
    parser.add_argument("--hdris-path")
    parser.add_argument("--materials-path")
    parser.add_argument("--use-unseen-materials", action="store_true")
    parser.add_argument("--record-video", action="store_true",
                        help="Record every completed episode in every parallel environment")
    parser.add_argument("--headless", action="store_true",
                        help="Run without a visible Kit viewport; faster for unattended evaluation")
    parser.add_argument("--video-camera", default="top_camera_rgb",
                        help="RGB observation key to record")
    parser.add_argument("--resume", action="store_true",
                        help="Skip matching complete results; restart interrupted pairs and keep their videos")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    task_name = args.task.rsplit("-v", 1)[0]
    args.assets_root = args.assets_root or Path("objects")
    args.output_root = args.output_root or Path("results") / task_name
    roles = dict(args.asset_category) if args.asset_category else task_roles(args.task)
    if args.asset_category and len(roles) != len(args.asset_category):
        parser.error("Pass each task object once")
    devices = [item.strip() for item in args.devices.split(",")]
    if not devices or any(not item for item in devices) or ("cpu" in devices and len(devices) != 1):
        parser.error("--devices must be comma-separated GPU IDs or cpu")
    if args.record_video and "rgb" not in [part.strip() for part in args.observations.split(",")]:
        parser.error("--record-video requires rgb observations")
    pairs = discover_asset_selections(args.assets_root, roles, pairing=args.pairing)
    if not pairs:
        parser.error("No asset selections found")
    args.output_root.mkdir(parents=True, exist_ok=True)
    worker = Path(__file__).resolve().parents[2] / "simscale/evaluation/worker.py"
    records = []
    for pair in pairs:
        output = args.output_root / pair.name / "eval_metadata.json"
        command = [sys.executable, str(worker), "--task", args.task,
                   "--policy", args.policy, "--output", str(output),
                   "--episodes", str(args.episodes), "--num-envs", str(args.num_envs),
                   "--timeout-steps", str(args.timeout_steps), "--seed", str(args.seed),
                   "--observations", args.observations]
        if args.headless:
            command.append("--headless")
        for role, path in pair.assets.items():
            command += ["--asset", f"{role}={path}"]
        for flag, value in [
            ("--policy-config", args.policy_config),
            ("--task-description", args.task_description),
            ("--task-overrides", args.task_overrides),
            ("--hdris-path", args.hdris_path),
            ("--materials-path", args.materials_path),
            ("--camera_width", args.camera_width),
            ("--camera_height", args.camera_height),
            ("--image_downsample_factor", args.image_downsample_factor),
        ]:
            if value is not None:
                command += [flag, str(value)]
        if args.enable_domain_randomization:
            command.append("--enable-domain-randomization")
        if args.use_unseen_materials:
            command.append("--use-unseen-materials")
        if args.record_video:
            command += ["--record-video-dir", str(output.parent / "videos"),
                        "--video-camera", args.video_camera]
        records.append((pair, output, command))

    if args.dry_run:
        for index, (pair, output, command) in enumerate(records):
            print(f"{pair.name}: device={devices[index % len(devices)]} "
                  f"assets={pair.assets} output={output}")
            print(" ".join(command))
        return 0

    policy_config = json.loads(args.policy_config.read_text()) if args.policy_config else {}
    task_overrides = json.loads(args.task_overrides.read_text()) if args.task_overrides else {}
    if not isinstance(policy_config, dict):
        parser.error("--policy-config must contain a JSON object")
    if not isinstance(task_overrides, dict):
        parser.error("--task-overrides must contain a JSON object")
    expected_model_path = policy_config.get("model_path", policy_config.get("checkpoint"))
    expected_n_action_steps = int(policy_config.get("n_action_steps", 1))

    def run_queue(device: str, jobs):
        results = []
        for pair, output, command in jobs:
            signature = _run_signature(args, pair.assets, policy_config, task_overrides)
            signature_file = output.parent / ".eval_run_signature"
            if output.exists():
                if not args.resume:
                    raise FileExistsError(f"Result exists; pass --resume or choose a new output root: {output}")
                if not signature_file.exists() or signature_file.read_text().strip() != signature:
                    raise ValueError(
                        f"Existing result has different or unverifiable run settings: {output}. "
                        "Choose a new output root."
                    )
                saved = json.loads(output.read_text())
                if (saved.get("n_episodes") != args.episodes
                    or saved.get("assets_instance_paths") != {
                        role: str(Path(path).expanduser().resolve())
                        for role, path in pair.assets.items()
                    }
                    or saved.get("model_path") != expected_model_path
                    or saved.get("timeout_steps") != args.timeout_steps
                    or saved.get("n_action_steps") != expected_n_action_steps):
                    raise ValueError(f"Existing result does not match this run: {output}")
                if args.record_video and len(list((output.parent / "videos").glob("*.mp4"))) != args.episodes:
                    raise ValueError(f"Existing result is missing episode videos: {output.parent / 'videos'}")
                results.append(output)
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            if signature_file.exists():
                if not args.resume:
                    raise FileExistsError(
                        f"An interrupted evaluation exists in {output.parent}; pass --resume or choose a new output root"
                    )
                if signature_file.read_text().strip() != signature:
                    raise ValueError(
                        f"Interrupted evaluation has different run settings: {output.parent}. "
                        "Choose a new output root."
                    )
            _prepare_video_directory(output.parent / "videos", resume=args.resume)
            signature_file.write_text(signature + "\n")
            environment = os.environ.copy()
            if device != "cpu":
                environment["CUDA_VISIBLE_DEVICES"] = device
            command += ["--device", "cpu" if device == "cpu" else "cuda:0"]
            with (output.parent / "worker.log").open("w") as log:
                completed = subprocess.run(command, env=environment, stdout=log,
                                           stderr=subprocess.STDOUT, check=False)
            if completed.returncode:
                raise RuntimeError(f"{pair.name} failed on {device}; see {output.parent / 'worker.log'}")
            if not output.exists():
                raise RuntimeError(f"{pair.name} exited without writing {output}")
            results.append(output)
        return results

    queues = [[] for _ in devices]
    for index, record in enumerate(records):
        queues[index % len(devices)].append(record)
    completed = []
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(run_queue, device, jobs) for device, jobs in zip(devices, queues)]
        for future in as_completed(futures):
            completed.extend(future.result())
    per_asset = []
    for output in sorted(completed):
        saved = json.loads(output.read_text())
        per_asset.append({
            **saved,
            "timestamp": datetime.fromtimestamp(output.stat().st_mtime, timezone.utc)
            .isoformat(timespec="seconds").replace("+00:00", "Z"),
        })
    summary = summarize_results(per_asset)
    destination = args.output_root / "evaluation_summary.json"
    destination.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{len(completed)} asset selections; global success="
          f"{summary['global_success_rate']:.3f}; {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
