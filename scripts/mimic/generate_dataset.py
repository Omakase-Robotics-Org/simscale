r"""Generate DexMimicGen trajectories from annotated source demonstrations.

Sample object poses and adapt the labeled motion segments until the dataset
contains the requested number of successful trajectories. Each HDF5 episode
includes the initial state, per-step states, actions, and processed actions. Use
``--save_lerobot`` to render and export synchronized policy observations for
the same trajectories.

For ``--output_root /path/to/NAME``, outputs follow this convention::

  /path/to/NAME/mimic_state_NAME.hdf5
  /path/to/NAME/lerobot_mimic_NAME/   # only with --save_lerobot

Usage:
  uv run scripts/mimic/generate_dataset.py \
    --task PutPotOnCooktop-Mimic-v0 \
    --input_file /path/to/annotated_dataset.hdf5 \
    --output_root /path/to/generated_dataset \
    --save_lerobot \
    --generation_num_trials 100 \
    --num_envs 10 \
    --assets_root_path /path/to/assets \
    --enable_cameras \
    --observation_modalities="rgb,proprioception" \
    --task_description "Put the pot on the induction cooktop" \
    --enable_domain_randomization \
    --hdris_path /path/to/HDRIs/indoor/train \
    --materials_path /path/to/materials/train \
    --enable_gripper_clamp \
    --headless

Omit ``--save_lerobot``, ``--enable_cameras``, and the camera/image arguments for
fast HDF5-only generation.
"""

import argparse
import json
import os
from pathlib import Path

import h5py

from simscale.configs.profile import load_task_profile
from simscale.datasets.metadata import copy_source_metadata
from simscale.envs.launcher import add_simulation_args, launch_app
from simscale.rendering.settings import add_camera_resolution_args

from simscale.configs import resolve_assets, parse_asset_args

# Parse arguments before launching IsaacLab
parser = argparse.ArgumentParser(description="Generate demonstrations using MimicGen.")
parser.add_argument("--task", type=str, required=True,
                    help="Name of the Mimic task (e.g., PutPotOnCooktop-Mimic-v0)")
parser.add_argument("--input_file", type=str, required=True,
                    help="Path to annotated HDF5 dataset (source demos)")
parser.add_argument("--output_root", type=str, required=True,
                    help="Output directory for one generation job. If its basename is NAME, "
                         "state data is saved to <output_root>/mimic_state_NAME.hdf5 and, "
                         "with --save_lerobot, LeRobot data is saved to "
                         "<output_root>/lerobot_mimic_NAME/.")
parser.add_argument("--save_lerobot", action="store_true",
                    help="Also save the same successful episodes as a LeRobot dataset. "
                         "By default only simulator-state HDF5 is saved.")
parser.add_argument("--lerobot_disk_buffer", action="store_true",
                    help="With --save_lerobot, buffer lossless frames on disk instead of retaining RGB episodes in RAM.")
parser.add_argument("--generation_num_trials", type=int, default=100,
                    help="Total successful trajectories to generate across all environments (default: 100). "
                         "With --resume, existing trajectories count toward this total.")
parser.add_argument("--resume", action="store_true",
                    help="Resume a compatible interrupted output in place. Existing complete "
                         "episodes are preserved, only missing successes are generated, and "
                         "video encoding/statistics consolidation is restarted safely.")
parser.add_argument("--num_envs", type=int, default=None,
                    help="Parallel generation environments (default: modes.mimicgen.sim.num_envs "
                         "in the task settings). Successful trials share one output dataset.")
parser.add_argument("--assets_root_path", type=str, default=None,
                    help="Objects directory containing the category and instance paths saved in the recording.")
parser.add_argument("--task_profile", type=Path, default=None,
                    help="JSON asset/config overrides matching the source's validated physics profile.")
parser.add_argument("--asset", action="append", default=[], metavar="NAME=PATH",
                    help="Override a recorded object instance, e.g. --asset pot=/path/to/pot (repeatable).")
parser.add_argument("--pause_subtask", action="store_true", default=False,
                    help="Pause after each subtask for debugging")
parser.add_argument("--observation_modalities", type=str, default="rgb,proprioception",
                    help="Comma-separated list of observation modalities to record (default: rgb,proprioception)")

add_camera_resolution_args(parser)
parser.add_argument("--discard_first_n_frames", type=int, default=4,
                    help="Number of frames to discard from the beginning of each episode when saving")
parser.add_argument("--discard_last_n_frames", type=int, default=1,
                    help="Number of frames to discard from the end of each episode when saving")

# Domain randomization arguments
from simscale.configs.appearance import add_material_randomization_args
add_material_randomization_args(parser)
parser.add_argument("--enable_domain_randomization", action="store_true",
                    help="Enable visual/appearance and/or lighting randomization during data generation. "
                         "Material replacement and properties can be toggled independently.")
parser.add_argument("--hdris_path", type=str, default=None,
                    help="Path to folder containing .hdr files for HDRI lighting randomization")
parser.add_argument("--materials_path", type=str, default=None,
                    help="Path to local materials folder for texture randomization. "
                         "If not set, auto-detects from assets/materials/.")

# Statistics arguments
parser.add_argument("--remove_stats", action="store_true",
                    help="With --save_lerobot, rename meta/stats.json to meta/_stats.json "
                         "to force recomputation by training code")

# Language/task description for multi-task training
parser.add_argument("--task_description", type=str, default=None,
                    help="Language instruction saved with each episode, e.g. "
                         "'Put the pot on the cooktop'.")
parser.add_argument("--enable_gripper_clamp", action="store_true", default=False,
                    help="Enable gripper grasp protection: clamp gripper command when grasp detected to prevent over-closing")
parser.add_argument(
    "--enable_live_grasp_correction",
    action="store_true",
    default=False,
    help="For subtasks configured with live_grasp_correction_object, preserve the "
         "source carried-object trajectory by correcting for the live object-to-wrist grasp",
)
parser.add_argument(
    "--live_grasp_correction_max_translation_m",
    type=float,
    default=0.035,
    help="Reject live grasp corrections larger than this translation (default: 0.035 m)",
)
parser.add_argument(
    "--live_grasp_correction_max_rotation_deg",
    type=float,
    default=20.0,
    help="Reject live grasp corrections larger than this rotation (default: 20 degrees)",
)
parser.add_argument("--seed", type=int, default=None,
                    help="Random seed for generation. Defaults to a time-based seed so "
                         "consecutive runs produce different demos.")

# IsaacLab arguments
add_simulation_args(parser)
# Defer an omitted device to the task configuration.
parser.set_defaults(device=None)
args = parser.parse_args()


def state_series_is_complete(group: h5py.Group, expected_length: int) -> bool:
    """Return whether every state dataset has the expected episode length."""
    lengths = []
    group.visititems(
        lambda _name, item: lengths.append(int(item.shape[0]))
        if isinstance(item, h5py.Dataset) and item.shape else None
    )
    return bool(lengths) and all(length == expected_length for length in lengths)


def _validate_annotated_input_file(file_path: str) -> int:
    """Validate that an HDF5 source contains loadable MimicGen annotations.

    This runs before Isaac Sim starts so an empty annotation result cannot launch
    generation workers or remove/recreate an existing output dataset before the
    real input error is reported.

    Returns:
        Number of annotated source episodes.
    """
    if not os.path.isfile(file_path):
        raise ValueError(f"Input file not found: {file_path}")

    try:
        with h5py.File(file_path, "r") as dataset:
            if "data" not in dataset:
                raise ValueError("missing required /data group")
            episode_names = sorted(
                name
                for name, item in dataset["data"].items()
                if isinstance(item, h5py.Group)
            )
            if not episode_names:
                raise ValueError(
                    "contains zero annotated episodes. Automatic annotation likely "
                    "exported 0 demos; review its 'Did not detect completion' messages "
                    "and recollect or correct the source demonstration"
                )

            required_paths = (
                "obs/datagen_info/eef_pose",
                "obs/datagen_info/object_pose",
                "obs/datagen_info/target_eef_pose",
                "obs/datagen_info/subtask_term_signals",
            )
            invalid_episodes = {
                name: [path for path in required_paths if path not in dataset["data"][name]]
                for name in episode_names
            }
            invalid_episodes = {
                name: missing for name, missing in invalid_episodes.items() if missing
            }
            if invalid_episodes:
                details = "; ".join(
                    f"{name}: {', '.join(missing)}"
                    for name, missing in invalid_episodes.items()
                )
                raise ValueError(f"contains episodes without MimicGen annotations ({details})")
    except OSError as exc:
        raise ValueError(f"cannot be opened as HDF5: {exc}") from exc

    return len(episode_names)


def _resolve_output_paths(output_root: str) -> tuple[str, str]:
    """Resolve convention-based HDF5 and LeRobot paths inside one output directory."""
    output_dir = os.path.abspath(os.path.normpath(output_root))
    output_name = os.path.basename(output_dir)
    if not output_name:
        raise ValueError("--output_root must name a dataset output directory")
    for prefix in ("annotated_", "mimic_state_", "lerobot_mimic_"):
        if output_name.startswith(prefix):
            output_name = output_name[len(prefix):]
            break
    if not output_name:
        raise ValueError("--output_root must have a non-empty dataset name")
    return (
        os.path.join(output_dir, f"mimic_state_{output_name}.hdf5"),
        os.path.join(output_dir, f"lerobot_mimic_{output_name}"),
    )


def _existing_hdf5_episode_count(file_path: str) -> int:
    """Return the durable contiguous state-episode count.

    An incomplete final group can be left by interruption during its HDF5 write.
    It is excluded here and moved to a recoverable quarantine when the recorder
    opens the file for append.
    """
    if not os.path.exists(file_path):
        return 0
    try:
        with h5py.File(file_path, "r") as dataset:
            if "data" not in dataset:
                raise ValueError("missing /data group")
            names = list(dataset["data"].keys())
            numeric_ids = sorted(
                int(name.removeprefix("demo_"))
                for name in names
                if name.startswith("demo_") and name.removeprefix("demo_").isdigit()
            )
            if len(numeric_ids) != len(names) or numeric_ids != list(range(len(names))):
                raise ValueError("episode groups are not contiguous demo_0..demo_N")
            complete_count = len(names)
            for episode_index in numeric_ids:
                episode = dataset["data"][f"demo_{episode_index}"]
                num_samples = int(episode.attrs.get("num_samples", -1))
                complete = (
                    num_samples > 0
                    and bool(episode.attrs.get("success", False))
                    and "initial_state" in episode
                    and "states" in episode
                    and "actions" in episode
                    and "processed_actions" in episode
                    and int(episode["actions"].shape[0]) == num_samples
                    and int(episode["processed_actions"].shape[0]) == num_samples
                    and state_series_is_complete(episode["states"], num_samples)
                )
                if complete:
                    continue
                if episode_index != numeric_ids[-1]:
                    raise ValueError(f"non-final episode demo_{episode_index} is incomplete")
                complete_count -= 1
            return complete_count
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot resume state HDF5 {file_path}: {exc}") from exc


def _existing_lerobot_episode_count(root: str) -> int:
    """Validate durable LeRobot episode metadata and return its episode count.

    A video may be absent while raw PNGs are waiting for consolidation. Each
    metadata episode must already have its parquet table and either a video or a
    complete raw-image directory for every configured camera.
    """
    dataset_root = Path(root)
    if not dataset_root.exists():
        return 0

    info_path = dataset_root / "meta" / "info.json"
    episodes_path = dataset_root / "meta" / "episodes.jsonl"
    if not info_path.is_file():
        raise ValueError(
            f"Cannot resume LeRobot dataset without meta/info.json: {dataset_root}"
        )

    with info_path.open() as stream:
        info = json.load(stream)
    total_episodes = int(info.get("total_episodes", -1))
    if total_episodes == 0 and not episodes_path.exists():
        # LeRobot creates episodes.jsonl lazily on the first durable save. The
        # recorder will recreate this empty interrupted dataset from scratch.
        return 0
    if not episodes_path.is_file():
        raise ValueError(f"Missing LeRobot meta/episodes.jsonl: {dataset_root}")
    with episodes_path.open() as stream:
        episodes = [json.loads(line) for line in stream if line.strip()]

    if total_episodes < 0 or len(episodes) != total_episodes:
        raise ValueError(
            f"LeRobot metadata disagreement at {dataset_root}: info.json says "
            f"{total_episodes}, episodes.jsonl contains {len(episodes)}"
        )

    data_template = info.get("data_path")
    video_template = info.get("video_path")
    chunks_size = int(info.get("chunks_size", 1000))
    video_keys = [
        key for key, feature in info.get("features", {}).items()
        if feature.get("dtype") == "video"
    ]
    if not data_template:
        raise ValueError(f"LeRobot info.json has no data_path: {dataset_root}")

    frame_total = 0
    for expected_index, episode in enumerate(episodes):
        episode_index = int(episode.get("episode_index", -1))
        episode_length = int(episode.get("length", -1))
        if episode_index != expected_index or episode_length <= 0:
            raise ValueError(
                f"Invalid LeRobot episode metadata at index {expected_index}: {episode}"
            )
        frame_total += episode_length
        format_args = {
            "episode_chunk": episode_index // chunks_size,
            "episode_index": episode_index,
        }
        parquet_path = dataset_root / data_template.format(**format_args)
        if not parquet_path.is_file():
            raise ValueError(f"Missing durable episode parquet: {parquet_path}")

        for video_key in video_keys:
            video_path = None
            if video_template:
                video_path = dataset_root / video_template.format(
                    **format_args,
                    video_key=video_key,
                )
            image_dir = dataset_root / "images" / video_key / f"episode_{episode_index:06d}"
            if video_path is not None and video_path.is_file():
                continue
            image_count = sum(1 for _ in image_dir.glob("frame_*.png"))
            if image_count != episode_length:
                raise ValueError(
                    f"Episode {episode_index} camera {video_key!r} has neither a video "
                    f"nor all raw frames ({image_count}/{episode_length})"
                )

    if int(info.get("total_frames", -1)) != frame_total:
        raise ValueError(
            f"LeRobot frame-count disagreement at {dataset_root}: info.json says "
            f"{info.get('total_frames')}, episodes.jsonl sums to {frame_total}"
        )
    return total_episodes


def _quarantine_unreadable_empty_state_hdf5(file_path: str) -> Path:
    """Preserve an unreadable state file before restarting a zero-episode output."""
    source = Path(file_path)
    candidate = source.with_name(f"{source.name}.resume_quarantine.interrupted")
    suffix = 1
    while candidate.exists():
        candidate = source.with_name(
            f"{source.name}.resume_quarantine.interrupted.{suffix}"
        )
        suffix += 1
    source.rename(candidate)
    print(f"[RESUME] Quarantined unreadable zero-episode state HDF5: {candidate}")
    return candidate


def _align_state_hdf5_to_lerobot_count(file_path: str, keep_count: int) -> None:
    """Quarantine complete state-only episodes beyond durable LeRobot metadata.

    The state recorder can flush before the asynchronous LeRobot recorder. If a
    job is interrupted in that window, the two formats have different episode
    counts. Only their common prefix is resumable as paired training data.
    """
    with h5py.File(file_path, "r+") as dataset:
        data = dataset["data"]
        names = sorted(
            data.keys(),
            key=lambda name: int(name.removeprefix("demo_")),
        )
        expected = [f"demo_{index}" for index in range(len(names))]
        if names != expected or keep_count < 0 or keep_count > len(names):
            raise ValueError(
                f"Cannot align non-contiguous state HDF5 {file_path} to "
                f"LeRobot count {keep_count}"
            )

        quarantine = dataset.require_group("_resume_quarantine")
        for episode_index in range(keep_count, len(names)):
            name = f"demo_{episode_index}"
            target = f"{name}.state_only"
            suffix = 1
            while target in quarantine:
                target = f"{name}.state_only.{suffix}"
                suffix += 1
            dataset.move(f"data/{name}", f"_resume_quarantine/{target}")

        total_samples = sum(
            int(data[f"demo_{index}"].attrs["num_samples"])
            for index in range(keep_count)
        )
        data.attrs["total"] = total_samples
        dataset.flush()
    print(
        f"[RESUME] Aligned state HDF5 to {keep_count} durable paired episodes; "
        "state-only suffix was preserved under /_resume_quarantine"
    )


def _copy_input_metadata_to_open_recorder(input_file, recorder_manager, asset_paths) -> None:
    """Attach the resolved scene assets and source metadata to the active recorder."""
    handler = getattr(recorder_manager, "_dataset_file_handler", None)
    target_group = getattr(handler, "_hdf5_data_group", None)
    if target_group is None:
        raise RuntimeError("MimicGen state HDF5 recorder was not initialized")

    copy_source_metadata(input_file, target_group, asset_paths=asset_paths)


try:
    _annotated_episode_count = _validate_annotated_input_file(args.input_file)
except ValueError as exc:
    parser.error(f"Invalid --input_file '{args.input_file}': {exc}")
print(f"[INFO] Validated {_annotated_episode_count} annotated source episode(s)")

# Use the same resolved device for launcher and task construction.
from simscale.configs import resolve_device
args.device = resolve_device(args.task, "mimicgen", args.device)

# Validate observation modalities before launching the simulator.
from simscale.configs.schema import validate_observation_modalities
validate_observation_modalities([m.strip() for m in args.observation_modalities.split(",")])

# Launch IsaacLab
simulation_app = launch_app(args)

"""Rest of the imports after IsaacLab launch."""

import asyncio
import numpy as np
import random
import time
import torch

from isaaclab.envs import ManagerBasedRLMimicEnv

# Import task environments to trigger registration
import simscale.envs.tasks
import simscale.envs.mimic

from simscale.utils.task_creation import create_task_environment
from simscale.utils.assets import load_assets_instance_paths_from_dataset
from isaaclab_mimic.datagen.generation import env_loop, setup_async_generation


def run_mimicgen_generation(env, args, generation_seed: int | None = None):
    """Run MimicGen data generation using the isaaclab_mimic async pipeline.

    Sets the random seed, resets the environment, and drives the async generation
    loop until the requested number of trajectories succeed. The environment's
    task_success termination is disabled so episodes can record motion after
    completion. MimicGen uses the same success condition to accept trajectories.

    Args:
        env (ManagerBasedRLMimicEnv): The Mimic-compatible environment to generate in.
        args (argparse.Namespace): Generation options for the annotated input file,
            random seed, and optional pauses between subtasks.
        generation_seed: Seed for this invocation. A resumed run may supply a derived
            seed. When omitted, use the CLI seed or generate a time-based seed.
    """
    success_term = None
    if hasattr(env.cfg, 'datagen_config') and hasattr(env.cfg.datagen_config, 'success_term'):
        # Success term was stored in datagen_config by configure_for_data_generation()
        success_term = env.cfg.datagen_config.success_term
    elif hasattr(env.cfg, 'terminations') and hasattr(env.cfg.terminations, 'task_success'):
        # Use the task termination when no data-generation success term is set.
        success_term = env.cfg.terminations.task_success
    
    if success_term is None:
        print("[WARNING] Could not find success_term for MimicGen. Success checking may not work.")
    
    # Set seed — use CLI flag if provided, otherwise generate a time-based seed
    if generation_seed is not None:
        seed = generation_seed
    elif args.seed is not None:
        seed = args.seed
    else:
        seed = int(time.time() * 1000) % (2**31)
    print(f"[INFO] Generation seed: {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    env.reset()

    # Setup and run async data generation (one async generator per environment).
    async_components = setup_async_generation(
        env=env,
        num_envs=env.num_envs,
        input_file=args.input_file,
        success_term=success_term,
        pause_subtask=args.pause_subtask,
        motion_planners=None,
    )

    try:
        data_gen_tasks = asyncio.ensure_future(asyncio.gather(*async_components["tasks"]))
        env_loop(
            env,
            async_components["reset_queue"],
            async_components["action_queue"],
            async_components["info_pool"],
            async_components["event_loop"],
            data_gen_tasks=data_gen_tasks,
        )
    except asyncio.CancelledError:
        print("Tasks were cancelled.")
    finally:
        data_gen_tasks.cancel()
        try:
            async_components["event_loop"].run_until_complete(data_gen_tasks)
        except asyncio.CancelledError:
            print("Remaining async tasks cancelled.")
        except Exception as e:
            print(f"Error cancelling tasks: {e}")


def main():
    """Generate demonstrations from annotated sources and export accepted episodes."""
    print("=" * 80)
    print("MIMICGEN DATA GENERATION")
    print("=" * 80)
    print(f"Task: {args.task}")
    print(f"Input: {args.input_file}")
    hdf5_output_file, lerobot_output_dir = _resolve_output_paths(args.output_root)
    completion_marker = Path(args.output_root) / ".generation_complete"
    if not args.resume and (Path(hdf5_output_file).exists() or completion_marker.exists()):
        raise FileExistsError(f"Generation output already exists at {args.output_root}. Use a new directory or --resume.")
    print(f"State HDF5: {hdf5_output_file}")
    print(f"LeRobot: {lerobot_output_dir if args.save_lerobot else '(disabled)'}")
    print(f"Target successful episodes: {args.generation_num_trials}")
    if args.task_description:
        print(f"Task Description: {args.task_description}")
    else:
        print(f"Task Description: (not set - single-task policy mode)")
    print(f"Live grasp correction: {args.enable_live_grasp_correction}")
    print("=" * 80)
    
    # Check input file exists
    if not os.path.exists(args.input_file):
        raise FileNotFoundError(f"Input file not found: {args.input_file}")
    
    # Both output formats live below this job's output directory. Resume is
    # protected by an advisory lock so two replacement Ray jobs cannot append to
    # the same episode indices concurrently. Stop the original job before resuming.
    os.makedirs(os.path.abspath(args.output_root), exist_ok=True)
    resume_lock = None
    if args.resume:
        import fcntl

        lock_path = os.path.join(os.path.abspath(args.output_root), ".generation_resume.lock")
        resume_lock = open(lock_path, "a+")
        try:
            fcntl.flock(resume_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Another process is already resuming {args.output_root}"
            ) from exc

    profile_path = Path(args.output_root) / "resolved_task_profile.json"
    saved_profile = load_task_profile(profile_path) if args.resume and profile_path.exists() else None
    # Asset paths: dataset-recorded (joined with --assets_root_path) by default,
    # overridable per object by --asset.
    dataset_assets = load_assets_instance_paths_from_dataset(args.input_file, args.assets_root_path) or {}
    task_profile = load_task_profile(args.task_profile) if args.task_profile else (saved_profile or {})
    dataset_assets.update(task_profile.get("assets_instance_paths", {}))
    assets_instance_paths = resolve_assets(
        args.task,
        cli_assets=parse_asset_args(args.asset),
        dataset_paths=dataset_assets,
    )
    if not assets_instance_paths:
        raise RuntimeError("No asset paths (dataset has none and no --asset given)")

    if args.task_profile is not None or saved_profile is not None:
        resolved_profile = dict(task_profile, assets_instance_paths=assets_instance_paths)
        if saved_profile is not None and resolved_profile != saved_profile:
            raise ValueError("Resume task profile differs from the original generation run")
        if saved_profile is None:
            temporary = profile_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(resolved_profile, indent=2))
            temporary.replace(profile_path)
    completion_marker.unlink(missing_ok=True)
    existing_hdf5_episodes = 0
    existing_lerobot_episodes = 0
    generation_success_target = args.generation_num_trials
    effective_generation_seed = args.seed
    if args.resume:
        if args.save_lerobot:
            existing_lerobot_episodes = _existing_lerobot_episode_count(lerobot_output_dir)
        try:
            existing_hdf5_episodes = _existing_hdf5_episode_count(hdf5_output_file)
        except ValueError:
            if (
                args.save_lerobot
                and existing_lerobot_episodes == 0
                and os.path.isfile(hdf5_output_file)
            ):
                _quarantine_unreadable_empty_state_hdf5(hdf5_output_file)
                existing_hdf5_episodes = 0
            else:
                raise

        if args.save_lerobot and existing_hdf5_episodes > existing_lerobot_episodes:
            _align_state_hdf5_to_lerobot_count(
                hdf5_output_file,
                existing_lerobot_episodes,
            )
            existing_hdf5_episodes = _existing_hdf5_episode_count(hdf5_output_file)
        elif args.save_lerobot and existing_lerobot_episodes > existing_hdf5_episodes:
            raise ValueError(
                "Cannot resume because LeRobot metadata is ahead of state HDF5: "
                f"state HDF5={existing_hdf5_episodes}, "
                f"LeRobot={existing_lerobot_episodes}"
            )

        existing_counts = {"state HDF5": existing_hdf5_episodes}
        if args.save_lerobot:
            existing_counts["LeRobot"] = existing_lerobot_episodes
        over_target = {
            name: count for name, count in existing_counts.items()
            if count > args.generation_num_trials
        }
        if over_target:
            raise ValueError(
                f"Cannot resume outputs already beyond target {args.generation_num_trials}: "
                f"{over_target}"
            )

        generation_success_target = max(
            args.generation_num_trials - count for count in existing_counts.values()
        )
        counts_text = ", ".join(f"{name}={count}" for name, count in existing_counts.items())
        print(f"[RESUME] Existing complete episodes: {counts_text}")
        print(f"[RESUME] Additional successful trials required: {generation_success_target}")
        if generation_success_target > 0 and args.seed is not None:
            # Do not restart the exact random stream used by the original run.
            # A count-based deterministic offset makes repeated recovery launches
            # reproducible while avoiding regeneration of the first episodes.
            effective_generation_seed = (
                args.seed + max(existing_counts.values())
            ) % (2**31)
            print(f"[RESUME] Continuing with derived seed {effective_generation_seed}")
    
    # Parse observation modalities
    observation_modalities = [m.strip() for m in args.observation_modalities.split(',')]
    if not args.save_lerobot:
        # Generated HDF5 records simulator state/action only. Without LeRobot there is
        # no consumer for image observations, so request no additional modalities and
        # let the environment replace tiled camera sensors with bare camera prims. The
        # base proprioception terms remain, matching teleoperation mode.
        observation_modalities = []
        print("[INFO] HDF5-only mode: RGB observations and camera rendering disabled")
    
    # Create environment
    print(f"[INFO] Creating environment: {args.task}")
    print(f"[INFO] Domain randomization: {args.enable_domain_randomization}")
    env = create_task_environment(
        task_name=args.task,
        assets_instance_paths=assets_instance_paths,
        config_overrides=task_profile.get("config_overrides", {}),
        mode="mimicgen",  # MimicGen data generation mode
        observation_modalities=observation_modalities,
        enable_self_collisions=False,
        num_envs=args.num_envs,
        device=args.device,
        hdf5_output_file=hdf5_output_file,
        lerobot_output_root=lerobot_output_dir if args.save_lerobot else None,
        enable_camera_rendering=bool(args.save_lerobot),
        enable_domain_randomization=args.enable_domain_randomization,
        hdris_path=args.hdris_path,
        materials_path=args.materials_path,
        material_replacement=args.material_replacement,
        material_properties=args.material_properties,
        discard_first_n_frames=args.discard_first_n_frames,
        discard_last_n_frames=args.discard_last_n_frames,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        image_downsample_factor=args.image_downsample_factor,
        task_description=args.task_description,  # For multi-task language-conditioned training
        enable_gripper_grasp_clamp=args.enable_gripper_clamp,
        resume_generation=args.resume,
        mimic_total_episode_target=args.generation_num_trials,
    )
    env_type = f"{type(env).__module__}.{type(env).__qualname__}"
    print(f"[INFO] Created {env_type} with {env.num_envs} parallel environments", flush=True)
    
    try:
        # Verify environment is Mimic-compatible
        if not isinstance(env, ManagerBasedRLMimicEnv):
            raise TypeError(
                "Environment is not MimicGen-compatible. "
                f"Got {env_type}; expected an instance of "
                f"{ManagerBasedRLMimicEnv.__module__}."
                f"{ManagerBasedRLMimicEnv.__qualname__}"
            )

        # Make the generated state dataset immediately self-describing/replayable.
        _copy_input_metadata_to_open_recorder(args.input_file, env.recorder_manager, assets_instance_paths)
        if args.lerobot_disk_buffer:
            if not args.save_lerobot:
                raise ValueError("lerobot_disk_buffer requires save_lerobot")
            env.lerobot_recorder.enable_disk_buffering()

        # Update data generation config
        if hasattr(env.cfg, 'datagen_config'):
            env.cfg.datagen_config.generation_num_trials = generation_success_target
            env.cfg.datagen_config.source_dataset_path = args.input_file
            env.cfg.datagen_config.generation_path = hdf5_output_file

        if args.enable_live_grasp_correction:
            from simscale.utils.mimic_live_grasp_correction import (
                install_live_grasp_correction,
            )

            install_live_grasp_correction(
                max_translation_m=args.live_grasp_correction_max_translation_m,
                max_rotation_deg=args.live_grasp_correction_max_rotation_deg,
            )
            print(
                "[INFO] Live carried-object grasp correction enabled: "
                f"max_translation={args.live_grasp_correction_max_translation_m * 1000:.0f} mm, "
                f"max_rotation={args.live_grasp_correction_max_rotation_deg:.0f} deg",
                flush=True,
            )

        # Run only the missing successful trials. A completed-but-unconsolidated
        # output skips simulation and proceeds directly to video/stat finalization.
        if generation_success_target > 0:
            run_mimicgen_generation(env, args, generation_seed=effective_generation_seed)
        else:
            print("[RESUME] Episode target already reached; skipping simulation generation")

        if args.save_lerobot:
            print(f"\n[INFO] Consolidating LeRobot dataset (encoding videos, computing stats)...")
            env.consolidate_lerobot_dataset(run_compute_stats=True)

            # Optionally remove stats files to force recomputation by training code
            if args.remove_stats:
                meta_dir = os.path.join(lerobot_output_dir, "meta")
                stats_file = os.path.join(meta_dir, "stats.json")

                if os.path.exists(stats_file):
                    backup_stats_file = os.path.join(meta_dir, "_stats.json")
                    os.rename(stats_file, backup_stats_file)
                    print(f"[INFO] Renamed {stats_file} to {backup_stats_file} to force recomputation")
        elif args.remove_stats:
            print("[WARNING] --remove_stats has no effect without --save_lerobot")

        if args.resume:
            final_counts = {
                # IsaacLab Mimic's env_loop closes the environment when its
                # success target is reached, which removes recorder_manager.
                # Re-open the durable outputs for the final verification instead
                # of consulting manager objects whose lifecycle has ended.
                "state HDF5": _existing_hdf5_episode_count(hdf5_output_file),
            }
            if args.save_lerobot:
                final_counts["LeRobot"] = _existing_lerobot_episode_count(
                    lerobot_output_dir
                )
            wrong_counts = {
                name: count for name, count in final_counts.items()
                if count != args.generation_num_trials
            }
            if wrong_counts:
                raise RuntimeError(
                    f"Resume ended without reaching target {args.generation_num_trials}: "
                    f"{wrong_counts}"
                )
            counts_text = ", ".join(
                f"{name}={count}" for name, count in final_counts.items()
            )
            print(f"[RESUME] Final episode counts verified: {counts_text}")
    finally:
        try:
            if args.save_lerobot:
                env.close_lerobot_recorder()
        finally:
            env.close()

    print(f"\n[INFO] Data generation complete!")
    print(f"[INFO] State HDF5 saved to: {hdf5_output_file}")
    if args.save_lerobot:
        print(f"[INFO] LeRobot dataset saved to: {lerobot_output_dir}")
        print(f"[INFO] LeRobot dataset ready for training (no conversion needed)")

    if resume_lock is not None:
        resume_lock.close()
    completion_marker.write_text("complete\n")


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except KeyboardInterrupt:
        print("\nProgram interrupted by user.", flush=True)
        exit_code = 130
    except BaseException:
        import traceback

        traceback.print_exc()
        exit_code = 1
    finally:
        try:
            simulation_app.close(exit_code=exit_code)
        except BaseException:
            if exit_code == 0:
                import traceback

                traceback.print_exc()
                exit_code = 1
    raise SystemExit(exit_code)
