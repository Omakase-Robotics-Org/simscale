r"""Replay recorded states or actions and export the requested observations.

- State replay restores each pre-action state. With ``--state_render_only`` it records
  directly from that state without advancing physics.
- Action replay initializes once and runs physics.
- ``--batch_size N`` (alias ``--num_envs N``) renders multiple saved episodes
  together with ``--replay_mode state --state_render_only``.
- LeRobot exports contain the requested observation modalities and absolute joint targets.
- Diagnostics-only replay writes physics comparisons without a LeRobot export.

Usage:
  uv run scripts/replay_data.py \
    --task PutPotOnCooktop-v0 \
    --dataset_file /path/to/teleoperation_data.hdf5 \
    --assets_root_path /path/to/assets \
    --output_root /path/to/replay_dataset \
    --observation_modalities="rgb,proprioception" \
    --task_description "Put the pot on the induction cooktop" \
    --enable_cameras \
    --enable_gripper_clamp \
    --headless
"""

from simscale.configs.profile import load_task_profile
from simscale.envs.launcher import add_simulation_args, launch_app
from simscale.rendering.settings import add_camera_resolution_args
import argparse
import os
import json
from pathlib import Path

import simscale
from simscale import ROOT_DIR

# Parse arguments
parser = argparse.ArgumentParser(description="Replay teleoperation data using ManagerBasedRLEnv")
parser.add_argument("--task", type=str, default="PutPotOnCooktop-v0", help="Name of the task environment")
parser.add_argument("--dataset_file", type=str, default=os.path.join(ROOT_DIR, "recorded_data", "teleoperation_data.hdf5"), 
                    help="File path to load recorded demos")
parser.add_argument("--episode_ids", type=int, nargs="+", default=None, 
                    help="List of episode indices to replay (default: all episodes)")
parser.add_argument("--resume", action="store_true",
                    help="Validate and append to an interrupted batched state replay; preserve completed episodes.")
parser.add_argument("--batch_size", "--num_envs", dest="batch_size", type=int, default=1,
                    help="Episodes rendered simultaneously per worker (default: 1). "
                         "Values greater than 1 require --replay_mode state --state_render_only.")

# Observation collection arguments (replay always saves observations to LeRobot format)
parser.add_argument("--output_root", type=str, default=os.path.join(ROOT_DIR, "recorded_data", "replay_dataset"),
                    help="Root directory to save LeRobot dataset (e.g., ./datasets/replay_dataset)")
parser.add_argument("--observation_modalities", type=str, default="rgb,proprioception",
                    help="Comma-separated observation modalities (default: rgb,proprioception for LeRobot format)")
add_camera_resolution_args(parser)
parser.add_argument("--fps", type=int, default=30,
                    help="FPS for dataset (should match simulation decimation rate)")
parser.add_argument("--replay_mode", choices=["state", "action"], default="state",
                    help="state: restore recorded state each step. action: reset once, then step recorded actions through physics.")
parser.add_argument(
    "--state_render_only",
    action="store_true",
    help=(
        "With --replay_mode state, restore every recorded pre-action state, refresh "
        "observations, and write the LeRobot frame without advancing physics."
    ),
)
parser.add_argument(
    "--save_lerobot",
    action="store_true",
    help="Replay exports LeRobot by default; --diagnostics_only skips the export.",
)
parser.add_argument("--remove_stats", action="store_true",
                    help="Rename meta/stats.json to meta/_stats.json after consolidation")
parser.add_argument("--seed", type=int, default=0,
                    help="Base reset/domain-randomization seed; episode index is added per episode")
parser.add_argument("--task_profile", type=Path,
                    help="Explicit JSON assets_instance_paths/config_overrides matching a tuned source")
parser.add_argument("--diagnostics_dir", type=Path,
                    help="Write initial-state differences and post-step physics comparisons as JSONL")
parser.add_argument("--diagnostics_only", action="store_true",
                    help="Replay physics and write diagnostics without cameras or LeRobot export")
parser.add_argument("--max_steps", type=int, help="Limit each episode for diagnostic replay")
parser.add_argument(
    "--replay_max_pending_images",
    type=int,
    default=240,
    help=(
        "Maximum queued PNG writes before replay waits for the image writer "
        "(default: 240, about two 30-frame four-camera batches)."
    ),
)
parser.add_argument(
    "--replay_max_pending_video_encodes",
    type=int,
    default=1,
    help=(
        "Completed replay episodes allowed in the background video-encoding "
        "pipeline before waiting (default: 1, bounding scratch to about two episodes)."
    ),
)

# Language/task description for multi-task training.
parser.add_argument("--task_description", type=str, default=None,
                    help="Natural-language task instruction saved as each episode's language "
                         "label in the LeRobot dataset (for language-conditioned policy training). "
                         "If omitted, the recorder falls back to the env class name.")

parser.add_argument("--assets_root_path", type=str, default=None,
                    help="Objects directory containing the category and instance paths saved in the recording.")
parser.add_argument("--asset", action="append", default=[], metavar="NAME=PATH",
                    help="Override an object instance, e.g. --asset pot=/path/to/pot (repeatable).")

parser.add_argument("--discard_first_n_frames", type=int, default=4,
                    help="Number of frames to discard from the beginning of each episode when saving")
parser.add_argument("--discard_last_n_frames", type=int, default=1,
                    help="Number of frames to discard from the end of each episode when saving")

# Domain randomization arguments
from simscale.configs.appearance import add_material_randomization_args
add_material_randomization_args(parser)
parser.add_argument("--enable_domain_randomization", action="store_true",
                    help="Enable visual/appearance and/or lighting randomization during replay. "
                         "Material replacement and properties can be toggled independently.")
parser.add_argument("--hdris_path", type=str, default=None,
                    help="Path to folder containing .hdr files for HDRI lighting randomization")
parser.add_argument("--materials_path", type=str, default=None,
                    help="Path to local materials folder for texture randomization. "
                         "If not set, auto-detects from assets/materials/.")

parser.add_argument("--enable_gripper_clamp", action="store_true", default=False,
                    help="Enable gripper grasp protection: clamp gripper command when grasp detected to prevent over-closing")

# IsaacLab args
add_simulation_args(parser)
# Defer an omitted device to the task configuration.
parser.set_defaults(device=None)
args = parser.parse_args()
if not os.path.isfile(args.dataset_file):
    parser.error(f"Dataset file not found: {args.dataset_file}")
if args.batch_size < 1:
    parser.error("--batch_size must be positive")
if args.batch_size > 1 and (args.replay_mode != "state" or not args.state_render_only):
    parser.error("Batched replay requires --replay_mode state --state_render_only")
if args.batch_size > 1 and args.diagnostics_dir:
    parser.error("Per-step physics diagnostics require --batch_size 1")
if args.replay_max_pending_images < 1 or args.replay_max_pending_video_encodes < 1:
    parser.error("Replay queue limits must be positive")
if args.diagnostics_only:
    if not args.diagnostics_dir:
        parser.error("--diagnostics_only requires --diagnostics_dir")
    args.observation_modalities = "proprioception"
    args.enable_cameras = False
if args.state_render_only and args.replay_mode != "state":
    parser.error("--state_render_only requires --replay_mode state")
if args.state_render_only and args.diagnostics_only:
    parser.error("--state_render_only writes LeRobot data and cannot be combined with --diagnostics_only")
# Use the same resolved device for launcher and task construction.
from simscale.configs import resolve_device, resolve_assets, parse_asset_args
args.device = resolve_device(args.task, "replay", args.device)

# Validate observation modalities before launching the simulator.
from simscale.configs.schema import validate_observation_modalities
validate_observation_modalities([m.strip() for m in args.observation_modalities.split(",")])

# Launch IsaacLab
simulation_app = launch_app(args)

import torch
import contextlib

from isaaclab.utils.datasets import HDF5DatasetFileHandler
from isaaclab.sensors import Camera
from simscale.utils.replay import (
    ReplayTimeline,
    disable_replay_hdf5_recording,
    recorded_observations,
    refresh_replay_observations,
    replay_state_batches,
    restore_action_initial_state,
    validate_replay_prefix,
)

# Import task configuration before selecting observation modalities.
from simscale.utils.task_creation import create_task_environment
from simscale.utils.assets import load_assets_instance_paths_from_dataset


def reset_scene_to_state_safe(scene, state, env_ids, is_relative=False):
    """Reset a scene to a recorded state, restoring poses but skipping velocities.

    This is a wrapper around scene.reset_to() that manually restores articulation,
    rigid, deformable, and gripper poses/positions while skipping velocity setting,
    which can fail for bodies that are kinematic (e.g. while grasped).

    Args:
        scene: The interactive scene to write the state onto.
        state (dict): Recorded state grouped by asset type ("articulation",
            "rigid_object", "deformable_object", "gripper").
        env_ids: Environment indices to write. None applies to all environments.
        is_relative (bool): If True, positions are offset by the per-env origins.
    """
    import torch
    from collections.abc import Sequence
    
    # Resolve env_ids - convert to tensor if it's a list, since PhysX API expects tensor
    # The write methods use env_ids for both indexing (supports list/slice) and PhysX API (needs tensor)
    # Get device from state tensors or scene
    device = None
    if "articulation" in state and len(state["articulation"]) > 0:
        first_art_state = next(iter(state["articulation"].values()))
        if "root_pose" in first_art_state:
            device = first_art_state["root_pose"].device
    elif "rigid_object" in state and len(state["rigid_object"]) > 0:
        first_obj_state = next(iter(state["rigid_object"].values()))
        if "root_pose" in first_obj_state:
            device = first_obj_state["root_pose"].device
    if device is None:
        # Fallback: try to get device from scene or use CPU
        try:
            device = scene.device
        except AttributeError:
            device = torch.device("cpu")
    
    env_ids_for_indexing = env_ids
    env_ids_for_physx = env_ids
    
    if env_ids is None:
        env_ids_for_indexing = scene._ALL_INDICES
        env_ids_for_physx = scene._ALL_INDICES
    elif isinstance(env_ids, torch.Tensor):
        # Keep as tensor for PhysX, convert to list for indexing if needed
        if env_ids.dim() == 1 and len(env_ids) > 0:
            env_ids_for_indexing = env_ids.tolist()
        else:
            env_ids_for_indexing = env_ids
        env_ids_for_physx = env_ids
    elif isinstance(env_ids, Sequence):
        # Convert list/sequence to tensor for PhysX API
        env_ids_for_physx = torch.tensor(env_ids, dtype=torch.int64, device=device)
        env_ids_for_indexing = env_ids
    else:
        # Single integer
        env_ids_for_physx = torch.tensor([env_ids], dtype=torch.int64, device=device)
        env_ids_for_indexing = [env_ids]
    
    # Restore articulations (poses and joint positions, skip velocities)
    if "articulation" in state:
        for asset_name, articulation in scene.articulations.items():
            if asset_name not in state["articulation"]:
                continue
            asset_state = state["articulation"][asset_name]
            # Root pose
            root_pose = asset_state["root_pose"].clone()
            if is_relative:
                root_pose[:, :3] += scene.env_origins[env_ids_for_indexing]
            # Pass tensor version for PhysX API compatibility
            articulation.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids_for_physx)
            # Joint positions (skip velocities)
            joint_position = asset_state["joint_position"].clone()
            joint_velocity = torch.zeros_like(joint_position)  # Zero velocity
            articulation.write_joint_state_to_sim_index(position=joint_position, velocity=joint_velocity, env_ids=env_ids_for_physx)
            articulation.actuators.target_command.set_position_index(value=joint_position, env_ids=env_ids_for_physx)
            articulation.actuators.target_command.set_velocity_index(value=joint_velocity, env_ids=env_ids_for_physx)
    
    # Restore deformable objects (positions only, skip velocities)
    if "deformable_object" in state:
        for asset_name, deformable_object in scene.deformable_objects.items():
            if asset_name not in state["deformable_object"]:
                continue
            asset_state = state["deformable_object"][asset_name]
            nodal_position = asset_state["nodal_position"].clone()
            if is_relative:
                nodal_position += scene.env_origins[env_ids_for_indexing].unsqueeze(1)
            deformable_object.write_nodal_pos_to_sim(nodal_position, env_ids=env_ids_for_physx)
            # Skip velocity setting for deformable objects
    
    # Restore rigid objects (poses only, skip velocities to avoid kinematic body errors)
    if "rigid_object" in state:
        for asset_name, rigid_object in scene.rigid_objects.items():
            if asset_name not in state["rigid_object"]:
                continue
            asset_state = state["rigid_object"][asset_name]
            root_pose = asset_state["root_pose"].clone()
            if is_relative:
                root_pose[:, :3] += scene.env_origins[env_ids_for_indexing]
            rigid_object.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids_for_physx)
            # Skip velocity setting for rigid objects (they may be kinematic when grasped)
    
    # Restore surface grippers
    if "gripper" in state:
        for asset_name, surface_gripper in scene.surface_grippers.items():
            if asset_name not in state["gripper"]:
                continue
            asset_state = state["gripper"][asset_name]
            surface_gripper.set_grippers_command(asset_state, indices=env_ids_for_physx)
    
    # Write data to simulation
    scene.write_data_to_sim()


def state_errors(actual, expected):
    """Compare recorded physical tensors without modifying simulator state."""
    result = {}
    for kind, group in expected.items():
        for name, fields in group.items():
            if not isinstance(fields, dict):
                continue
            result[name] = {}
            for field, value in fields.items():
                current = actual[kind][name][field]
                if current.dtype == torch.bool or value.dtype == torch.bool:
                    error = (current != value).any()
                else:
                    error = (current - value).abs().max()
                result[name][field] = float(error)
    return result


def main():
    """Replay episodes loaded from a file and optionally save observations."""
    print("="*80)

    print("ISAACLAB TELEOPERATION DATA REPLAY - MANAGERBASEDRLENV")
    print("="*80)
    print(f"Task: {args.task}")
    print(f"Dataset: {args.dataset_file}")
    print(f"Episodes: {args.episode_ids}")
    print(f"Replay mode: {args.replay_mode}")
    print(f"State render only: {args.state_render_only}")
    print(f"Replay batch size: {args.batch_size}")
    print(f"Observation modalities: {args.observation_modalities}")
    print("Output format: physics diagnostics" if args.diagnostics_only else "Output format: LeRobot dataset")
    print(f"Output: {args.output_root}/")
    print("="*80)
    
    # Asset paths: --asset overrides the dataset-recorded paths (joined with
    # --assets_root_path) for each object.
    dataset_assets = load_assets_instance_paths_from_dataset(
        args.dataset_file, args.assets_root_path
    ) or {}
    task_profile = load_task_profile(args.task_profile)
    dataset_assets.update(task_profile.get("assets_instance_paths", {}))
    assets_instance_paths = resolve_assets(
        args.task,
        cli_assets=parse_asset_args(args.asset),
        dataset_paths=dataset_assets,
    )
    if not assets_instance_paths:
        raise ValueError("Supply recorded asset paths or --asset NAME=PATH for this task")
    
    observation_modalities = [modality.strip() for modality in args.observation_modalities.split(',')]
    # Create the task environment with proper configuration for replay
    # Create environment in replay mode
    task_env = create_task_environment(
        task_name=args.task,
        assets_instance_paths=assets_instance_paths,
        config_overrides=task_profile.get("config_overrides", {}),
        objects_randomization=None,
        init_joint_pos_randomization=0.0,
        mode="replay",  # Replay mode
        num_envs=args.batch_size,
        device=args.device,  # matches the launched app device (cpu by default for replay)
        observation_modalities=observation_modalities,
        enable_self_collisions=False,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        image_downsample_factor=args.image_downsample_factor,
        task_description=args.task_description,
        enable_domain_randomization=args.enable_domain_randomization,
        hdris_path=args.hdris_path,
        materials_path=args.materials_path,
        material_replacement=args.material_replacement,
        material_properties=args.material_properties,
        discard_first_n_frames=args.discard_first_n_frames,
        discard_last_n_frames=args.discard_last_n_frames,
        enable_gripper_grasp_clamp=args.enable_gripper_clamp,
        disable_default_recorder=True,
    )
    if args.diagnostics_only:
        resolved_robot = task_env.cfg._robot_spec
        for side in ("left", "right"):
            gains = resolved_robot.controller_gains(side)
            print("[DIAG] Resolved controller", side, json.dumps(gains), flush=True)
            # YAM has one articulation per arm; a whole-body robot (D1) has one for everything.
            entity = f"{side}_arm"
            if entity not in task_env.scene.keys():
                entity = resolved_robot.raw["asset"]["scene_entity"]
            arm = task_env.scene[entity]
            for field in ("joint_stiffness", "joint_damping"):
                value = getattr(arm.data, field, None)
                if value is not None:
                    print("[DIAG] Active", side, field, value[0].cpu().tolist(), flush=True)
    # Replay exports LeRobot observations, so disable the Mimic HDF5 recorder.
    disable_replay_hdf5_recording(task_env)

    # Load dataset
    dataset_file_handler = HDF5DatasetFileHandler()
    dataset_file_handler.open(args.dataset_file)
    episode_count = dataset_file_handler.get_num_episodes()
    
    if episode_count == 0:
        raise ValueError(f"No episodes in {args.dataset_file}")
    
    print(f"[INFO] Found {episode_count} episodes in dataset")
    
    # Determine which episodes to replay
    if args.episode_ids is None:
        # Replay all episodes
        episode_ids_to_replay = list(range(episode_count))
        print(f"[INFO] Replaying all {episode_count} episodes")
    else:
        # Replay specified episodes
        episode_ids_to_replay = args.episode_ids
        available_episodes = list(range(episode_count))
        invalid_episodes = [ep_id for ep_id in episode_ids_to_replay if ep_id not in available_episodes]
        if invalid_episodes:
            raise ValueError(f"Invalid episode indices {invalid_episodes}, expected 0 through {episode_count - 1}")
        print(f"[INFO] Replaying specified episodes: {episode_ids_to_replay}")
    
    # Create task environment
    print(f"[INFO] Creating task environment: {args.task}")
    
    if not args.diagnostics_only:
        # Configure the LeRobot recorder (replay always saves observations).
        output_name = os.path.basename(args.output_root)
        task_env.configure_for_lerobot_recording(
            output_dir=args.output_root,
            repo_id=f"local/{output_name}",
            fps=args.fps,
            task_name=args.task_description or args.task,
            resume=args.resume,
        )
        print(f"[INFO] LeRobot recorder configured")

    # Get episode names
    episode_names = list(dataset_file_handler.get_episode_names())
    if args.resume:
        if args.batch_size <= 1 or not args.state_render_only or args.replay_mode != "state":
            raise ValueError("--resume requires batched state-render-only replay")
        recorder = task_env.lerobot_recorder
        validate_replay_prefix(Path(args.output_root), dataset_file_handler, episode_names,
                              episode_ids_to_replay, recorder.episode_count,
                              args.discard_first_n_frames, args.discard_last_n_frames, args.max_steps)
        # Complete pending encodes from durable PNGs before rendering new episodes.
        for episode_index in range(recorder.episode_count):
            recorder._encode_replay_episode_and_cleanup(episode_index)
        episode_ids_to_replay = episode_ids_to_replay[recorder.episode_count:]
        print(f"[INFO] Preserved {recorder.episode_count} episodes; replaying {len(episode_ids_to_replay)} remaining")
    cameras = [sensor for sensor in task_env.scene.sensors.values() if isinstance(sensor, Camera)]
    # LeRobot recommends four PNG writers per camera. Flushes below bound their
    # queue, so high-resolution replay need not serialize four camera streams.
    if not args.diagnostics_only:
        task_env.lerobot_recorder.dataset.stop_image_writer()
        task_env.lerobot_recorder.dataset.start_image_writer(
            num_processes=0, num_threads=max(4, 4 * len(cameras)),
        )

    replayed_count = 0
    if args.batch_size > 1:
        if task_env.num_envs != args.batch_size:
            raise RuntimeError(f"Requested {args.batch_size} replay environments, created {task_env.num_envs}")
        replayed_count = replay_state_batches(
            task_env, simulation_app, dataset_file_handler, episode_names,
            episode_ids_to_replay, cameras, reset_scene_to_state_safe,
            seed=args.seed, max_steps=args.max_steps,
            max_pending_images=args.replay_max_pending_images,
            max_pending_video_encodes=args.replay_max_pending_video_encodes,
            manifest_path=Path(args.output_root) / "meta" / "replay_sources.jsonl",
        )
        episode_ids_to_replay = []
    with contextlib.suppress(KeyboardInterrupt) and torch.inference_mode():
        for episode_id in episode_ids_to_replay:
            print(f"\n[INFO] Replaying episode {episode_id}...")
            
            # Load episode data
            episode_data = dataset_file_handler.load_episode(episode_names[episode_id], task_env.device)
            task_env.reset(
                seed=args.seed + episode_id,
                warm_up=False,
            )
            # Reset automatically opens a LeRobot session. Preparation is not
            # part of the episode, so do not buffer its camera frames.
            if not args.diagnostics_only:
                task_env.lerobot_recorder._recording_active = False
            task_env._recording_active = False
            env_ids = torch.tensor([0], device=task_env.device, dtype=torch.int64)
            trace_stream = None
            if args.diagnostics_dir:
                args.diagnostics_dir.mkdir(parents=True, exist_ok=True)
                trace_stream = (args.diagnostics_dir / f"episode_{episode_id:06d}.jsonl").open("w")
            step_count = 0
            timeline = ReplayTimeline(episode_data)
            for pre_action_state, next_action in timeline.steps(args.replay_mode):
                if not simulation_app.is_running():
                    break
                if pre_action_state is not None:
                    if args.replay_mode == "action":
                        restore_action_initial_state(task_env.scene, pre_action_state, env_ids)
                    else:
                        reset_scene_to_state_safe(task_env.scene, pre_action_state, env_ids, is_relative=False)
                    refresh_replay_observations(
                        task_env, cameras, env_ids, num_renders=4 if step_count == 0 else 1,
                    )
                    if trace_stream:
                        trace_stream.write(json.dumps({"initial_errors": state_errors(
                            task_env.scene.get_state(is_relative=False), pre_action_state
                        )}) + "\n")
                if step_count == 0 and not args.diagnostics_only:
                    task_env.start_lerobot_recording()
                    # LeRobot has its own recording flag. Do not also buffer
                    # an unused HDF5 copy of all RGB observations.
                    task_env._recording_active = False

                if isinstance(next_action, torch.Tensor):
                    if next_action.dim() == 1:
                        next_action = next_action.unsqueeze(0)
                    # Grasp clamping may mutate the action; preserve source data.
                    next_action = next_action.to(task_env.device).clone()
                else:
                    next_action = torch.as_tensor(next_action, device=task_env.device).unsqueeze(0)
                
                if args.state_render_only:
                    # The HDF5 already contains the simulator trajectory. Record the
                    # freshly rendered observation paired with its source action directly;
                    # executing the action here would recreate runtime grasp joints and
                    # could reinitialize wrist-camera render products.
                    frame = recorded_observations(task_env.obs_buf, [episode_data], [0], step_count)
                    task_env.lerobot_recorder.record_frame(frame, next_action)
                    obs_dict = task_env.obs_buf
                    terminated = torch.zeros(1, dtype=torch.bool, device=task_env.device)
                    truncated = torch.zeros_like(terminated)
                    info = {}
                else:
                    obs_dict, reward, terminated, truncated, info = task_env.step(next_action)
                if trace_stream and not args.state_render_only:
                    actual_state = task_env.scene.get_state(is_relative=False)
                    expected_state = timeline.after_action(step_count) or {}
                    arm_joint_abs_errors = {}
                    for arm_name in ("left_arm", "right_arm"):
                        if (arm_name not in actual_state.get("articulation", {})
                                or arm_name not in expected_state.get("articulation", {})):
                            continue
                        actual_joint = actual_state["articulation"][arm_name]["joint_position"]
                        expected_joint = expected_state["articulation"][arm_name]["joint_position"]
                        arm_joint_abs_errors[arm_name] = (
                            (actual_joint[0, :6] - expected_joint[0, :6]).abs().cpu().tolist()
                        )
                    trace_stream.write(json.dumps({
                        "frame": step_count,
                        "success": bool(info["success"][0]),
                        "reward": float(reward[0]),
                        "errors": state_errors(actual_state, expected_state),
                        "arm_joint_abs_errors_rad": arm_joint_abs_errors,
                        "terminated": bool(terminated.any() or truncated.any()),
                        # per-stage flags of tasks that report them (D1 coffee pour)
                        "stages": {key.removeprefix("stage_"): bool(value[0])
                                   for key, value in info.items() if key.startswith("stage_")},
                    }) + "\n")
                if args.replay_mode == "action" and bool(terminated.any() or truncated.any()):
                    raise RuntimeError(f"Action replay reset unexpectedly at step {step_count}")
                # Physical replay records inside step(); render-only replay records above.

                step_count += 1
                # Keep full-resolution camera recording bounded in memory.
                if step_count % 30 == 0 and not args.diagnostics_only:
                    task_env.lerobot_recorder.flush_replay_frames(
                        wait_for_images=False,
                        max_pending_images=args.replay_max_pending_images,
                    )
                
                # Print progress
                if step_count % 100 == 0:  # Print every 100 steps
                    print(f"[INFO] Episode {episode_id} - Step {step_count}")
                    if trace_stream:
                        trace_stream.flush()
                if args.max_steps is not None and step_count >= args.max_steps:
                    break
              
            print(f"[INFO] Episode {episode_id} completed - {step_count} steps")
            if args.state_render_only:
                print(f"[INFO] Episode {episode_id} final task success: not evaluated (render-only replay)")
            else:
                print(f"[INFO] Episode {episode_id} final task success: {task_env.get_task_success().tolist()}")
            if hasattr(task_env, "stage_success"):
                print(f"[INFO] Episode {episode_id} final stages: {task_env.stage_success.tolist()}")
            if trace_stream:
                trace_stream.close()

            # Export this episode now (videos encoded later at consolidation).
            if not args.diagnostics_only:
                task_env.lerobot_recorder.save_streamed_replay_episode(
                    max_pending_video_encodes=args.replay_max_pending_video_encodes,
                )
            replayed_count += 1
            # task_env.reset_task()
    
    
    if not args.diagnostics_only:
        # Consolidate LeRobot dataset
        print(f"\n[INFO] Consolidating LeRobot dataset (encoding videos, computing stats)...")
        task_env.consolidate_lerobot_dataset(run_compute_stats=True)
        if args.remove_stats:
            stats_file = Path(args.output_root) / "meta" / "stats.json"
            if stats_file.exists():
                backup_stats_file = stats_file.with_name("_stats.json")
                stats_file.replace(backup_stats_file)
                print(f"[INFO] Renamed {stats_file} to {backup_stats_file} to force recomputation")
        task_env.close_lerobot_recorder()

    # Clean up
    dataset_file_handler.close()
    task_env.close()
    
    print(f"\n[INFO] ✅ Replay completed successfully!")
    print(f"[INFO] Replayed {replayed_count} episodes")
    
    if not args.diagnostics_only:
        print(f"[INFO] LeRobot dataset saved to: {args.output_root}/")
    else:
        print(f"[INFO] Physics diagnostics saved to: {args.diagnostics_dir}")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        simulation_app.close(exit_code=1)
        raise
    simulation_app.close()
