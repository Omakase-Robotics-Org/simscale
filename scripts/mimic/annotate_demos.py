r"""Mark the subtask boundaries of recorded demonstrations for DexMimicGen.

Replay restores the available source states and steps the recorded actions so
the task can measure contacts and motion. Automatic annotation records the
task's subtask signals. In manual mode, an operator marks boundaries in Kit.
The output HDF5 contains the annotated episodes. Set a seed to repeat the
environment's randomization when regenerating labels.

From the repository root::

    uv run scripts/mimic/annotate_demos.py --task PutPotOnCooktop-Mimic-v0 \
        --input_file /path/to/teleop.hdf5 --output_file /path/to/annotated.hdf5 \
        --assets_root_path /path/to/objects --auto --seed 42 --headless
"""

import argparse
import os
import sys
from pathlib import Path

from simscale.configs import resolve_device
from simscale.configs.profile import load_task_profile
from simscale.envs.launcher import add_simulation_args, launch_app

# Parse arguments before launching IsaacLab
parser = argparse.ArgumentParser(description="Annotate demonstrations for MimicGen data generation.")
parser.add_argument("--task", type=str, required=True, 
                    help="Name of the Mimic task (e.g., PutPotOnCooktop-Mimic-v0)")
parser.add_argument("--input_file", type=str, required=True,
                    help="Path to input HDF5 dataset with teleoperation recordings")
parser.add_argument("--output_file", type=str, required=True,
                    help="Path to output HDF5 dataset with annotations")
parser.add_argument("--auto", action="store_true", default=False,
                    help="Automatically annotate subtasks using get_subtask_term_signals()")
parser.add_argument("--seed", type=int, help="Seed environment creation and reset randomization for repeatable annotations.")
parser.add_argument("--assets_root_path", type=str, default=None,
                    help="Objects directory containing the category and instance paths saved in the recording.")
parser.add_argument("--task_profile", type=Path,
                    help="Explicit matched assets_instance_paths/config_overrides JSON for a tuned source")

# IsaacLab arguments
add_simulation_args(parser)
parser.set_defaults(device=None)
args = parser.parse_args()
if not args.auto and (args.headless or (args.visualizer is not None and "kit" not in args.visualizer)):
    parser.error("Manual annotation requires the Kit window. Use --auto for headless annotation.")
if not os.path.isfile(args.input_file):
    parser.error(f"Input file not found: {args.input_file}")
if Path(args.output_file).with_suffix(".hdf5").exists():
    parser.error(f"Annotation output already exists: {args.output_file}. Choose a new filename.")
args.device = resolve_device(args.task, "replay", args.device)

# Launch IsaacLab
simulation_app = launch_app(args)

"""Rest of the imports after IsaacLab launch."""

import contextlib
import torch

from isaaclab.envs import ManagerBasedRLMimicEnv
from isaaclab.utils.datasets import EpisodeData, HDF5DatasetFileHandler

# Import task environments to trigger registration
import simscale.envs.tasks
import simscale.envs.mimic

from simscale.utils.replay import ReplayTimeline
from simscale.utils.recorders import configure_annotation_recorder
from simscale.utils.task_creation import create_task_environment
from simscale.utils.assets import load_assets_instance_paths_from_dataset
from simscale.datasets.metadata import copy_dataset_metadata

# Global state for manual annotation
is_paused = False
current_action_index = 0
marked_subtask_action_indices = []
skip_episode = False


def play_cb():
    """Resume replay (keyboard callback for manual annotation)."""
    global is_paused
    is_paused = False


def pause_cb():
    """Pause replay (keyboard callback for manual annotation)."""
    global is_paused
    is_paused = True


def skip_episode_cb():
    """Skip the current episode (keyboard callback for manual annotation)."""
    global skip_episode
    skip_episode = True


def mark_subtask_cb():
    """Mark a subtask boundary at the current action index (keyboard callback)."""
    global current_action_index, marked_subtask_action_indices
    marked_subtask_action_indices.append(current_action_index)
    print(f"Marked subtask signal at action index: {current_action_index}")


# Replay source states and actions to record subtask signals.

def replay_episode(env, episode: EpisodeData, success_term=None) -> bool:
    """Replay an episode using its saved states and actions.
    
    Restore the source pose before applying each action. Saved policy joint
    positions determine whether each episode stores pre-step or post-step states.

    Args:
        env (ManagerBasedRLMimicEnv): The environment to replay the episode in.
        episode (EpisodeData): The recorded episode data to replay.
        success_term: Optional termination term to check for task success.

    Returns:
        bool: True if replay completed and no supplied success check reported failure.
    """
    global current_action_index, skip_episode, is_paused
    
    timeline = ReplayTimeline(episode)
    initial_state = timeline.before_action(0)

    # Check if states are available for state-based replay
    has_states = "states" in episode.data
    if not has_states:
        print("[WARNING] No states found in episode - falling back to action-only replay")
        print("[WARNING] This may cause trajectory divergence due to physics non-determinism")
    
    # Reset the task as well as the simulator to clear the previous episode's stage flags.
    env.sim.reset()
    env.reset()
    if env.recorder_manager is not None:
        env.recorder_manager.reset()
    
    # Set initial state
    env_ids = torch.tensor([0], device=env.device, dtype=torch.int64)
    env.scene.reset_to(initial_state, env_ids, is_relative=False)
    # Source snapshots do not include sensor history. Discard the previous
    # episode's contacts before the pre-step recorder evaluates the first grasp.
    for sensor in env.scene.sensors.values():
        sensor.reset(env_ids)
    env.sim.forward()
    if hasattr(env, 'reset_subtask_latch_states'):
        env.reset_subtask_latch_states(env_ids=None)
    env.obs_buf = env.observation_manager.compute(update_history=False)

    # replay_episode() resets the recorder above, which also clears the initial
    # state captured by env.reset(). Record the actual source initial state again.
    if env.recorder_manager is not None:
        env.recorder_manager.record_post_reset(env_ids)
    
    first_action = True
    for action_index, next_action in enumerate(episode.data["actions"]):
        pre_action_state = timeline.before_action(action_index) if has_states and action_index else None
        current_action_index = action_index
        
        # Handle pause for manual annotation
        if first_action:
            first_action = False
        else:
            while is_paused or skip_episode:
                env.sim.render()
                if skip_episode:
                    return False
        
        # Restore the source state before this action. Refresh articulation
        # kinematics and pre-step observations while retaining contacts from
        # the preceding physics step for the subtask signals.
        if pre_action_state is not None:
            env.scene.reset_to(pre_action_state, env_ids, is_relative=False)
            env.sim.forward()
            env.obs_buf = env.observation_manager.compute(update_history=False)
        
        # Prepare action tensor
        if isinstance(next_action, torch.Tensor):
            if next_action.dim() == 1:
                next_action = next_action.unsqueeze(0)
            action_tensor = next_action.to(env.device).clone()
        else:
            action_tensor = torch.tensor(next_action, device=env.device, dtype=torch.float32).unsqueeze(0)
        
        # Step the environment (triggers recorder hooks to capture datagen info)
        env.step(action_tensor)
        
        if (action_index + 1) % 1000 == 0:
            print(f"\tReplayed {action_index + 1} actions", flush=True)
    
    # Check success if term provided
    if success_term is not None:
        try:
            result = success_term.func(env, **success_term.params)
            if not bool(result[0]):
                return False
        except Exception as e:
            print(f"[WARNING] Failed to check success term: {e}")
            # Subtask annotation can proceed without a task-level success check.
    
    return True


def annotate_episode_auto(env, episode: EpisodeData, success_term=None) -> bool:
    """Annotates an episode in automatic mode.
    
    Uses get_subtask_term_signals() to automatically detect subtask boundaries.

    Args:
        env (ManagerBasedRLMimicEnv): The environment to replay the episode in.
        episode (EpisodeData): The recorded episode data to replay.
        success_term: Optional termination term to check for task success.

    Returns:
        bool: True if the episode was successfully annotated.
    """
    global skip_episode
    skip_episode = False
    
    is_episode_annotated_successfully = replay_episode(env, episode, success_term)
    
    if skip_episode:
        print("\tSkipping the episode.")
        return False
    
    if not is_episode_annotated_successfully:
        print("\tThe final task was not completed.")
        return False
    
    # Check if all subtask term signals were detected during replay
    if env.recorder_manager is None:
        print("\t[ERROR] Recorder manager is None")
        return False
    
    try:
        annotated_episode = env.recorder_manager.get_episode(0)
        
        # Check if datagen_info was recorded
        if "obs" not in annotated_episode.data:
            print("\t[ERROR] No observations recorded")
            return False
        
        if "datagen_info" not in annotated_episode.data["obs"]:
            print("\t[ERROR] No datagen_info recorded - recorder may not be set up correctly")
            return False
        
        if "subtask_term_signals" not in annotated_episode.data["obs"]["datagen_info"]:
            print("\t[ERROR] No subtask_term_signals recorded")
            return False
        
        subtask_term_signal_dict = annotated_episode.data["obs"]["datagen_info"]["subtask_term_signals"]

        # Mimic splits each arm at a rising edge for every non-final subtask.
        required_boundaries = {
            subtask.subtask_term_signal
            for subtasks in env.cfg.subtask_configs.values()
            for subtask in subtasks[:-1]
            if subtask.subtask_term_signal is not None
        }
        for signal_name in required_boundaries:
            flags = torch.as_tensor(subtask_term_signal_dict[signal_name]).bool().flatten()
            if not torch.any(~flags[:-1] & flags[1:]):
                print(f'\tMissing rising edge for subtask "{signal_name}".')
                return False
        for signal_name, signal_flags in subtask_term_signal_dict.items():
            signal_flags = torch.as_tensor(signal_flags, device=env.device)
            if not torch.any(signal_flags):
                is_episode_annotated_successfully = False
                print(f'\tDid not detect completion for subtask "{signal_name}".')
    
    except Exception as e:
        print(f"\t[ERROR] Failed to check annotations: {e}")
        return False
    
    return is_episode_annotated_successfully


def annotate_episode_manual(env, episode: EpisodeData, success_term, subtask_term_signal_names: dict) -> bool:
    """Annotates an episode in manual mode.
    
    The user presses 'S' to mark subtask boundaries during replay.

    Args:
        env (ManagerBasedRLMimicEnv): The environment to replay the episode in.
        episode (EpisodeData): The recorded episode data to replay.
        success_term: Termination term to check for task success.
        subtask_term_signal_names (dict): Mapping from eef name to the list of
            subtask signal names to annotate for that eef.

    Returns:
        bool: True if the episode was successfully annotated.
    """
    global is_paused, marked_subtask_action_indices, skip_episode
    
    subtask_term_signal_action_indices = {}
    
    for eef_name, eef_subtask_term_signal_names in subtask_term_signal_names.items():
        if len(eef_subtask_term_signal_names) == 0:
            continue
        
        while True:
            is_paused = True
            skip_episode = False
            
            print(f'\tPlaying episode for subtask annotations for eef "{eef_name}".')
            print(f"\tSubtask signals to annotate: {eef_subtask_term_signal_names}")
            print('\n\tPress "N" to begin.')
            print('\tPress "B" to pause.')
            print('\tPress "S" to annotate subtask signals.')
            print('\tPress "Q" to skip the episode.\n')
            
            marked_subtask_action_indices = []
            task_success_result = replay_episode(env, episode, success_term)
            
            if skip_episode:
                print("\tSkipping the episode.")
                return False
            
            print(f"\tSubtasks marked at action indices: {marked_subtask_action_indices}")
            
            if task_success_result and len(eef_subtask_term_signal_names) == len(marked_subtask_action_indices):
                print(f'\tAll {len(eef_subtask_term_signal_names)} subtask signals for eef "{eef_name}" were annotated.')
                for i, signal_name in enumerate(eef_subtask_term_signal_names):
                    subtask_term_signal_action_indices[signal_name] = marked_subtask_action_indices[i]
                break
            
            if not task_success_result:
                print("\tThe final task was not completed.")
                return False
            
            print(f"\tOnly {len(marked_subtask_action_indices)} out of {len(eef_subtask_term_signal_names)} signals annotated.")
            print(f'\tThe episode will be replayed for re-marking.\n')
    
    # Add manual annotations to episode data
    if env.recorder_manager is None:
        print("\t[ERROR] Recorder manager is None")
        return False
    
    try:
        annotated_episode = env.recorder_manager.get_episode(0)
        num_actions = len(episode.data.get("actions", []))
        
        # The recorder already holds the whole episode. Store one flag per action,
        # using the same time axis as the automatically recorded signals.
        steps = torch.arange(num_actions, device=env.device)
        annotated_episode.data["obs"]["datagen_info"]["subtask_term_signals"] = {
            name: steps >= boundary for name, boundary in subtask_term_signal_action_indices.items()
        }
    
    except Exception as e:
        print(f"\t[ERROR] Failed to add annotations: {e}")
        return False
    
    return True


# ============================================================================
# Main Function
# ============================================================================

def main():
    """Replay source states and save each episode with its arm-specific subtask labels."""
    global is_paused
    
    print("=" * 80)
    print("MIMICGEN DEMONSTRATION ANNOTATION")
    print("=" * 80)
    print(f"Task: {args.task}")
    print(f"Input: {args.input_file}")
    print(f"Output: {args.output_file}")
    print(f"Auto mode: {args.auto}")
    print("=" * 80)
    
    # Load dataset
    dataset_file_handler = HDF5DatasetFileHandler()
    dataset_file_handler.open(args.input_file)
    episode_count = dataset_file_handler.get_num_episodes()
    
    if episode_count == 0:
        dataset_file_handler.close()
        print("[ERROR] No episodes found in dataset.")
        return 0
    
    print(f"[INFO] Found {episode_count} episodes in dataset")
    
    # Load asset paths from dataset
    assets_instance_paths = load_assets_instance_paths_from_dataset(args.input_file, args.assets_root_path)
    task_profile = load_task_profile(args.task_profile)
    if task_profile.get("assets_instance_paths"):
        assets_instance_paths = dict(assets_instance_paths or {}, **task_profile["assets_instance_paths"])
    if assets_instance_paths is None:
        print("[ERROR] Could not load asset paths from dataset")
        return 0
    
    # Create output directory
    output_dir = os.path.dirname(args.output_file)
    if not output_dir:
        output_dir = "."
    output_filename = os.path.splitext(os.path.basename(args.output_file))[0]
    if output_dir != "." and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Create environment via the standard path (handles contact sensors, asset
    # paths, termination disabling, etc. generically for any task).
    print(f"[INFO] Creating environment: {args.task}")
    env = create_task_environment(
        task_name=args.task,
        assets_instance_paths=assets_instance_paths,
        config_overrides=task_profile.get("config_overrides", {}),
        mode="replay",  # replay mode: num_envs=1, terminations disabled
        device=args.device,
        seed=args.seed,
    )


    # Replace the default recorder with annotation-specific one
    configure_annotation_recorder(env, output_dir, output_filename, args.auto)
    
    # Verify environment is Mimic-compatible
    if not isinstance(env, ManagerBasedRLMimicEnv):
        print(f"[ERROR] Environment is not MimicGen-compatible. Got {type(env)}")
        return 0
    
    # Verify get_subtask_term_signals is implemented for auto mode
    if args.auto:
        if env.get_subtask_term_signals.__func__ is ManagerBasedRLMimicEnv.get_subtask_term_signals:
            print("[ERROR] Environment does not implement get_subtask_term_signals()")
            print("[ERROR] Automatic annotation requires this method. Use manual mode instead.")
            return 0
    
    # Get subtask term signal names for manual annotation
    subtask_term_signal_names = {}
    if not args.auto:
        for eef_name, eef_subtask_configs in env.cfg.subtask_configs.items():
            subtask_term_signal_names[eef_name] = [
                subtask_config.subtask_term_signal 
                for subtask_config in eef_subtask_configs
                if subtask_config.subtask_term_signal is not None
            ]
        print(f"[INFO] Manual annotation mode - signals to annotate: {subtask_term_signal_names}")
    
    # Setup keyboard controls for manual annotation
    if not args.auto and not args.headless:
        from isaaclab.devices import Se3Keyboard, Se3KeyboardCfg
        keyboard = Se3Keyboard(Se3KeyboardCfg(pos_sensitivity=0.1, rot_sensitivity=0.1))
        keyboard.add_callback("N", play_cb)
        keyboard.add_callback("B", pause_cb)
        keyboard.add_callback("Q", skip_episode_cb)
        keyboard.add_callback("S", mark_subtask_cb)
        keyboard.reset()
        print("[INFO] Keyboard controls: N=play, B=pause, S=mark subtask, Q=skip")
    
    # Reset environment
    env.reset()
    
    # Annotate episodes
    exported_count = 0
    processed_count = 0
    
    with contextlib.suppress(KeyboardInterrupt) and torch.inference_mode():
        for episode_index, episode_name in enumerate(dataset_file_handler.get_episode_names()):
            processed_count += 1
            print(f"\n[INFO] Annotating episode #{episode_index} ({episode_name})")
            
            episode = dataset_file_handler.load_episode(episode_name, env.device)
            
            # Annotate based on mode
            if args.auto:
                is_annotated = annotate_episode_auto(env, episode, success_term=None)
            else:
                is_annotated = annotate_episode_manual(env, episode, success_term=None, 
                                                        subtask_term_signal_names=subtask_term_signal_names)
            
            if is_annotated and not skip_episode:
                # Set success flag and export
                if env.recorder_manager is not None:
                    env.recorder_manager.set_success_to_episodes(
                        None, torch.tensor([[True]], dtype=torch.bool, device=env.device)
                    )
                    env.recorder_manager.export_episodes()
                exported_count += 1
                print(f"\t✓ Exported annotated episode.")
            else:
                print(f"\t✗ Skipped exporting episode.")
    
    print(f"\n{'='*80}")
    print(f"[INFO] Annotation complete!")
    print(f"[INFO] Exported {exported_count}/{processed_count} annotated episodes")
    print(f"[INFO] Output saved to: {output_dir}/{output_filename}.hdf5")
    print(f"{'='*80}")
    
    # Copy metadata from input dataset to output dataset
    output_file_path = os.path.join(output_dir, f"{output_filename}.hdf5")
    if os.path.exists(output_file_path):
        print(f"\n[INFO] Copying metadata from input to output dataset...")
        copy_dataset_metadata(args.input_file, output_file_path, asset_paths=assets_instance_paths)
    else:
        print(f"[WARNING] Output file not found, skipping metadata copy: {output_file_path}")
    
    # Fail before environment teardown. In this Isaac runtime ``env.close()`` may
    # end the process, so status handling placed after it is not reliable.
    dataset_file_handler.close()
    if exported_count == 0:
        print(
            "[ERROR] Annotation exported zero episodes. The output cannot be used "
            "for MimicGen generation; review the missing-signal messages above."
        )
        # Raising SystemExit here leaves non-daemon Kit threads alive in some
        # Isaac versions. The dataset handler is already closed, so flush the
        # diagnostic and terminate this failed CLI run deterministically.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)

    # Cleanup
    env.close()
    
    return exported_count


if __name__ == "__main__":
    try:
        if main() == 0:
            sys.exit(1)
    finally:
        simulation_app.close()
