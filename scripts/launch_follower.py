r"""Run the simulation follower for JoyLo or YAM Leader teleoperation.

The follower applies leader targets at the environment step rate. Starting a
recording captures the current scene. Saving writes the buffered episode to HDF5.

From the repository root, pass one ``--asset`` per scene object.

  uv run --locked scripts/launch_follower.py \
    --task PutPotOnCooktop-v0 \
    --asset pot=/path/to/pot \
    --asset cooktop=/path/to/cooktop \
    --port 11333 \
    --demos_per_asset 3 \
    --data_output_dir /path/to/datasets \
    --data_output_filename "teleoperation_$(date +%Y%m%d_%H%M%S)" \
    --enable_cameras
"""

import argparse
from contextlib import ExitStack
import os
import time

from simscale.envs.launcher import add_simulation_args, launch_app

from simscale import ROOT_DIR
from simscale.configs import parse_asset_args, resolve_assets, resolve_device

parser = argparse.ArgumentParser(description="Run the Isaac Lab simulation follower for bimanual YAM teleoperation.")
parser.add_argument("--task", type=str, default="PutPotOnCooktop-v0", help="Task environment to use")
parser.add_argument("--asset", action="append", default=[], metavar="NAME=PATH",
                    help="Object asset instance dir, e.g. --asset pot=/path/to/pot "
                         "(repeatable, one per object). Overrides objects.<name>.asset in the task YAML.")
parser.add_argument("--port", type=int, default=11333, help="Port for bimanual RPC server")

# Task environment arguments
parser.add_argument("--demos_per_asset", type=int, default=3,
                    help="Number of demonstrations to collect per asset (default: %(default)s)")
parser.add_argument("--init_joint_pos_randomization", type=float, default=0.0,
                    help="Per-reset arm joint randomization range (+/- radians). Default 0 (no randomization).")
parser.add_argument("--data_output_dir", type=str,
                    default=os.path.join(ROOT_DIR, "recorded_data"),
                    help="Directory to save collected data")
parser.add_argument("--data_output_filename", type=str, default="teleoperation_data",
                    help="Base filename for recorded data (without extension)")
parser.add_argument("--enable_pose_schedule", action="store_true", default=False,
                    help="Enable pose schedule for teleoperation (uses schedule defined in task config)")
parser.add_argument("--enable_gripper_clamp", action="store_true", default=False,
                    help="Enable gripper grasp protection: clamp gripper command when grasp detected to prevent over-closing")
parser.add_argument("--disable_grasp_ray_viz", action="store_true", default=False,
                    help="Disable the green/red grasp-ray visualization drawn between the gripper "
                         "fingertips during teleoperation (an on-screen beam hinting that closing "
                         "the gripper is likely to grasp an object; on by default)")
add_simulation_args(parser)
# Resolve the same task-specific device for Kit and the environment.
parser.set_defaults(device=None)
args = parser.parse_args()
args.device = resolve_device(args.task, "teleoperation", args.device)
simulation_app = launch_app(args)

from simscale.teleoperation import TeleopManagerWrapper, BimanualRPCServer
from simscale.utils.perception import (
    setup_real_camera_viewports_from_scene,
)
from simscale.utils.task_creation import create_task_environment
from simscale.teleoperation.portal_server import PortalSimServer, apply_teleop_render_optimizations


def main(resources):
    """Create the teleoperation environment, start the RPC server, and run the control loop."""
    assets_instance_paths = resolve_assets(
        args.task,
        cli_assets=parse_asset_args(args.asset),
    )
    if not assets_instance_paths:
        raise SystemExit(
            "No object assets specified. Pass --asset pot=/path/to/instance "
            "(one per object), or set objects.<name>.asset in the task YAML."
        )

    task_env = create_task_environment(
        task_name=args.task,
        assets_instance_paths=assets_instance_paths,
        init_joint_pos_randomization=args.init_joint_pos_randomization,
        mode="teleoperation",
        device=args.device,
        enable_pose_schedule=args.enable_pose_schedule,
        enable_self_collisions=False,
        enable_gripper_grasp_clamp=args.enable_gripper_clamp,
        enable_grasp_ray_viz=not args.disable_grasp_ray_viz,
    )

    resources.callback(task_env.close)

    # A pose schedule sets the collection target to one demonstration per pose.
    demos_per_asset = args.demos_per_asset
    if args.enable_pose_schedule:
        pose_info = task_env.get_pose_schedule_info()
        total_poses = pose_info.get("total_poses", 0)
        if total_poses > 0:
            demos_per_asset = total_poses
            print(f"[INFO] Pose schedule enabled: overriding demos_per_asset to {demos_per_asset} (number of scheduled poses)")
        else:
            print(f"[WARNING] Pose schedule enabled but no poses found, using demos_per_asset={args.demos_per_asset}")

    if args.headless:
        top_viewport = left_wrist_viewport = right_wrist_viewport = None
        print("[INFO] Skipping GUI teleoperation viewports")
    else:
        print(f"[INFO] Setting up camera viewports...")
        time.sleep(1.0)

        # Show the calibrated simulated cameras in the operator viewports.
        top_viewport, left_wrist_viewport, right_wrist_viewport = (
            setup_real_camera_viewports_from_scene(task_env.scene)
        )
        print(f"[INFO] Using built-in D405 cameras for viewports")

        # Fall back to virtual cameras if real cameras are unavailable.
        if (
            top_viewport is None
            and left_wrist_viewport is None
            and right_wrist_viewport is None
        ):
            print(f"[WARNING] No real cameras available, falling back to virtual viewports")
            from simscale.utils.perception import setup_camera_viewports_fallback

            top_viewport, left_wrist_viewport, right_wrist_viewport = (
                setup_camera_viewports_fallback()
            )

    # Isaac Lab stores this Gym ID in the recording's env_args metadata.
    task_env.cfg.env_name = args.task
    print(f"[INFO] Creating TeleopManagerWrapper for data collection...")
    teleop_wrapper = TeleopManagerWrapper(
        task_env=task_env,
        output_dir=args.data_output_dir,
        output_filename=args.data_output_filename,
        demos_per_asset=demos_per_asset,
        flush_every_n_steps=100,
    )

    resources.callback(teleop_wrapper.close)

    teleop_wrapper.set_recording_assets(assets_instance_paths)

    print("[INFO] Creating BimanualRPCServer...")
    rpc_server = BimanualRPCServer(task_env, teleop_wrapper)

    bimanual_server = PortalSimServer(rpc_server, args.port, teleop_wrapper)
    bimanual_server.start_server_thread()
    resources.callback(bimanual_server.close)

    obs_dict, info = task_env.reset()

    apply_teleop_render_optimizations(task_env)

    print(f"[INFO] Setup complete. Task environment loaded:")
    print(f"[INFO] - Environment: {task_env.__class__.__name__}")
    if hasattr(task_env.scene, 'left_arm'):
        print(f"[INFO] - Left arm: {task_env.scene['left_arm']}")
        print(f"[INFO] - Right arm: {task_env.scene['right_arm']}")
    if hasattr(task_env, 'observation_manager'):
        print(f"[INFO] - Observation manager: {len(task_env.observation_manager.group_obs_term_dim)} terms")
    print(f"[INFO] - Recording: {task_env.recorder_manager is not None}")

    print(f"[INFO] Simulation dt: {task_env.physics_dt}")
    print(f"[INFO] Environment step dt: {task_env.step_dt}")
    print(f"[INFO] Bimanual follower running:")
    print(f"[INFO] - Bimanual RPC server on port {args.port} (num_dofs=14)")
    print(
        f"[INFO] - Data collection: "
        f"{args.data_output_dir}/{args.data_output_filename}"
    )
    print(f"[INFO] Ready for leader connections...")

    # Pace physics and recording at the task's environment step rate.
    control_dt = float(task_env.step_dt)

    while simulation_app.is_running():
        tick_start = time.monotonic()
        # A save or reset ends this iteration before another action reaches physics.
        if bimanual_server.process_pending_requests():
            continue

        # Attach measured arm positions and wall time to the step's info dictionary.
        left_action = rpc_server.get_left_joint_pos()
        right_action = rpc_server.get_right_joint_pos()

        metadata = {
            "timestamp": time.time(),
            "physics_dt": float(task_env.physics_dt),
            "step_dt": float(task_env.step_dt),
            "left_arm_joints": left_action.tolist(),
            "right_arm_joints": right_action.tolist()
        }

        obs_dict, reward, terminated, truncated, info = rpc_server.step_with_commands(metadata)

        if terminated.any() or truncated.any():
            obs_dict, info = task_env.reset()
            continue

        remaining = control_dt - (time.monotonic() - tick_start)
        if remaining > 0:
            time.sleep(remaining)

if __name__ == "__main__":
    try:
        with ExitStack() as resources:
            main(resources)
    finally:
        simulation_app.close()
