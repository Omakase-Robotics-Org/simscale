r"""Measure startup time and rollout throughput for a vectorized YAM task.

The benchmark steps the evaluation environment with a deterministic joint
sweep. The reported environment steps/s times ``env.step()`` and excludes
``compute_actions()``; action computation is reported separately. Camera and
observation settings apply to both the warmup and timed steps.

Usage:
  uv run scripts/eval/benchmark_eval_throughput.py \
    --task PutPotOnCooktop-v0 \
    --asset pot=/path/to/pot \
    --asset cooktop=/path/to/cooktop \
    --num_envs 128 \
    --observation_modalities "rgb,proprioception" \
    --enable_cameras \
    --headless
"""

# Simulator-dependent imports must follow launch_app to use Kit's USD runtime.
# ruff: noqa: E402

import argparse
import json
import time
from pathlib import Path

from simscale.envs.launcher import add_simulation_args, launch_app
from simscale.rendering.settings import add_camera_resolution_args

# Isolated observation extraction uses a separate, fixed timing window.
OBS_BENCH_STEPS = 30

parser = argparse.ArgumentParser(description="YAM evaluation-mode throughput benchmark")
parser.add_argument("--num_steps", type=int, default=100, help="Number of timed environment steps")
parser.add_argument("--warmup_steps", type=int, default=10, help="Untimed steps before measurement")
parser.add_argument("--task", type=str, default="PutPotOnCooktop-v0", help="Task environment to benchmark")
parser.add_argument(
    "--asset",
    action="append",
    default=[],
    metavar="NAME=PATH",
    help="Object asset instance dir, e.g. --asset pot=/path/to/pot "
    "(repeatable, one per object). Overrides objects.<name>.asset in the task YAML.",
)
parser.add_argument(
    "--num_envs", type=int, default=None, help="Number of parallel environments (default: the evaluation YAML value)"
)
parser.add_argument(
    "--observation_modalities",
    type=str,
    default="rgb,proprioception",
    help="Comma-separated observation modalities to enable (default: rgb,proprioception)",
)
add_camera_resolution_args(parser)
parser.add_argument(
    "--init_joint_pos_randomization",
    type=float,
    default=0.0,
    help="Per-reset arm joint randomization range (+/- radians)",
)
parser.add_argument(
    "--seed", type=int, default=None, help="Seed environment initialization and reset."
)
parser.add_argument(
    "--capture_frame", type=Path, default=None, help="Save the first environment's top-camera frame after warmup."
)
parser.add_argument(
    "--capture_camera_grid",
    type=Path,
    default=None,
    help="Save the first environment's active camera views side by side after warmup.",
)
parser.add_argument(
    "--static_camera_samples",
    type=int,
    default=0,
    help="Capture this many camera-only frames with physics stopped to check temporal stability.",
)

# Domain randomization
parser.add_argument(
    "--enable_domain_randomization",
    action="store_true",
    default=False,
    help="Enable material and lighting randomization during the benchmark.",
)
parser.add_argument(
    "--hdris_path", type=str, default=None, help="Folder of .hdr files for HDRI lighting randomization"
)
parser.add_argument(
    "--materials_path",
    type=str,
    default=None,
    help="Local materials folder for texture randomization (auto-detected if omitted)",
)
parser.add_argument(
    "--use_unseen_materials",
    action="store_true",
    default=False,
    help="Use the held-out eval material split (out-of-distribution appearance)",
)

# IsaacLab arg passthrough adds --device / --headless / --enable_cameras.
add_simulation_args(parser)
# Defer an omitted device to the task configuration.
parser.set_defaults(device=None)
args = parser.parse_args()
if args.num_steps < 1 or args.warmup_steps < 0 or args.static_camera_samples < 0:
    parser.error("num_steps must be positive; warmup_steps and static_camera_samples must be nonnegative")
if (args.capture_frame is not None or args.capture_camera_grid is not None or args.static_camera_samples) and (
    "rgb" not in {name.strip() for name in args.observation_modalities.split(",")}
):
    parser.error("Camera captures and static noise measurements require RGB observations")

# Resolve the device (explicit --device wins, else the evaluation YAML default,
# cuda) and validate observation modalities BEFORE launching the simulator.
from simscale.configs import (
    parse_asset_args,
    resolve_assets,
    resolve_device,
)
from simscale.configs.schema import validate_observation_modalities

args.device = resolve_device(args.task, "evaluation", args.device)
observation_modalities = [m.strip() for m in args.observation_modalities.split(",")]
validate_observation_modalities(observation_modalities)
args.enable_cameras |= bool({"rgb", "depth", "background_mask"}.intersection(observation_modalities))

# ---- Launch the simulator (timed) -----------------------------------
_t = time.perf_counter()
simulation_app = launch_app(args)
T_APP_LAUNCH = time.perf_counter() - _t

# ---- Post-launch imports (timed) ------------------------------------
_t = time.perf_counter()
import numpy as np
import torch

from simscale.rendering import get_camera_settings
from simscale.robot.yam import ROBOT, YamActionLayout
from simscale.utils.task_creation import create_task_environment

T_IMPORTS = time.perf_counter() - _t


def compute_actions(obs_dict, step_idx, num_envs, device, *, robot_spec=ROBOT):
    """Sweep the arm joints while holding each gripper at its calibrated open position.

    To benchmark a policy, use the observations from the most recent reset or step
    in ``obs_dict["policy"]``. Return a float tensor on ``device`` with shape
    ``(num_envs, 14)``. Each row contains six joint targets in radians and one
    finger target in meters for the left arm, followed by the same for the right.
    """
    sweep = 0.3 * float(np.sin(2.0 * np.pi * step_idx / 50.0))
    action = torch.empty((num_envs, YamActionLayout.DIM), device=device)
    action[:, YamActionLayout.LEFT_ARM] = sweep
    action[:, YamActionLayout.RIGHT_ARM] = sweep
    action[:, YamActionLayout.LEFT_GRIPPER] = robot_spec.finger_open("left")
    action[:, YamActionLayout.RIGHT_GRIPPER] = robot_spec.finger_open("right")
    return action


def _sync(device):
    """Block until queued CUDA work finishes, so timers capture execution, not launch."""
    if isinstance(device, str) and device.startswith("cuda"):
        torch.cuda.synchronize()


def _stats(times_ms):
    """Return mean/median/p95/min/max of a list of millisecond timings."""
    a = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def _capture_cameras(task_env):
    """Save diagnostic images outside the timed window at the native resolution."""
    if args.capture_frame is None and args.capture_camera_grid is None:
        return
    from PIL import Image, ImageDraw

    if args.capture_frame is not None:
        pixels = task_env.scene["top_camera"].data.output["rgb"].torch[0, ..., :3]
        args.capture_frame.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels.cpu().numpy()).save(args.capture_frame)
    if args.capture_camera_grid is not None:
        cameras = [
            (name, task_env.scene[name].data.output["rgb"].torch[0, ..., :3])
            for name in task_env.scene.keys()
            if name.endswith("_camera")
        ]
        if not cameras:
            raise RuntimeError("No active RGB camera outputs are available for the camera grid.")
        grid = Image.new(
            "RGB", (sum(pixels.shape[1] for _, pixels in cameras), max(pixels.shape[0] for _, pixels in cameras) + 24)
        )
        draw = ImageDraw.Draw(grid)
        offset = 0
        for name, pixels in cameras:
            grid.paste(Image.fromarray(pixels.cpu().numpy()), (offset, 24))
            draw.text((offset + 5, 5), name, fill="white")
            offset += pixels.shape[1]
        args.capture_camera_grid.parent.mkdir(parents=True, exist_ok=True)
        grid.save(args.capture_camera_grid)


def _measure_static_camera_noise(task_env, device):
    """Measure frame changes while holding physics fixed, after temporal warmup."""
    cameras = {name: task_env.scene[name] for name in task_env.scene.keys() if name.endswith("_camera")}
    previous = {}
    diffs = {name: [] for name in cameras}
    for sample in range(args.static_camera_samples):
        for camera in cameras.values():
            camera.update(0.0, force_recompute=True)
        _sync(device)
        for name, camera in cameras.items():
            pixels = camera.data.output["rgb"].torch[0, ..., :3].clone()
            if name in previous and sample > args.static_camera_samples // 2:
                diff = (pixels.to(torch.float32) - previous[name].to(torch.float32)).abs().mean()
                diffs[name].append(float(diff.item()))
            previous[name] = pixels
    return {
        "samples": args.static_camera_samples,
        "mean_absolute_rgb_change": {
            name: float(np.mean(values)) if values else None for name, values in diffs.items()
        },
    }


def main():
    """Measure startup, batched environment steps and observation extraction for the chosen task."""
    device = args.device

    # ---- Create the evaluation environment (timed) ------------------
    assets_instance_paths = resolve_assets(args.task, cli_assets=parse_asset_args(args.asset))
    if not assets_instance_paths:
        raise SystemExit(
            "No object assets specified. Pass --asset pot=/path/to/instance (one per object), "
            "or set objects.<name>.asset in the task YAML."
        )

    _t = time.perf_counter()
    task_env = create_task_environment(
        task_name=args.task,
        assets_instance_paths=assets_instance_paths,
        init_joint_pos_randomization=args.init_joint_pos_randomization,
        mode="evaluation",
        observation_modalities=observation_modalities,
        num_envs=args.num_envs,
        device=device,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        image_downsample_factor=args.image_downsample_factor,
        enable_domain_randomization=args.enable_domain_randomization,
        hdris_path=args.hdris_path,
        materials_path=args.materials_path,
        use_unseen_materials=args.use_unseen_materials,
    )
    t_env_creation = time.perf_counter() - _t

    # ---- First reset (timed) ----------------------------------------
    _t = time.perf_counter()
    obs_dict, _ = task_env.reset(seed=args.seed)
    _sync(device)
    t_first_reset = time.perf_counter() - _t

    num_envs = task_env.num_envs
    step_dt = float(task_env.step_dt)  # seconds per control step
    control_hz = 1.0 / step_dt

    # ---- Warmup (untimed) -------------------------------------------
    for i in range(args.warmup_steps):
        action = compute_actions(obs_dict, i, num_envs, device, robot_spec=task_env.robot.spec)
        obs_dict, _, _, _, _ = task_env.step(action)
    _sync(device)
    _capture_cameras(task_env)
    if args.static_camera_samples:
        print(" STATIC_CAMERA_DIFF:", json.dumps(_measure_static_camera_noise(task_env, device)))

    # ---- Timed stepping loop ----------------------------------------
    step_times, action_times = [], []
    for i in range(args.num_steps):
        _sync(device)
        _t = time.perf_counter()
        action = compute_actions(obs_dict, i, num_envs, device, robot_spec=task_env.robot.spec)
        _sync(device)
        action_times.append((time.perf_counter() - _t) * 1e3)

        _sync(device)
        _t = time.perf_counter()
        obs_dict, _, _, _, _ = task_env.step(action)
        _sync(device)
        step_times.append((time.perf_counter() - _t) * 1e3)

    # ---- Isolated observation-extraction micro-benchmark ------------
    # Times the post-render gather of the observation tensors,
    # separate from the physics/render cost inside step().
    obs_times = []
    if hasattr(task_env, "observation_manager"):
        try:
            for _ in range(OBS_BENCH_STEPS):
                _sync(device)
                _t = time.perf_counter()
                task_env.observation_manager.compute()
                _sync(device)
                obs_times.append((time.perf_counter() - _t) * 1e3)
        except Exception as e:
            print(f"[WARNING] observation-extraction micro-benchmark skipped: {e}")

    # ---- Derived throughput numbers ---------------------------------
    s = _stats(step_times)
    achieved_per_env = 1000.0 / s["mean"]  # steps / s / env
    effective = achieved_per_env * num_envs  # env-steps / s
    realtime_factor = achieved_per_env / control_hz

    _print_report(
        device=device,
        num_envs=num_envs,
        control_hz=control_hz,
        step_dt=step_dt,
        t_app=T_APP_LAUNCH,
        t_imports=T_IMPORTS,
        camera_width=task_env.cfg._camera_width,
        camera_height=task_env.cfg._camera_height,
        image_downsample_factor=task_env.cfg._image_downsample_factor,
        t_env=t_env_creation,
        t_reset=t_first_reset,
        step_stats=s,
        action_times=action_times,
        obs_times=obs_times,
        achieved_per_env=achieved_per_env,
        effective=effective,
        realtime_factor=realtime_factor,
    )

    task_env.close()
    simulation_app.close()


def _print_report(
    *,
    device,
    num_envs,
    control_hz,
    step_dt,
    t_app,
    t_imports,
    camera_width,
    camera_height,
    image_downsample_factor,
    t_env,
    t_reset,
    step_stats,
    action_times,
    obs_times,
    achieved_per_env,
    effective,
    realtime_factor,
):
    """Print the human-readable summary, then a compact JSON dump of the same numbers."""
    s = step_stats
    a_mean = float(np.mean(action_times)) if action_times else 0.0
    o_mean = float(np.mean(obs_times)) if obs_times else None
    t_startup_total = t_app + t_imports + t_env + t_reset
    camera = get_camera_settings()

    line = "=" * 60
    print(f"\n{line}")
    print(" YAM Eval Throughput Benchmark")
    print(line)
    print(f" Task            : {args.task}")
    print(f" Device          : {device}        Num envs: {num_envs}")
    print(f" Obs modalities  : {', '.join(observation_modalities)}")
    print(f" Camera renderer : {args.camera_renderer}")
    if args.camera_renderer == "ovrtx":
        print(f" Camera profile  : {camera.render_profile}; layout={args.ovrtx_product_layout}")
    elif args.camera_renderer.startswith("newton_"):
        print(f" Camera profile  : {camera.render_profile}")
    dr = "on" if args.enable_domain_randomization else "off"
    if args.enable_domain_randomization:
        dr += f" (materials={'eval' if args.use_unseen_materials else 'train'} split, hdri={'yes' if args.hdris_path else 'no'})"
    print(f" Domain rand     : {dr}")
    print(
        f" Render          : {camera_width}x{camera_height} -> downsample "
        f"{image_downsample_factor} -> "
        f"{camera_width // image_downsample_factor}x{camera_height // image_downsample_factor}"
    )
    print(" Action source   : builtin joint sweep (action time excluded from environment steps/s)")
    print(f" Window          : {args.num_steps} timed steps (+{args.warmup_steps} warmup)")
    print("-" * 60)
    print(" Startup (one-time)")
    print(f"   App launch ............ {t_app:7.2f} s")
    print(f"   Python imports ........ {t_imports:7.2f} s")
    print(f"   Env creation + scene .. {t_env:7.2f} s")
    print(f"   First reset ........... {t_reset:7.2f} s")
    print(f"   Total ................. {t_startup_total:7.2f} s")
    print("-" * 60)
    print(" Per-step runtime           mean   median    p95     min     max   (ms)")
    print(
        f"   env.step() ........... {s['mean']:7.2f} {s['median']:7.2f} {s['p95']:7.2f} "
        f"{s['min']:7.2f} {s['max']:7.2f}"
    )
    if o_mean is not None:
        print(f"   obs extraction (gather){o_mean:7.2f}   (isolated; subset of env.step)")
    print(f"   action compute ....... {a_mean:7.2f}   (builtin sweep; your policy goes here)")
    print("-" * 60)
    print(" Throughput")
    print(f"   Target control rate ... {control_hz:7.2f} Hz  (dt {step_dt:.5f} s)")
    print(f"   Achieved per-env ...... {achieved_per_env:7.2f} steps/s")
    print(f"   Effective ............. {effective:7.1f} env-steps/s  (x{num_envs} envs)")
    print(f"   Realtime factor ....... {realtime_factor:7.2f}x")
    print(line)

    summary = {
        "task": args.task,
        "device": device,
        "num_envs": num_envs,
        "observation_modalities": observation_modalities,
        "enable_domain_randomization": args.enable_domain_randomization,
        "use_unseen_materials": args.use_unseen_materials,
        "render": {
            "width": camera_width,
            "height": camera_height,
            "image_downsample_factor": image_downsample_factor,
            "camera_renderer": args.camera_renderer,
            "render_profile": None if camera.camera_renderer == "isaac_rtx" else camera.render_profile,
            "ovrtx_antialiasing": args.ovrtx_antialiasing,
            "ovrtx_product_layout": args.ovrtx_product_layout,
        },
        "seed": args.seed,
        "capture_frame": str(args.capture_frame) if args.capture_frame else None,
        "capture_camera_grid": str(args.capture_camera_grid) if args.capture_camera_grid else None,
        "num_steps": args.num_steps,
        "warmup_steps": args.warmup_steps,
        "startup_s": {
            "app_launch": t_app,
            "imports": t_imports,
            "env_creation": t_env,
            "first_reset": t_reset,
            "total": t_startup_total,
        },
        "step_ms": s,
        "obs_extraction_ms_mean": o_mean,
        "action_compute_ms_mean": a_mean,
        "throughput": {
            "control_hz": control_hz,
            "achieved_per_env_steps_s": achieved_per_env,
            "effective_env_steps_s": effective,
            "realtime_factor": realtime_factor,
        },
    }
    print(" JSON:")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
