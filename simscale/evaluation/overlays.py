"""Capture seeded tabletop placements and their world poses for evaluation overlays."""

import argparse
import json
from dataclasses import dataclass, field, fields
from pathlib import Path

from simscale.envs.launcher import add_simulation_args
from simscale.rendering import get_camera_settings


@dataclass
class PlacementCaptureCfg:
    """Evaluation camera and settling settings shared by placement captures."""

    num_episodes: int = 50
    base_seed: int = 0
    stabilization_steps: int = 10
    render_warmup_subframes: int = 2
    camera_width: int | None = None
    camera_height: int | None = None
    device: str | None = None
    camera_renderer: str = field(default_factory=lambda: get_camera_settings().camera_renderer)
    resume: bool = False

    @classmethod
    def from_args(cls, args: argparse.Namespace):
        """Read capture settings from the parsed evaluation command line."""
        return cls(**{field.name: getattr(args, field.name) for field in fields(cls)})


def parse_capture_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Add the common capture and simulator options to a task's asset arguments."""
    parser.add_argument("--output_root", type=Path, required=True)
    for name in (
        "num_episodes",
        "base_seed",
        "stabilization_steps",
        "render_warmup_subframes",
        "camera_width",
        "camera_height",
    ):
        parser.add_argument(f"--{name}", type=int, default=getattr(PlacementCaptureCfg, name))
    parser.add_argument("--resume", action="store_true", help="Keep existing episode images and fill missing ones.")
    add_simulation_args(parser)
    parser.set_defaults(device=None)
    args = parser.parse_args()
    if args.num_episodes <= 0 or args.render_warmup_subframes <= 0:
        parser.error("--num_episodes and --render_warmup_subframes must be positive")
    if args.stabilization_steps < 0:
        parser.error("--stabilization_steps must be non-negative")
    return args


def _world_pose(asset) -> dict:
    """Export the first environment's world pose in the placement manifest format."""
    from isaaclab.utils.math import euler_xyz_from_quat

    pose = asset.data.root_pose_w.torch[:1]
    yaw = euler_xyz_from_quat(pose[:, 3:7])[2]
    return {
        "position_world_m": pose[0, :3].tolist(),
        "quaternion_world_wxyz": pose[0, [6, 3, 4, 5]].tolist(),
        "yaw_world_rad": yaw.item(),
    }


def capture_placements(
    task: str,
    assets: dict[str, Path],
    directory: Path,
    cfg: PlacementCaptureCfg,
    *,
    manifest_fields: dict | None = None,
    pose_names: dict[str, str] | None = None,
) -> None:
    """Capture top-camera PNGs and a manifest for one set of YAM task assets.

    Launch the simulator before calling. Asset keys are scene roles. A role can have
    a different name in the published manifest via ``pose_names``. Each episode uses
    ``base_seed + episode_index``. Resumed captures reconstruct every manifest pose.
    """
    import torch
    from PIL import Image

    from simscale.robot.yam import YamActionLayout
    from simscale.utils.task_creation import create_task_environment

    image_dir = directory / "top_camera"
    camera_width, camera_height = cfg.camera_width, cfg.camera_height
    previous_image = next(image_dir.glob("episode_*.png"), None)
    if previous_image is not None:
        if not cfg.resume:
            raise FileExistsError(f"Episode images already exist in {image_dir}. Use --resume to fill missing images.")
        with Image.open(previous_image) as image:
            if camera_width is None:
                camera_width = image.width
            if camera_height is None:
                camera_height = image.height
            if (camera_width, camera_height) != image.size:
                raise ValueError(f"Resume requires the existing overlay resolution {image.width}x{image.height}.")
    image_dir.mkdir(parents=True, exist_ok=True)
    asset_paths = {role: str(path) for role, path in assets.items()}
    env = create_task_environment(
        task_name=task,
        assets_instance_paths=asset_paths,
        init_joint_pos_randomization=0.0,
        mode="evaluation",
        observation_modalities=["rgb", "proprioception"],
        enable_self_collisions=False,
        num_envs=1,
        device=cfg.device,
        camera_renderer=cfg.camera_renderer,
        camera_width=camera_width,
        camera_height=camera_height,
        image_downsample_factor=1,
        render_antialiasing_mode="FXAA",
        enable_domain_randomization=False,
    )

    episodes = []
    try:
        camera = env.scene["top_camera"]
        camera_info = {"name": "top_camera", "width": camera.cfg.width, "height": camera.cfg.height}
        for index in range(cfg.num_episodes):
            seed = cfg.base_seed + index
            env.reset(seed=seed, warm_up=False)
            for step in range(cfg.stabilization_steps):
                _, _, terminated, truncated, _ = env.step(YamActionLayout.hold_position(env))
                if torch.as_tensor(terminated).any() or torch.as_tensor(truncated).any():
                    raise RuntimeError(f"{task} episode {index} ended at stabilization step {step + 1}.")
            for _ in range(cfg.render_warmup_subframes):
                env.sim.render()
            camera.reset()
            camera.update(0.0, force_recompute=True)
            image_path = image_dir / f"episode_{index:03d}.png"
            if not (cfg.resume and image_path.is_file()):
                pixels = camera.data.output["rgb"].torch[0, ..., :3].detach().cpu().numpy()
                Image.fromarray(pixels).save(image_path)
            entry = {"episode_index": index, "seed": seed, "image": str(image_path.relative_to(directory))}
            for role in assets:
                label = (pose_names or {}).get(role, role)
                entry[f"{label}_pose"] = _world_pose(env.scene[role])
            episodes.append(entry)
            print(f"[OVERLAY] {directory.name} {index + 1}/{cfg.num_episodes}, seed={seed}")
    finally:
        env.close()

    renderer = {"backend": cfg.camera_renderer, "antialiasing": "FXAA"}
    if cfg.camera_renderer == "isaac_rtx":
        import carb

        renderer["rtx_post_aa_op"] = carb.settings.get_settings().get("/rtx/post/aa/op")
    manifest = {
        **({"task": task} if manifest_fields is None else manifest_fields),
        "assets": asset_paths,
        "seed_convention": "episode_seed = base_seed + episode_index",
        "base_seed": cfg.base_seed,
        "num_episodes": cfg.num_episodes,
        "stabilization_env_steps": cfg.stabilization_steps,
        "render_warmup_subframes": cfg.render_warmup_subframes,
        "camera": camera_info,
        "renderer": renderer,
        "episodes": episodes,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def run_indexed_pairs(task: str, pairs: list[dict[str, Path]], args: argparse.Namespace) -> None:
    """Render named asset pairs, starting a fresh simulator per pair when invoked for all pairs."""
    import subprocess
    import sys

    from simscale.configs import resolve_device
    from simscale.envs.launcher import launch_app

    if args.pair_index is None:
        for index in range(len(pairs)):
            subprocess.run([sys.executable, *sys.argv, "--pair_index", str(index)], check=True)
        return
    if not 0 <= args.pair_index < len(pairs):
        raise IndexError(f"--pair_index must be between 0 and {len(pairs) - 1}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    assignments = [
        {"pair_index": i, **{role: str(path) for role, path in assets.items()}} for i, assets in enumerate(pairs)
    ]
    (args.output_root / "pair_assignments.json").write_text(
        json.dumps(assignments, indent=2) + "\n", encoding="utf-8"
    )
    assets = pairs[args.pair_index]
    directory = args.output_root / "__".join(path.name for path in assets.values())
    args.device = resolve_device(task, "evaluation", args.device)
    app = launch_app(args)
    try:
        capture_placements(
            task,
            assets,
            directory,
            PlacementCaptureCfg.from_args(args),
            manifest_fields={"task": task, "pair_index": args.pair_index},
        )
    finally:
        app.close()
