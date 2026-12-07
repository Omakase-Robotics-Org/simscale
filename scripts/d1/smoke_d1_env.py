"""Smoke-test the D1 coffee-pour environment in Isaac Sim and compare it with the offline model.

Builds ``D1-CoffeePour-v0`` (replay mode, one environment), holds the reset pose for
``--steps`` control steps, then checks and prints:

* the articulation's joint order (written to ``--joint-order-out`` for the converter);
* lift and neck at the configured body pose (|error| < 4 mm / 0.01 rad; the lift sags under
  the body's weight on its PD drive);
* both flange poses and the head camera link against :class:`simscale.robot.d1.model.D1Model`
  for the measured joint positions (< 1 mm / 0.5 deg);
* the server resting on the table (base within 5 mm of the table top, tilt < 2 deg);
* camera frames, saved as PNG when ``--enable_cameras`` is given.

Exits non-zero on any failed check.

    python scripts/d1/smoke_d1_env.py --headless --enable_cameras \\
        --asset server=objects/CoffeeServer_d1/hario_v60_server_02 --out runs/d1_smoke
"""

import argparse
import json
import sys
import traceback
from pathlib import Path

from simscale.envs.launcher import add_simulation_args, launch_app

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--task", default="D1-CoffeePour-v0")
parser.add_argument("--asset", action="append", default=[], help="name=instance_dir")
parser.add_argument("--steps", type=int, default=60)
parser.add_argument("--out", type=Path, default=Path("runs/d1_smoke"))
parser.add_argument("--joint-order-out", type=Path, default=None)
add_simulation_args(parser)
args = parser.parse_args()
session = launch_app(args)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import simscale.envs.tasks  # noqa: E402,F401
from simscale.configs import parse_asset_args, resolve_assets  # noqa: E402
from simscale.robot.d1.model import D1Model  # noqa: E402
from simscale.utils.task_creation import create_task_environment  # noqa: E402


def _pose_error(a, b):
    dp = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    R = a[:3, :3].T @ b[:3, :3]
    dr = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    return dp, dr


def _matrix(pose_xyzw):
    from scipy.spatial.transform import Rotation
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(pose_xyzw[3:7]).as_matrix()
    T[:3, 3] = pose_xyzw[:3]
    return T


def main() -> int:
    assets = resolve_assets(args.task, parse_asset_args(args.asset))
    env = create_task_environment(args.task, assets, mode="replay", num_envs=1,
                                  enable_camera_rendering=args.enable_cameras,
                                  observation_modalities=["rgb", "proprioception"] if args.enable_cameras
                                  else ["proprioception"])
    env.reset()
    spec = env.robot.spec
    robot = env.scene[spec.raw["asset"]["scene_entity"]]
    hold = robot.data.joint_pos.torch.clone()
    action = torch.zeros((1, spec.action_dim), device=env.device)
    from simscale.robot.binding import action_columns, arm_joint_ids, gripper_joint_id
    for arm, (arm_slice, grip) in action_columns(spec).items():
        action[:, arm_slice] = hold[:, arm_joint_ids(env, arm)]
        action[:, grip] = hold[:, gripper_joint_id(env, arm)]
    for _ in range(args.steps):
        env.step(action)

    failures = []
    names = list(robot.joint_names)
    q = dict(zip(names, robot.data.joint_pos.torch[0].cpu().numpy().tolist()))
    if args.joint_order_out:
        args.joint_order_out.parent.mkdir(parents=True, exist_ok=True)
        args.joint_order_out.write_text(json.dumps(names, indent=1) + "\n")
    print(f"joint order ({len(names)}): {names}")

    body = spec.raw["body"]
    # The lift holds the torso, arms and head on a PD drive (k = 2e5 N/m), so it settles
    # about m g / k = 2.5 mm below its target; d1-isaaclab measured 1.85 mm with the same gains.
    for name, tol in (("lift_joint", 0.004), ("neck_pan_joint", 0.01), ("neck_tilt_joint", 0.01)):
        err = abs(q[name] - float(body[name]))
        print(f"{name}: {q[name]:.4f} (target {body[name]}) err {err:.4f}")
        if err > tol:
            failures.append(name)

    model = D1Model(spec)
    origin = env.scene.env_origins[0].cpu().numpy()
    bodies = list(robot.body_names)
    poses = robot.data.body_link_pose_w.torch[0].cpu().numpy()
    for link in (spec.eef_link("left_arm"), spec.eef_link("right_arm"), "head_link", "right_ee_jaw_r_pad"):
        sim = _matrix(poses[bodies.index(link)])
        sim[:3, 3] -= origin
        ref = model.urdf.link_pose(link, q)
        dp, dr = _pose_error(sim, ref)
        print(f"{link}: sim vs offline FK {dp * 1e3:.3f} mm, {dr:.3f} deg")
        if dp > 1e-3 or dr > 0.5:
            failures.append(link)

    server = env.scene["server"].data.root_pose_w.torch[0].cpu().numpy()
    server[:3] -= origin
    tilt = float(np.degrees(np.arccos(np.clip(_matrix(server)[2, 2], -1, 1))))
    dz = float(server[2] - spec.table_position[2])
    print(f"server base above table {dz * 1e3:.1f} mm, tilt {tilt:.2f} deg")
    if abs(dz) > 0.005 or tilt > 2.0:
        failures.append("server_rest")

    if args.enable_cameras:
        from PIL import Image
        args.out.mkdir(parents=True, exist_ok=True)
        for name in spec.camera_names:
            rgb = env.scene[f"{name}_camera"].data.output["rgb"]
            rgb = getattr(rgb, "torch", rgb)[0].cpu().numpy()
            Image.fromarray(rgb[..., :3]).save(args.out / f"{name}.png")
            print(f"{name}_camera: {rgb.shape}, mean {rgb[..., :3].mean():.1f}")
            if rgb[..., :3].max() == 0:
                failures.append(f"{name}_camera")

    print("FAILED: " + ", ".join(failures) if failures else "PASS")
    env.close()
    return 1 if failures else 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except BaseException:
        # session.close() ends the Kit process, so the traceback must be printed first.
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        session.close(code)
    sys.exit(code)
