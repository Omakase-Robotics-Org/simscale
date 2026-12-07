"""Convert D1 coffee-pour LeRobot episodes into SimScale source-demo HDF5.

Reads a local LeRobot dataset (download only the episodes you need), takes each
episode's fitted server and cup layout, and writes ``data/demo_<i>`` groups that
``scripts/mimic/annotate_demos.py`` replays from their initial state.

    python scripts/d1/lerobot_to_simscale_hdf5.py --root <lerobot dataset dir> \\
        --episodes 7 12 --joint-order d1_joint_order.json --out datasets/d1_coffee_src.hdf5

``--joint-order`` is the JSON list of the D1 articulation's joint names in
simulator order (``env.scene["robot"].joint_names``); without it the URDF order
is used, which matches only if the importer keeps that order.
"""

import argparse
import json
from pathlib import Path

from simscale.configs import get_task_config
from simscale.datasets.d1_lerobot import (
    read_lerobot_episodes,
    right_arm_subtask_proposal,
    write_simscale_hdf5,
)
from simscale.robot.d1.kinematics import UrdfModel
from simscale.robot.d1.model import DESCRIPTION_DIR
from simscale.robot.spec import get_robot

ROOT = Path(__file__).resolve().parents[2]
TASK = "D1-CoffeePour-v0"
LAYOUTS = ROOT / "simscale" / "configs" / "tasks" / "data" / "d1_coffee_pour_layouts.json"


def urdf_joint_order(spec) -> list[str]:
    model = UrdfModel.load(DESCRIPTION_DIR / spec.raw["asset"]["urdf_file"])
    return [name for name, joint in model.joints.items() if joint.type != "fixed"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--episodes", required=True, type=int, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--joint-order", type=Path)
    parser.add_argument("--allow-rejected", action="store_true",
                        help="Convert episodes whose fitted layout failed its checks")
    args = parser.parse_args()

    task = get_task_config(TASK)
    spec = get_robot("d1", overrides=task.get("robot"))
    layouts = json.loads(LAYOUTS.read_text())["episodes"]
    for e in args.episodes:
        lay = layouts.get(str(e))
        if lay is None or (not lay["ok"] and not args.allow_rejected):
            raise SystemExit(f"episode {e}: no accepted layout ({lay and lay.get('reason')})")
    joint_order = (json.loads(args.joint_order.read_text()) if args.joint_order
                   else urdf_joint_order(spec))
    episodes = read_lerobot_episodes(args.root, args.episodes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    names = write_simscale_hdf5(
        args.out, spec, episodes, layouts, joint_order=joint_order, env_name=TASK,
        table_z=spec.table_position[2],
        cup_heights={k: v["height_m"] for k, v in task["kwargs"]["cups"].items()},
        server_asset=task["objects"]["server"]["asset"],
        server_clearance=float(task["kwargs"]["server_spawn_clearance_m"]))
    for name, ep in zip(names, episodes):
        print(f"{name}: episode {ep.index}, {len(ep.action)} frames, "
              f"right-arm proposal {right_arm_subtask_proposal(ep.action)}")


if __name__ == "__main__":
    main()
