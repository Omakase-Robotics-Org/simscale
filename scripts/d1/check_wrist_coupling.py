"""Check recorded D1 frames against the coupled wrist limit of the robot config.

Reads every (or the given) episode of a local LeRobot dataset and reports, per arm
and for state and action, the J6/J7 ranges and the frames whose |J7| exceeds the
limit at their |J6|. Exit status 1 when any frame exceeds it.

    python scripts/d1/check_wrist_coupling.py --root <lerobot dataset dir> [--episodes 7 12]
"""

import argparse
import json
from pathlib import Path

import numpy as np

from simscale.datasets.d1_lerobot import LEFT_ARM, RIGHT_ARM, read_lerobot_episodes
from simscale.robot.d1 import wrist
from simscale.robot.spec import get_robot


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--episodes", type=int, nargs="*")
    args = parser.parse_args()
    spec = get_robot("d1")
    episodes = args.episodes
    if not episodes:
        info = json.loads((args.root / "meta" / "info.json").read_text())
        episodes = list(range(int(info["total_episodes"])))
    eps = read_lerobot_episodes(args.root, episodes)
    over_total = 0
    for key in ("state", "action"):
        for arm, cols in (("left", LEFT_ARM), ("right", RIGHT_ARM)):
            rows = np.concatenate([getattr(ep, key)[:, cols] for ep in eps])
            q6, q7 = rows[:, 5], rows[:, 6]
            excess = np.degrees(np.abs(q7) - wrist.joint7_limit(spec, q6))
            over = int((excess > 0).sum())
            over_total += over
            print(f"{key:6s} {arm:5s} J6 [{np.degrees(q6.min()):6.1f}, {np.degrees(q6.max()):6.1f}] deg  "
                  f"J7 [{np.degrees(q7.min()):6.1f}, {np.degrees(q7.max()):6.1f}] deg  "
                  f"over limit {over}/{len(rows)}  closest margin {-excess.max():.1f} deg")
    print(f"{len(eps)} episodes; frames over the limit: {over_total}")
    return 1 if over_total else 0


if __name__ == "__main__":
    raise SystemExit(main())
