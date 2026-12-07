"""Compare a generated LeRobot dataset's meta/info.json with the recorded dataset's.

Checks feature keys, dtypes, shapes, low-dim names, video size and fps, fps and
robot_type. Exit status 1 on any difference.

    python scripts/d1/compare_lerobot_schema.py runs/d1_generated/<dataset>/meta/info.json \\
        tests/d1/data/coffee_pour_info.json
"""

import json
import sys


def differences(generated: dict, recorded: dict) -> list[str]:
    out = []
    for key in ("fps", "robot_type"):
        if generated.get(key) != recorded.get(key):
            out.append(f"{key}: {generated.get(key)!r} != {recorded.get(key)!r}")
    g, r = generated["features"], recorded["features"]
    for key in sorted(set(g) | set(r)):
        if key not in g or key not in r:
            out.append(f"feature {key} only in {'generated' if key in g else 'recorded'}")
            continue
        for field in ("dtype", "shape", "names"):
            if field == "names" and r[key]["dtype"] == "video":
                continue
            if g[key].get(field) != r[key].get(field):
                out.append(f"{key}.{field}: {g[key].get(field)!r} != {r[key].get(field)!r}")
        if r[key]["dtype"] == "video":
            gi, ri = g[key].get("info", {}), r[key].get("info", {})
            for field in ("video.height", "video.width", "video.fps", "video.channels"):
                if gi.get(field) != ri.get(field):
                    out.append(f"{key}.{field}: {gi.get(field)!r} != {ri.get(field)!r}")
    return out


def main() -> int:
    generated, recorded = (json.load(open(p)) for p in sys.argv[1:3])
    diff = differences(generated, recorded)
    print("\n".join(diff) if diff else "schema identical")
    return 1 if diff else 0


if __name__ == "__main__":
    raise SystemExit(main())
