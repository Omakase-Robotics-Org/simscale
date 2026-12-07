"""Copy the D1 robot USD and the coffee-pour server asset from a d1-isaaclab checkout.

The USD geometry layers are Git LFS objects in d1-isaaclab; run ``git lfs pull`` there
first. Copies:

* ``robot/usd/d1_bimanual_ag100.usd`` and its ``configuration/`` layers
  -> ``simscale/robot/d1/usd/``
* ``props/usd/hario_v60_server_02.usdc`` and its landmarks
  -> ``objects/CoffeeServer_d1/hario_v60_server_02/`` (plus ``asset_size.json``)

Usage::

    python scripts/d1/import_d1_assets.py --d1-isaaclab /path/to/d1-isaaclab
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROBOT_STEM = "d1_bimanual_ag100"
SERVER = "hario_v60_server_02"
URDF_SHA256 = "88c0530c21c627952348cff347de33e62b48438088b3d32bd9c46388ee6c90de"


def _require_content(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    with open(path, "rb") as f:
        head = f.read(64)
    if head.startswith(b"version https://git-lfs"):
        raise RuntimeError(f"{path} is a Git LFS pointer; run 'git lfs pull' in the d1-isaaclab checkout")


def asset_size_from_landmarks(landmarks: dict) -> dict:
    """``asset_size.json`` for the server: origin at the base, x toward the spout."""
    sx, sy, sz = landmarks["overall_size_m"]
    grip_x = landmarks["handle_endpoints_m"][0][0]
    x_min = min(grip_x - landmarks["grip_size_m"][0] / 2.0, -landmarks["size_m"][0] / 2.0)
    x_max = x_min + sx
    return {
        "center": [(x_min + x_max) / 2.0, 0.0, sz / 2.0],
        "min": [x_min, -sy / 2.0, 0.0],
        "max": [x_max, sy / 2.0, sz],
        "size": {"x": sx, "y": sy, "z": sz},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--d1-isaaclab", required=True, type=Path)
    args = parser.parse_args()
    src = args.d1_isaaclab.resolve()

    urdf = src / "robot" / f"{ROBOT_STEM}.urdf"
    digest = hashlib.sha256(urdf.read_bytes()).hexdigest()
    if digest != URDF_SHA256:
        raise RuntimeError(f"{urdf} sha256 {digest} differs from the vendored description "
                           f"({URDF_SHA256}); update simscale/robot/d1/description first")

    usd_dst = ROOT / "simscale" / "robot" / "d1" / "usd"
    (usd_dst / "configuration").mkdir(parents=True, exist_ok=True)
    layers = [src / "robot" / "usd" / f"{ROBOT_STEM}.usd"]
    layers += sorted((src / "robot" / "usd" / "configuration").glob(f"{ROBOT_STEM}_*.usd"))
    for layer in layers:
        _require_content(layer)
        rel = layer.relative_to(src / "robot" / "usd")
        shutil.copy2(layer, usd_dst / rel)
        print(f"robot  {rel}")

    server_src = src / "props" / "usd"
    server_dst = ROOT / "objects" / "CoffeeServer_d1" / SERVER
    server_dst.mkdir(parents=True, exist_ok=True)
    _require_content(server_src / f"{SERVER}.usdc")
    shutil.copy2(server_src / f"{SERVER}.usdc", server_dst / f"{SERVER}.usdc")
    landmarks = json.loads((server_src / f"{SERVER}.json").read_text())
    (server_dst / "landmarks.json").write_text(json.dumps(landmarks, indent=1) + "\n")
    (server_dst / "asset_size.json").write_text(json.dumps(asset_size_from_landmarks(landmarks), indent=2) + "\n")
    print(f"server {server_dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
