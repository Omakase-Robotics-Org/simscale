"""Write asset dimensions for placement randomization.

Measure the world-aligned bounding box of each selected USD in headless Isaac
Sim and write its X, Y and Z spans under ``size`` in the adjacent
``asset_size.json``. Task assets use meters. An existing size file is replaced.

From the repository root::

    uv run scripts/precompute_asset_sizes.py --usd /path/to/instance/instance.usd
    uv run scripts/precompute_asset_sizes.py --dir /path/to/category
"""

import argparse
import json
import os
import sys
from pathlib import Path

from simscale.utils.assets import get_asset_usd_path


def compute_usd_world_aabb(usd_path: str) -> dict:
    """Compute world-space axis-aligned bounding box for a USD asset.

    Returns a dict with min, max, and size along x/y/z.
    """
    import omni.usd
    from pxr import Gf, Usd, UsdGeom

    ctx = omni.usd.get_context()
    if not ctx.open_stage(usd_path):
        raise RuntimeError(f"Failed to open USD stage: {usd_path}")

    stage: Usd.Stage = ctx.get_stage()
    if stage is None:
        raise RuntimeError("Stage is None after opening USD file")

    root_prim = stage.GetDefaultPrim()
    if root_prim is None or not root_prim.IsValid():
        # Fallback to pseudo-root
        root_prim = stage.GetPseudoRoot()

    # Include render and proxy geometry when measuring the asset footprint.
    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        True,   # useExtentsHint
        False,  # ignoreVisibility
    )
    bbox = bbox_cache.ComputeWorldBound(root_prim)
    aligned = bbox.ComputeAlignedBox()
    bmin: Gf.Vec3d = aligned.GetMin()
    bmax: Gf.Vec3d = aligned.GetMax()

    size_x = float(bmax[0] - bmin[0])
    size_y = float(bmax[1] - bmin[1])
    size_z = float(bmax[2] - bmin[2])

    return {
        "min": [float(bmin[0]), float(bmin[1]), float(bmin[2])],
        "max": [float(bmax[0]), float(bmax[1]), float(bmax[2])],
        "size": {"x": size_x, "y": size_y, "z": size_z},
    }


def write_asset_size_json(usd_path: str, data: dict, filename: str = "asset_size.json") -> str:
    """Write the asset bounds next to a USD and return the metadata path."""
    out_dir = os.path.dirname(os.path.abspath(usd_path))
    out_path = os.path.join(out_dir, filename)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return out_path


def find_usds_in_category_dir(category_dir: str) -> list[str]:
    """Find each visible instance's simulation USD, skipping folders without an asset."""
    category = Path(category_dir)
    usd_paths = []
    if category.is_dir():
        for instance in sorted(category.iterdir()):
            if instance.is_dir() and not instance.name.startswith("."):
                try:
                    usd_paths.append(get_asset_usd_path(instance))
                except FileNotFoundError:
                    continue
    return usd_paths


def main():
    """Measure USD assets selected by file or category and save their bounding boxes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--usd", type=str, default=None, help="Path to a single USD file")
    parser.add_argument("--dir", type=str, default=None, help="Category directory with one subfolder per asset")
    args = parser.parse_args()

    usd_paths: list[str] = []
    if args.usd:
        usd_paths.append(os.path.abspath(args.usd))
    if args.dir:
        cat_usds = find_usds_in_category_dir(args.dir)
        usd_paths.extend(cat_usds)

    usd_paths = [p for p in usd_paths if os.path.isfile(p) and p.lower().endswith((".usd", ".usda", ".usdc"))]
    if not usd_paths:
        print("[ERROR] No USD files provided or found. Use --usd or --dir.")
        sys.exit(1)

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    failed = []
    try:
        print("Asset Size Precompute (IsaacSim)")
        for i, usd_path in enumerate(usd_paths):
            try:
                print(f"[{i+1}/{len(usd_paths)}] {usd_path}")
                aabb = compute_usd_world_aabb(usd_path)
                out = {
                    "size": {
                        "x": aabb["size"]["x"],
                        "y": aabb["size"]["y"],
                        "z": aabb["size"]["z"],
                    }
                }
                out_path = write_asset_size_json(usd_path, out)
                print(f"  -> wrote {out_path}")
            except Exception as e:
                failed.append(usd_path)
                print(f"  [ERROR] Failed to process {usd_path}: {e}")
        if failed:
            raise RuntimeError(f"Could not compute bounds for {len(failed)} asset(s).")
    finally:
        # Kit can terminate the process during close, before Python propagates an error.
        app.close(exit_code=int(sys.exception() is not None))


if __name__ == "__main__":
    main()
