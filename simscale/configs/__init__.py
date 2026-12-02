"""Resolve task settings and asset paths before starting Isaac Lab.

Task files in ``configs/tasks/`` declare Gymnasium IDs, object roles, and mode
overrides. The loader merges them with ``configs/defaults.yaml``. Robot
calibration and controller gains live in ``configs/robot/yam.yaml``; a task's
``robot`` block overrides those values when the environment builds the robot.
"""

import math
import os
from pathlib import Path

from . import loader
from .loader import resolve, VALID_MODES


def get_task_config(env_name: str | None, mode: str | None = None, overrides: dict | None = None) -> dict:
    """Return merged settings for a Gymnasium task and execution mode.

    A ``None`` or unrecognized task ID uses global defaults, the selected mode
    layer, and explicit overrides without adding any task-specific settings.

    Args:
        env_name (str | None): Exact Gymnasium ID, or None for shared settings.
        mode (str | None): Execution mode, or None to skip per-mode layers.
        overrides (dict | None): Highest-precedence overrides (e.g. CLI flags).

    Returns:
        dict: The resolved config dict.
    """
    return loader.resolve(env_name, mode, overrides)


def list_env_names() -> list:
    """All gym env IDs declared across the task YAMLs (``env_names:`` lists).

    Returns:
        list: Sorted list of declared gym env IDs.
    """
    return sorted(loader._build_env_index().keys())


def resolve_workstation_usd_path(asset: str) -> str:
    """Resolve a configured workstation file or a folder with one root USD.

    Relative paths are anchored to the packaged YAM workstation directory,
    independent of the process working directory. A folder with several USDs
    must name the desired file explicitly so a collision/material override is
    never silently replaced by a different layer.
    """
    if not isinstance(asset, str) or not asset.strip():
        raise ValueError("workstation.asset must be a nonempty file or folder path")
    path = Path(os.path.expandvars(asset)).expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / "robot" / "yam" / "workstation" / path
    extensions = {".usd", ".usda", ".usdc"}
    if path.is_dir():
        candidates = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in extensions)
        if len(candidates) != 1:
            raise ValueError(
                f"workstation.asset folder {path} contains {len(candidates)} root USD files; "
                "specify a USD file, or a folder containing exactly one."
            )
        path = candidates[0]
    if not path.is_file():
        raise FileNotFoundError(f"Workstation USD file not found: {path}")
    if path.suffix.lower() not in extensions:
        raise ValueError(f"workstation.asset must select a .usd, .usda or .usdc file: {path}")
    return str(path.resolve())


def resolve_device(env_name: str, mode: str, cli_device: str = None) -> str:
    """Resolve the device used by the simulation launcher and the environment.

    An explicit CLI value takes precedence over the task's per-mode YAML value.
    Use a parser default of ``None`` to preserve this precedence.

    Args:
        env_name (str): Gym env ID (e.g. "<Task>-v0").
        mode (str): One of the four execution modes.
        cli_device (str | None): The user-supplied --device, or None if omitted.

    Returns:
        str: Device string, e.g. "cpu" or "cuda:0".
    """
    if cli_device:
        return cli_device
    return get_task_config(env_name, mode).get("sim", {}).get("device", "cpu")


def get_objects_config(env_name: str) -> dict:
    """The task's ``objects`` block, or {} if the task declares none.

    Args:
        env_name (str): Exact gym env ID.

    Returns:
        dict: ``{name: {mass, asset, randomization}}``, or {} if none declared.
    """
    return get_task_config(env_name).get("objects", {}) or {}


def get_grasp_detect_map(env_name: str) -> dict:
    """Per-arm grasp-detection targets: ``{arm_name: [object_name, ...]}``.

    Read from the task's ``grasp_detect`` block. Returns {} if the task
    declares none (callers then fall back to the task cfg's
    CONTACT_OBJECT_NAMES applied to both arms). Arms with an empty list are
    dropped so an absent/empty arm gets no contact sensors.

    Args:
        env_name (str): Exact gym env ID.

    Returns:
        dict: ``{arm_name: [object_name, ...]}``, or {} if none declared.
    """
    detect = get_task_config(env_name).get("grasp_detect") or {}
    return {arm: list(objs) for arm, objs in detect.items() if objs}


def _object_randomization(env_name: str, object_name: str) -> dict:
    """The ``randomization`` sub-block for one object, or {}.

    Args:
        env_name (str): Exact gym env ID.
        object_name (str): Object key within the task's ``objects`` block.

    Returns:
        dict: The object's ``randomization`` block, or {} if absent.
    """
    return (get_objects_config(env_name).get(object_name) or {}).get("randomization") or {}


def get_objects_randomization(env_name: str, mode: str | None = None, overrides: dict | None = None):
    """Per-object spawn-pose randomization for a task.

    XY position range is set ONE of two ways (mutually exclusive):
      - ``region_size: [rx, ry]``   -- bounding box the object footprint must stay
        inside; the effective center range subtracts the object's half-extent.
      - ``position_range: [dx, dy]`` -- direct +/- distance the object center may move.

    Args:
        env_name (str): Exact gym env ID.
        mode (str | None): Operation mode whose object overrides should apply.
        overrides (dict | None): Highest-precedence task configuration overrides.

    Returns:
        dict | None: ``{obj_name: {"region_size", "position_range",
        "orientation_range" (rad)}}`` for objects that declare a randomization
        block (the unused XY-mode key is None), or None if none are configured.
    """
    return object_randomization_from_config(get_task_config(env_name, mode, overrides))


def object_randomization_from_config(config: dict) -> dict | None:
    """Read spawn ranges from resolved settings and convert yaw from degrees to radians."""
    out = {}
    for name, obj in (config.get("objects") or {}).items():
        r = obj.get("randomization") or {}
        if not r:
            continue
        out[name] = {
            "region_size": tuple(r["region_size"]) if "region_size" in r else None,
            "position_range": tuple(r["position_range"]) if "position_range" in r else None,
            "orientation_range": math.radians(r.get("orientation_range_deg", 0.0)),
        }
    return out or None


def pose_range_for(env_name: str, object_name: str) -> dict:
    """Build a 6-axis ``pose_range`` dict for a reset event term.

    All six SE(3) keys are present; only x/y and yaw (+/- orientation range, radians)
    are populated. x/y is +/- ``position_range`` (direct mode) or +/- ``region_size``/2
    (bounding-box mode). Objects without a randomization block return an all-zero range.

    Args:
        env_name (str): Exact gym env ID.
        object_name (str): Object key within the task's ``objects`` block.

    Returns:
        dict: ``{axis: (lo, hi)}`` over x, y, z, roll, pitch, yaw.
    """
    r = _object_randomization(env_name, object_name)
    rad = math.radians(r.get("orientation_range_deg", 0.0))
    if "position_range" in r:
        dx, dy = r["position_range"]
        x_range, y_range = (-dx, dx), (-dy, dy)
    elif "region_size" in r:
        sx, sy = r["region_size"]
        x_range, y_range = (-sx / 2.0, sx / 2.0), (-sy / 2.0, sy / 2.0)
    else:
        return {axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")}
    return {
        "x": x_range,
        "y": y_range,
        "z": (0.0, 0.0),
        "roll": (0.0, 0.0),
        "pitch": (0.0, 0.0),
        "yaw": (-rad, rad),
    }


def parse_asset_args(items) -> dict:
    """Parse repeatable ``--asset name=path`` CLI values into ``{name: path}``.

    Args:
        items (Sequence[str] | None): Raw ``name=path`` strings, or None.

    Returns:
        dict: ``{name: path}`` mapping.

    Raises:
        ValueError: if an item is missing the ``=`` separator.
    """
    out = {}
    for item in (items or []):
        if "=" not in item:
            raise ValueError(f"--asset expects 'name=path', got {item!r}")
        name, path = item.split("=", 1)
        out[name.strip()] = path.strip()
    return out


def resolve_assets(env_name: str, cli_assets: dict = None,
                   dataset_paths: dict = None, assets_root: str = None) -> dict:
    """Resolve the ``{object_name: instance_dir}`` mapping for a task run.

    Merges three sources, highest precedence first:
      1. ``cli_assets``    -- explicit ``{name: path}`` overrides (e.g. parsed from
                              ``--asset name=path``).
      2. ``dataset_paths`` -- ``{name: path}`` recorded with a dataset; relative
                              paths are joined with ``assets_root``.
      3. the task YAML ``objects.<name>.asset`` default.
    Object names are validated against the task's declared objects.

    Args:
        env_name (str): Exact gym env ID.
        cli_assets (dict | None): Explicit ``{name: path}`` overrides.
        dataset_paths (dict | None): ``{name: path}`` recorded with a dataset;
            relative paths are joined with ``assets_root``.
        assets_root (str | None): Root dir for relative ``dataset_paths`` entries.

    Returns:
        dict: ``{object_name: instance_dir}`` for the run.

    Raises:
        ValueError: if a resolved name is not a declared object of the task.
    """
    objs = get_objects_config(env_name)
    resolved = {name: spec["asset"] for name, spec in objs.items() if spec.get("asset")}

    for name, path in (dataset_paths or {}).items():
        resolved[name] = (os.path.join(assets_root, path)
                          if assets_root and not os.path.isabs(path) else path)

    resolved.update(cli_assets or {})

    # Task defaults may use ``~/...`` so repository users can install fixed
    # external asset bundles under their own home directory without editing
    # task YAMLs or passing repeated --asset overrides. Apply the same expansion
    # after all precedence layers so quoted CLI and dataset paths behave
    # consistently as well.
    resolved = {
        name: os.path.expandvars(os.path.expanduser(path))
        for name, path in resolved.items()
    }

    if objs:
        unknown = [n for n in resolved if n not in objs]
        if unknown:
            raise ValueError(
                f"asset names {unknown} are not declared objects of {env_name!r} "
                f"(declared: {list(objs)})"
            )
    return resolved
