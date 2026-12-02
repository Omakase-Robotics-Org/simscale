"""Discover object instances for batched evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import re
from typing import Mapping


def task_roles(task: str) -> dict[str, str]:
    """Resolve every object role and its category from the task YAML."""
    from simscale.configs import get_task_config

    objects = get_task_config(task, "evaluation").get("objects") or {}
    if not objects:
        raise ValueError(f"Task {task} has no configured objects")
    roles: dict[str, str] = {}
    for role, item in objects.items():
        category = item.get("category")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"Task {task} needs an evaluation category for {role}")
        roles[role] = category
    return roles


@dataclass(frozen=True)
class AssetSelection:
    """One named set of object instance directories for a policy rollout."""

    name: str
    assets: dict[str, str]


def _instances(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Asset category is missing: {directory}")
    instances = sorted(
        path for path in directory.iterdir()
        if path.is_dir() and (path / "asset_size.json").is_file() and any(path.glob("*.usd"))
    )
    if not instances:
        raise ValueError(f"No USD asset instances with asset_size.json in {directory}")
    return instances


def _index(path: Path) -> str:
    match = re.search(r"(\d+)$", path.name)
    if match is None:
        raise ValueError(f"Asset instance needs a numeric suffix for by-index pairing: {path}")
    return match.group(1)


def discover_asset_selections(
    root: str | Path,
    roles: Mapping[str, str],
    *,
    pairing: str = "by-index",
) -> list[AssetSelection]:
    """Return asset selections under ``objects/<category>/<instance>``.

    ``by-index`` matches instances with the same numeric suffix; ``cartesian``
    evaluates every combination. Paths are absolute so worker processes can
    launch from any working directory.
    """
    root = Path(root).expanduser().resolve()
    if (root / "objects").is_dir():
        root /= "objects"
    if not roles:
        raise ValueError("At least one asset role is required")
    instances = {role: _instances(root / category) for role, category in roles.items()}
    if pairing == "cartesian":
        return [
            AssetSelection("__".join(path.name for path in group),
                           {role: str(path) for role, path in zip(roles, group)})
            for group in product(*(instances[role] for role in roles))
        ]
    if pairing != "by-index":
        raise ValueError(f"Unknown pairing {pairing!r}; choose by-index or cartesian")
    by_role: dict[str, dict[str, Path]] = {}
    for role, paths in instances.items():
        indexed = {_index(path): path for path in paths}
        if len(indexed) != len(paths):
            raise ValueError(f"Duplicate numeric suffix in {root / roles[role]}")
        by_role[role] = indexed
    expected = set(next(iter(by_role.values())))
    for role, indexed in by_role.items():
        if set(indexed) != expected:
            raise ValueError(f"Mismatched asset indices for {role}: "
                             f"missing={sorted(expected - set(indexed))}, "
                             f"extra={sorted(set(indexed) - expected)}")
    return [AssetSelection(index, {role: str(by_role[role][index]) for role in roles})
            for index in sorted(expected)]
