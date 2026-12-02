"""Asset metadata helpers (size, USD inspection, and path lookup)."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import json
import os
import re

OBJ_Z_OFFSET = 0.005  # 5mm above-table offset for object initial placement


@dataclass(frozen=True)
class CabinetUsdDescriptor:
    """Runtime facts discovered from a cabinet's standard USD schemas and geometry names.

    All geometry paths are relative to the asset's default prim. Keeping them relative makes
    the same descriptor usable after Isaac Lab references the asset below
    ``/World/envs/env_N/cabinet``. No metadata is authored back to the source USD.
    """

    joint_names: tuple[str, ...]
    drawer_body_names: tuple[str, ...]
    drawer_body_paths: tuple[str, ...]
    non_moving_body_names: tuple[str, ...]
    non_moving_body_paths: tuple[str, ...]
    handle_visual_paths: tuple[str, ...]
    handle_collision_paths: tuple[str, ...]
    handle_body_names: tuple[str, ...]
    handle_body_paths: tuple[str, ...]
    diagnostics: tuple[str, ...] = ()


_GENERIC_HANDLE_TOKENS = frozenset(
    {"handle", "handles", "knob", "knobs", "pull", "pulls", "grip", "grips"}
)
_DRAWER_BAR_COMPONENT_RE = re.compile(
    r"^(?:drawer|tray|bin)_?\d+_bar_(?:left_post|right_post|bridge)$"
)
_DRAWER_LIP_COMPONENT_RE = re.compile(r"^(?:drawer|tray|bin)_?\d+_integrated_lip$")
_FUSED_PART_AXIS_RATIO = 0.6


def _component_names_below_root(prim, root_prim) -> tuple[str, ...]:
    """Return prim/ancestor names below ``root_prim``, excluding the asset-root name."""
    names = []
    current = prim
    root_path = root_prim.GetPath()
    while current and current.IsValid() and current.GetPath().HasPrefix(root_path):
        if current == root_prim:
            break
        names.append(str(current.GetName()))
        current = current.GetParent()
    return tuple(reversed(names))


def _is_handle_component_name(name: str) -> bool:
    """Recognize generic handles and the published drawer handle patterns."""
    normalized = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    tokens = frozenset(token for token in normalized.split("_") if token)
    if tokens & _GENERIC_HANDLE_TOKENS:
        return True
    # Drawer bar and lip names use constrained patterns to avoid matching
    # unrelated geometry with those tokens.
    return bool(
        _DRAWER_BAR_COMPONENT_RE.fullmatch(normalized)
        or _DRAWER_LIP_COMPONENT_RE.fullmatch(normalized)
    )


def _path_has_handle_component(prim, root_prim) -> bool:
    """Check every component of a geometry prim's relative ancestor path."""
    return any(
        _is_handle_component_name(name)
        for name in _component_names_below_root(prim, root_prim)
    )


def _nearest_rigid_body_path(prim, root_prim, UsdPhysics) -> str | None:
    """Return the closest rigid-body ancestor path within one asset."""
    root_path = root_prim.GetPath()
    current = prim
    while current and current.IsValid() and current.GetPath().HasPrefix(root_path):
        if current.HasAPI(UsdPhysics.RigidBodyAPI):
            return current.GetPath().pathString
        if current == root_prim:
            break
        current = current.GetParent()
    return None


def _relative_prim_path(prim, root_prim) -> str:
    """Return a stable relative prim path suitable for matching a referenced asset."""
    return prim.GetPath().MakeRelativePath(root_prim.GetPath()).pathString


def _discover_separate_handle_geometry(root_prim):
    """Find separately authored handle visuals/colliders with a conservative fused-mesh guard.

    A name match alone is insufficient: a candidate must be its own geometry prim, its rigid
    body must also contain non-handle geometry, and it cannot span most of that body in two
    axes. Thus a drawer-front mesh named, for example, ``drawer_with_handle`` is deliberately
    left in the cabinet's default material group even when the drawer has separate wall meshes.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    visual_prims = []
    collision_prims = []
    for prim in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            collision_prims.append(prim)
        if not prim.IsA(UsdGeom.Gprim):
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        if imageable.ComputePurpose() == UsdGeom.Tokens.guide:
            continue
        visual_prims.append(prim)

    visual_owner = {
        prim.GetPath().pathString: _nearest_rigid_body_path(prim, root_prim, UsdPhysics)
        for prim in visual_prims
    }

    visual_bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        useExtentsHint=True,
    )
    collision_bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy],
        useExtentsHint=True,
    )

    def _prim_bounds(prim, bbox_cache):
        aligned_range = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if aligned_range.IsEmpty():
            return None
        minimum, maximum = aligned_range.GetMin(), aligned_range.GetMax()
        return (
            tuple(float(minimum[i]) for i in range(3)),
            tuple(float(maximum[i]) for i in range(3)),
        )

    def _owner_bounds(prims, owner_by_path, bbox_cache):
        bounds = {}
        for prim in prims:
            owner = owner_by_path[prim.GetPath().pathString]
            current = _prim_bounds(prim, bbox_cache)
            if owner is None or current is None:
                continue
            minimum, maximum = current
            if owner not in bounds:
                bounds[owner] = [list(minimum), list(maximum)]
                continue
            owner_minimum, owner_maximum = bounds[owner]
            for axis in range(3):
                owner_minimum[axis] = min(owner_minimum[axis], minimum[axis])
                owner_maximum[axis] = max(owner_maximum[axis], maximum[axis])
        return bounds

    def _is_small_attached_part(prim, owner, bounds_by_owner, bbox_cache) -> bool:
        """Reject geometry that spans most of its rigid body in two or more axes."""
        candidate_bounds = _prim_bounds(prim, bbox_cache)
        owner_bounds = bounds_by_owner.get(owner)
        if candidate_bounds is None or owner_bounds is None:
            return False
        candidate_minimum, candidate_maximum = candidate_bounds
        owner_minimum, owner_maximum = owner_bounds
        large_axis_count = 0
        for axis in range(3):
            owner_size = owner_maximum[axis] - owner_minimum[axis]
            candidate_size = candidate_maximum[axis] - candidate_minimum[axis]
            if owner_size <= 1e-9:
                return False
            if candidate_size / owner_size >= _FUSED_PART_AXIS_RATIO:
                large_axis_count += 1
        # A bar pull or integrated lip may span the drawer in one axis. A drawer
        # face (including a handle fused into it) normally spans width and height.
        return large_axis_count <= 1

    visual_bounds_by_owner = _owner_bounds(
        visual_prims, visual_owner, visual_bbox_cache
    )
    visual_candidates = [
        prim for prim in visual_prims if _path_has_handle_component(prim, root_prim)
    ]
    candidate_visual_paths = {prim.GetPath().pathString for prim in visual_candidates}
    owners_with_nonhandle_visual = {
        owner
        for prim in visual_prims
        if prim.GetPath().pathString not in candidate_visual_paths
        for owner in (visual_owner[prim.GetPath().pathString],)
        if owner is not None
    }
    accepted_visuals = [
        prim
        for prim in visual_candidates
        if visual_owner[prim.GetPath().pathString] in owners_with_nonhandle_visual
        and _is_small_attached_part(
            prim,
            visual_owner[prim.GetPath().pathString],
            visual_bounds_by_owner,
            visual_bbox_cache,
        )
        and not prim.IsInstanceProxy()
    ]
    accepted_owner_paths = {
        visual_owner[prim.GetPath().pathString]
        for prim in accepted_visuals
    }

    collision_owner = {
        prim.GetPath().pathString: _nearest_rigid_body_path(prim, root_prim, UsdPhysics)
        for prim in collision_prims
    }
    collision_bounds_by_owner = _owner_bounds(
        collision_prims, collision_owner, collision_bbox_cache
    )
    collision_candidates = [
        prim for prim in collision_prims if _path_has_handle_component(prim, root_prim)
    ]
    candidate_collision_paths = {prim.GetPath().pathString for prim in collision_candidates}
    owners_with_nonhandle_collision = {
        owner
        for prim in collision_prims
        if prim.GetPath().pathString not in candidate_collision_paths
        for owner in (collision_owner[prim.GetPath().pathString],)
        if owner is not None
    }
    accepted_collisions = [
        prim
        for prim in collision_candidates
        if collision_owner[prim.GetPath().pathString] in accepted_owner_paths
        and collision_owner[prim.GetPath().pathString] in owners_with_nonhandle_collision
        and _is_small_attached_part(
            prim,
            collision_owner[prim.GetPath().pathString],
            collision_bounds_by_owner,
            collision_bbox_cache,
        )
        and not prim.IsInstanceProxy()
    ]

    diagnostics = []
    rejected_visual_count = len(visual_candidates) - len(accepted_visuals)
    rejected_collision_count = len(collision_candidates) - len(accepted_collisions)
    if rejected_visual_count:
        diagnostics.append(
            f"ignored {rejected_visual_count} handle-named visual(s) without a safe "
            "separate-geometry owner"
        )
    if rejected_collision_count:
        diagnostics.append(
            f"ignored {rejected_collision_count} handle-named collider(s) without a "
            "matching separate visual"
        )

    return (
        tuple(sorted(_relative_prim_path(prim, root_prim) for prim in accepted_visuals)),
        tuple(sorted(_relative_prim_path(prim, root_prim) for prim in accepted_collisions)),
        frozenset(accepted_owner_paths),
        frozenset(
            collision_owner[prim.GetPath().pathString] for prim in accepted_collisions
        ),
        tuple(diagnostics),
    )


def _joint_body_targets(joint) -> tuple[str | None, str | None]:
    """Read a USD physics joint's two rigid-body relationship targets."""
    body0 = joint.GetBody0Rel().GetTargets()
    body1 = joint.GetBody1Rel().GetTargets()
    return (
        body0[0].pathString if body0 else None,
        body1[0].pathString if body1 else None,
    )


def _drawer_name_score(path: str | None) -> int:
    """Small tie-breaker used only when joint topology does not reveal the fixed side."""
    if path is None:
        return -100
    tokens = set(re.findall(r"[a-z0-9]+", path.lower()))
    score = 0
    if tokens & {"drawer", "drawers", "tray", "trays", "bin", "bins"}:
        score += 4
    if tokens & _GENERIC_HANDLE_TOKENS:
        score += 2
    if tokens & {"cabinet", "base", "frame", "housing", "carcass"}:
        score -= 2
    return score


def _select_moving_body_paths(
    body_pairs, handle_owner_paths: frozenset[str]
) -> tuple[str, ...]:
    """Select the moving side of each prismatic joint from articulation topology."""
    endpoint_counts = Counter(path for pair in body_pairs for path in pair if path is not None)
    # For multi-drawer cabinets the fixed housing is normally the endpoint shared by every
    # prismatic joint. A single-joint asset is resolved by handle ownership/name, then body1.
    shared_base_paths = {
        path
        for path, count in endpoint_counts.items()
        if len(body_pairs) > 1 and count == len(body_pairs)
    }

    moving_paths = []
    for body0, body1 in body_pairs:
        if body0 in shared_base_paths and body1 not in shared_base_paths:
            moving = body1
        elif body1 in shared_base_paths and body0 not in shared_base_paths:
            moving = body0
        elif body0 in handle_owner_paths and body1 not in handle_owner_paths:
            moving = body0
        elif body1 in handle_owner_paths and body0 not in handle_owner_paths:
            moving = body1
        else:
            score0, score1 = _drawer_name_score(body0), _drawer_name_score(body1)
            moving = body0 if score0 > score1 else body1
        if moving is None:
            raise ValueError(
                "A cabinet prismatic joint does not identify a movable rigid body via "
                "physics:body0/physics:body1"
            )
        moving_paths.append(moving)
    return tuple(dict.fromkeys(moving_paths))


@lru_cache(maxsize=256)
def _discover_cabinet_usd_cached(usd_path: str) -> CabinetUsdDescriptor:
    """Cached implementation for :func:`discover_cabinet_usd`."""
    try:
        from pxr import Usd, UsdPhysics
    except Exception as exc:
        raise RuntimeError(
            "Cabinet USD discovery requires the Isaac Sim/pxr Python environment"
        ) from exc

    stage = Usd.Stage.Open(usd_path)
    if stage is None:
        raise ValueError(f"Could not open cabinet USD: {usd_path}")
    root_prim = stage.GetDefaultPrim()
    if not root_prim or not root_prim.IsValid():
        raise ValueError(f"Cabinet USD has no valid default prim: {usd_path}")

    (
        visual_paths,
        collision_paths,
        handle_owner_paths,
        handle_collision_owner_paths,
        diagnostics,
    ) = _discover_separate_handle_geometry(root_prim)

    joint_prims = [
        prim
        for prim in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies())
        if prim.IsA(UsdPhysics.PrismaticJoint)
    ]
    if not joint_prims:
        raise ValueError(
            f"Cabinet USD has no UsdPhysics.PrismaticJoint for a drawer: {usd_path}"
        )
    joint_names = tuple(str(prim.GetName()) for prim in joint_prims)
    if len(set(joint_names)) != len(joint_names):
        raise ValueError(
            "Cabinet prismatic joints must have unique prim names for Isaac Lab selectors: "
            f"{usd_path}: {joint_names}"
        )

    body_pairs = tuple(_joint_body_targets(UsdPhysics.Joint(prim)) for prim in joint_prims)
    moving_body_paths = _select_moving_body_paths(body_pairs, handle_owner_paths)
    for body_path in moving_body_paths:
        body_prim = stage.GetPrimAtPath(body_path)
        if not body_prim.IsValid() or not body_prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(
                "Cabinet prismatic-joint body target is not a USD rigid body: "
                f"{usd_path}: {body_path}"
            )
    drawer_body_names = tuple(os.path.basename(path.rstrip("/")) for path in moving_body_paths)
    if len(set(drawer_body_names)) != len(drawer_body_names):
        raise ValueError(
            "Cabinet moving bodies must have unique prim names for Isaac Lab selectors: "
            f"{usd_path}: {drawer_body_names}"
        )

    rigid_body_paths = tuple(
        prim.GetPath().pathString
        for prim in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies())
        if prim.HasAPI(UsdPhysics.RigidBodyAPI)
    )
    moving_body_path_set = frozenset(moving_body_paths)
    non_moving_body_paths = tuple(
        path for path in rigid_body_paths if path not in moving_body_path_set
    )
    if not non_moving_body_paths:
        raise ValueError(
            "Cabinet USD has no non-moving rigid body to use as its housing: "
            f"{usd_path}"
        )
    non_moving_body_names = tuple(
        os.path.basename(path.rstrip("/")) for path in non_moving_body_paths
    )
    if len(set(non_moving_body_names)) != len(non_moving_body_names):
        raise ValueError(
            "Cabinet non-moving bodies must have unique prim names for Isaac Lab selectors: "
            f"{usd_path}: {non_moving_body_names}"
        )

    handle_body_paths = tuple(
        path for path in moving_body_paths if path in handle_collision_owner_paths
    )
    handle_body_names = tuple(
        os.path.basename(path.rstrip("/")) for path in handle_body_paths
    )

    return CabinetUsdDescriptor(
        joint_names=joint_names,
        drawer_body_names=drawer_body_names,
        drawer_body_paths=tuple(
            stage.GetPrimAtPath(path).GetPath().MakeRelativePath(root_prim.GetPath()).pathString
            for path in moving_body_paths
        ),
        non_moving_body_names=non_moving_body_names,
        non_moving_body_paths=tuple(
            stage.GetPrimAtPath(path).GetPath().MakeRelativePath(root_prim.GetPath()).pathString
            for path in non_moving_body_paths
        ),
        handle_visual_paths=visual_paths,
        handle_collision_paths=collision_paths,
        handle_body_names=handle_body_names,
        handle_body_paths=tuple(
            stage.GetPrimAtPath(path).GetPath().MakeRelativePath(root_prim.GetPath()).pathString
            for path in handle_body_paths
        ),
        diagnostics=diagnostics,
    )


def discover_cabinet_usd(usd_path: str) -> CabinetUsdDescriptor:
    """Discover drawer mechanics and separate handles directly from a cabinet USD.

    The only structural requirements are standard USD physics schemas: the asset must have a
    valid default prim and at least one ``UsdPhysics.PrismaticJoint`` whose body relationships
    identify the cabinet/drawer rigid bodies. Independent handle grouping is optional and uses
    full ancestor-path names; if it cannot be established confidently, the cabinet remains one
    visual material group and its authored collision friction is preserved.
    """
    return _discover_cabinet_usd_cached(os.path.realpath(os.path.abspath(usd_path)))


def load_assets_instance_paths_from_dataset(dataset_file: str, assets_root_path: str = None):
    """Return recorded assets, or None when a caller must supply explicit instances."""
    from simscale.datasets.metadata import read_asset_paths

    try:
        return read_asset_paths(dataset_file, assets_root_path)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"[WARNING] Cannot read asset paths from {dataset_file}: {exc}")
        return None


def load_asset_size(asset_folder_path: str) -> dict:
    """Load asset size information from asset_size.json in the asset folder.

    Args:
        asset_folder_path: Path to the asset instance folder.

    Returns:
        Dictionary with size info, or None if the file is missing or unreadable.
    """
    asset_size_path = os.path.join(asset_folder_path, "asset_size.json")
    if os.path.exists(asset_size_path):
        try:
            with open(asset_size_path, "r") as f:
                return json.load(f)
        except Exception as e:
            print(f"[WARNING] Failed to load asset size from {asset_size_path}: {e}")
    return None


def exact_name_regex(names: list[str], *, label: str) -> str:
    """Build an anchored regular expression from discovered exact prim names."""
    unique = sorted(set(names))
    if not unique:
        raise ValueError(f"No prim names were discovered for {label}")
    return "^(?:" + "|".join(re.escape(name) for name in unique) + ")$"


def get_asset_usd_path(asset_folder_path: str | Path) -> str:
    """Return the absolute path of the USD layer used to spawn an asset instance.

    Prefer a file named after the instance directory, in ``.usd``, ``.usda``,
    then ``.usdc`` order. Otherwise use the first supported file in filename
    order. Only files directly inside the directory are candidates.

    Raises:
        FileNotFoundError: The directory or its root USD file is missing.
    """
    folder = Path(asset_folder_path).absolute()
    extensions = (".usd", ".usda", ".usdc")
    for ext in extensions:
        candidate = folder / f"{folder.name}{ext}"
        if candidate.is_file():
            return str(candidate)
    for candidate in sorted(folder.iterdir()):
        if candidate.suffix.lower() in extensions and candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(f"No USD file found in asset folder: {folder}")


def list_asset_instances(root: Path) -> list[Path]:
    """List asset directories containing a resolvable USD, sorted by instance name."""
    if not root.is_dir():
        raise FileNotFoundError(f"Asset root does not exist: {root}")
    instances = []
    for path in sorted(root.iterdir()):
        if path.is_dir():
            try:
                get_asset_usd_path(str(path))
            except FileNotFoundError:
                continue
            instances.append(path.resolve())
    if not instances:
        raise ValueError(f"No USD asset instances found under {root}")
    return instances


def find_contact_body_link(usd_path: str, default: str = "base_link") -> str:
    """Find the rigid-body prim sub-path to target in an object's contact-sensor filter.

    Prefers a prim named ``default`` ("base_link", as produced by the URDF->USD
    pipeline); otherwise the first prim with RigidBodyAPI (fallback CollisionAPI),
    relative to the default prim. Falls back to ``default`` on any failure.

    Args:
        usd_path (str): Path to the asset's .usd file.
        default (str): Link name to prefer and fall back to.

    Returns:
        str: Sub-path to append after "{ENV}/<obj>" ("" if the body is the asset root).
    """
    try:
        from pxr import Usd, UsdPhysics
    except Exception:
        return default
    try:
        stage = Usd.Stage.Open(usd_path)
        if stage is None:
            return default
        root = stage.GetDefaultPrim()
        if not root or not root.IsValid():
            return default

        root_path = root.GetPath().pathString
        rigid = collider = None
        for prim in Usd.PrimRange(root):
            if prim.GetName() == default:
                return default
            if rigid is None and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                rigid = prim
            if collider is None and prim.HasAPI(UsdPhysics.CollisionAPI):
                collider = prim

        target = rigid or collider
        if target is not None:
            return target.GetPath().pathString[len(root_path) :].lstrip("/")
    except Exception as e:
        print(f"[WARNING] find_contact_body_link failed for {usd_path}: {e}")
    return default
