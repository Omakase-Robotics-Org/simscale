"""Runtime physics modification via the PhysX tensor API, plus small shared helpers.

The setters here use the PhysX tensor API (``root_view.*``) to update
runtime actors without reloading USD. Authored USD material changes can also
propagate while shapes remain attached to those materials. A previous tensor
material edit can detach them, making subsequent source-USD edits ineffective.

Limitation: PhysX 107.3 material tensors expose static/dynamic friction and
restitution, but their setter silently discards compliant-contact damping even
when stiffness is preserved. Do not use these material setters on compliant
actors that must retain damping. Combine modes are not exposed by
this three-value tensor API.

Contents:
    ``set_rigid_body_friction`` - friction on whole bodies (all collision shapes of the
        named links / the whole RigidObject).
    ``set_rigid_body_friction_by_prim_substring`` - friction on only the collision shapes
        whose USD prim path contains a substring (e.g. a cabinet ``handle_col`` shape).
    ``set_articulation_body_mass`` - fixed mass (and scaled inertia) on selected links.
    ``resolve_env_ids`` - normalize an ``env_ids`` argument to a tensor of indices.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import warp as wp
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg


def resolve_env_ids(env, env_ids, device=None) -> torch.Tensor:
    """Normalize an ``env_ids`` argument to a 1-D long tensor of env indices.

    Many runtime hooks accept ``env_ids`` as ``None`` (= all envs), a ``slice``, or a
    tensor of indices; this collapses those three forms so callers don't each
    re-implement the branching. Shared by the friction/mass events below and by the
    grasp-assist mechanisms in :mod:`simscale.utils.grasp`.

    Args:
        env: Object exposing ``num_envs`` and ``device`` (the task env / a scene).
        env_ids: ``None`` -> all envs; ``slice`` -> that slice of ``arange(num_envs)``;
            tensor -> the same indices (moved to ``device`` and cast to long).
        device: Target device. ``None`` uses ``env.device`` (pass ``"cpu"`` for the
            PhysX tensor-API buffers, which are indexed on CPU).

    Returns:
        torch.Tensor: Env indices, dtype ``torch.long``, on ``device``.
    """
    dev = env.device if device is None else device
    if env_ids is None:
        return torch.arange(env.num_envs, dtype=torch.long, device=dev)
    if isinstance(env_ids, slice):
        return torch.arange(env.num_envs, dtype=torch.long, device=dev)[env_ids]
    return torch.as_tensor(env_ids, device=dev, dtype=torch.long)


def _get_body_shape_slices(env, asset, asset_name, body_names):
    """Return ``[(body_name, start, end), ...]`` shape-index slices per body.

    Cached on the env as ``_friction_shape_slices_cache`` so the per-body
    physics-view walk only happens once per (asset, body_names) pair.
    """
    cache = getattr(env, "_friction_shape_slices_cache", None)
    if cache is None:
        cache = {}
        env._friction_shape_slices_cache = cache

    key = (asset_name, tuple(body_names))
    if key in cache:
        return cache[key]

    view = asset.root_view
    link_names = list(view.shared_metatype.link_names)

    num_shapes_per_body = []
    for link_path in view.link_paths[0]:
        rb_view = asset._physics_sim_view.create_rigid_body_view(link_path)
        num_shapes_per_body.append(rb_view.max_shapes)

    slices = []
    for name in body_names:
        if name not in link_names:
            raise ValueError(
                f"Body '{name}' not found on asset '{asset_name}'. "
                f"Available link names: {link_names}"
            )
        bid = link_names.index(name)
        start = sum(num_shapes_per_body[:bid])
        end = start + num_shapes_per_body[bid]
        if end == start:
            raise ValueError(
                f"Body '{name}' on asset '{asset_name}' has no collision "
                "shapes; cannot set friction on it."
            )
        slices.append((name, start, end))

    cache[key] = slices
    return slices


def set_rigid_body_friction(
    env,
    env_ids: torch.Tensor | slice | None,
    asset_cfg: SceneEntityCfg,
    body_names: list[str] | None = None,
    static_friction: float = 0.5,
    dynamic_friction: float | None = None,
    verbose: bool = False,
):
    """EventTerm: write PhysX friction on selected bodies at runtime.

    This explicitly updates the native actor material values on the
    very next step because it writes to PhysX's material buffers directly.

    Works for both ``Articulation`` (multi-body - pass ``body_names`` to pick
    which links) and ``RigidObject`` (single-body - ``body_names`` is ignored
    and all collision shapes on the body are updated).

    Args:
        env: ManagerBasedRLEnv instance (supplied by EventManager).
        env_ids: Tensor of env indices, ``slice(None)``, or ``None`` (= all).
        asset_cfg: SceneEntityCfg naming the asset (e.g. ``left_arm`` or ``obj_0``).
        body_names: Link names whose collision shapes will be updated. Required
            for ``Articulation`` assets. Ignored for ``RigidObject`` (which has
            only one body).
        static_friction: New static friction value.
        dynamic_friction: New dynamic friction. Defaults to ``static_friction``.
        verbose: If True, print a ``[FRICTION]`` log line per call.
    """
    asset: Articulation | RigidObject = env.scene[asset_cfg.name]
    view = asset.root_view

    env_ids_cpu = resolve_env_ids(env, env_ids, device="cpu")
    if env_ids_cpu.numel() == 0:
        return

    dyn = static_friction if dynamic_friction is None else dynamic_friction

    # get -> modify selected slice -> set back. Sparse set is not supported.
    mats = wp.to_torch(view.get_material_properties()).clone()

    if isinstance(asset, RigidObject):
        # Single-body rigid object: write to every collision shape.
        # Tensor shape is (num_envs, num_shapes, 3); no per-body slice walk needed.
        num_shapes = mats.shape[1]
        if verbose:
            first_env = int(env_ids_cpu[0].item())
            prev_static = float(mats[first_env, 0, 0].item())
            prev_dynamic = float(mats[first_env, 0, 1].item())
            print(
                f"[FRICTION] asset='{asset_cfg.name}' (rigid) "
                f"shapes=[0:{num_shapes}] envs={env_ids_cpu.tolist()} "
                f"static {prev_static:.3f} -> {static_friction:.3f}, "
                f"dynamic {prev_dynamic:.3f} -> {dyn:.3f}"
            )
        mats[env_ids_cpu, :, 0] = static_friction
        mats[env_ids_cpu, :, 1] = dyn
        view.set_material_properties(wp.from_torch(mats), wp.from_torch(env_ids_cpu.to(torch.int32)))
        return

    # Articulation path - slice per requested body.
    if not body_names:
        raise ValueError(
            f"set_rigid_body_friction: ``body_names`` is required for "
            f"Articulation assets (got asset='{asset_cfg.name}')."
        )
    slices = _get_body_shape_slices(env, asset, asset_cfg.name, body_names)

    if verbose:
        first_env = int(env_ids_cpu[0].item())
        for name, s, e in slices:
            prev_static = float(mats[first_env, s, 0].item())
            prev_dynamic = float(mats[first_env, s, 1].item())
            print(
                f"[FRICTION] asset='{asset_cfg.name}' body='{name}' "
                f"shapes=[{s}:{e}] envs={env_ids_cpu.tolist()} "
                f"static {prev_static:.3f} -> {static_friction:.3f}, "
                f"dynamic {prev_dynamic:.3f} -> {dyn:.3f}"
            )

    for _, s, e in slices:
        mats[env_ids_cpu, s:e, 0] = static_friction
        mats[env_ids_cpu, s:e, 1] = dyn

    view.set_material_properties(wp.from_torch(mats), wp.from_torch(env_ids_cpu.to(torch.int32)))


def _find_shape_indices_by_prim_substring(
    env,
    asset,
    asset_name: str,
    substring: str | Sequence[str],
    exclude_substring: str | Sequence[str] | None = None,
) -> list[int]:
    """Return shape indices whose USD prim path matches the requested substrings.

    A string or sequence of strings may be supplied for either argument. Inclusion
    is OR across ``substring`` values; exclusion is OR across
    ``exclude_substring`` values. An empty inclusion string matches every collision
    prim, which is useful for selecting the complement of a semantic group.

    Walks the USD stage once per (asset, include patterns, exclude patterns)
    and caches the result on the env. Assumes PhysX assigns per-link
    shape indices in USD prim-traversal order (the standard IsaacLab
    behavior for converted URDFs).

    Cabinet collision prims follow the naming convention
    ``{link_name}_col_{idx}`` for the body and ``{link_name}_handle_col_{idx}``
    for the handle. Use ``substring='handle_col'`` for handle shapes. Use
    ``substring='_col_', exclude_substring='handle_col'`` for the other shapes.
    """
    import omni.usd
    from pxr import Usd, UsdPhysics

    def _patterns(value: str | Sequence[str] | None) -> tuple[str, ...]:
        if value is None:
            return ()
        if isinstance(value, str):
            return (value,)
        return tuple(str(item) for item in value)

    include_patterns = _patterns(substring)
    exclude_patterns = _patterns(exclude_substring)
    if not include_patterns:
        raise ValueError("substring must contain at least one pattern")

    cache_attr = "_shape_indices_by_prim_substrings_cache"
    cache = getattr(env, cache_attr, None)
    if cache is None:
        cache = {}
        setattr(env, cache_attr, cache)
    cache_key = (asset_name, include_patterns, exclude_patterns)
    if cache_key in cache:
        return cache[cache_key]

    stage = omni.usd.get_context().get_stage()
    view = asset.root_view
    matched_indices: list[int] = []
    global_offset = 0

    # link_paths[0] = list of link prim paths for env 0. Shape indices
    # for env 0 mirror those for every other env (parallel envs share
    # the same articulation topology).
    for link_path in view.link_paths[0]:
        link_path_str = str(link_path)
        link_prim = stage.GetPrimAtPath(link_path_str)
        if link_prim.IsValid():
            shape_idx_in_link = 0
            for prim in Usd.PrimRange(link_prim):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                prim_path_str = str(prim.GetPath())
                if any(pattern in prim_path_str for pattern in include_patterns) and not any(
                    pattern in prim_path_str for pattern in exclude_patterns
                ):
                    matched_indices.append(global_offset + shape_idx_in_link)
                shape_idx_in_link += 1

        # Advance the global shape offset by this link's shape count.
        rb_view = asset._physics_sim_view.create_rigid_body_view(link_path_str)
        global_offset += rb_view.max_shapes

    cache[cache_key] = matched_indices
    return matched_indices


def set_rigid_body_friction_by_prim_substring(
    env,
    env_ids: torch.Tensor | slice | None,
    asset_cfg: SceneEntityCfg,
    prim_substring: str | Sequence[str],
    static_friction: float,
    dynamic_friction: float | None = None,
    exclude_substring: str | Sequence[str] | None = None,
    verbose: bool = False,
):
    """EventTerm: write PhysX friction to the subset of collision shapes
    whose USD prim paths contain ``prim_substring`` and (optionally) do
    NOT contain ``exclude_substring``.

    Unlike ``set_rigid_body_friction`` which operates at the body/link
    level, this lets you target SPECIFIC collision shapes inside a
    multi-shape link. Use case: an articulation whose link bundles
    geometrically-distinct collision prims (e.g. a drawer link with
    both ``link_*_body_col_*`` shapes and ``link_*_handle_col_*``
    shapes) - passing ``prim_substring='handle_col'`` modulates the
    handle's friction while leaving the drawer body untouched.

    Complementary case - body-only (zero out the drawer face / cabinet
    shell so finger contact there is frictionless), call with
    ``prim_substring='_col_', exclude_substring='handle_col'``.

    Args:
        env: Environment containing the target asset.
        env_ids: Environments whose material properties to update.
        asset_cfg: Scene entity containing the collision shapes.
        prim_substring: substring, or alternative substrings, searched in each
            collision prim's USD path. A shape matching any one is modified.
        static_friction: new static friction value for matched shapes.
        dynamic_friction: new dynamic friction. Defaults to
            ``static_friction``.
        exclude_substring: if set, prims whose paths contain this substring, or
            any one of these substrings, are skipped even if they match
            ``prim_substring``.
            Used for "match all collision prims EXCEPT the handle".
        verbose: log a ``[FRICTION]`` line per call.
    """
    asset: Articulation | RigidObject = env.scene[asset_cfg.name]
    view = asset.root_view

    env_ids_cpu = resolve_env_ids(env, env_ids, device="cpu")
    if env_ids_cpu.numel() == 0:
        return

    shape_indices = _find_shape_indices_by_prim_substring(
        env, asset, asset_cfg.name, prim_substring, exclude_substring
    )
    if not shape_indices:
        if verbose:
            print(
                f"[FRICTION] asset='{asset_cfg.name}' "
                f"no shapes match prim_substring='{prim_substring}'"
                f"{'' if exclude_substring is None else f', exclude={exclude_substring!r}'}; skipping."
            )
        return

    dyn = static_friction if dynamic_friction is None else dynamic_friction
    mats = wp.to_torch(view.get_material_properties()).clone()

    if verbose:
        first_env = int(env_ids_cpu[0].item())
        prev_static = float(mats[first_env, shape_indices[0], 0].item())
        prev_dynamic = float(mats[first_env, shape_indices[0], 1].item())
        excl_str = "" if exclude_substring is None else f" exclude='{exclude_substring}'"
        print(
            f"[FRICTION] asset='{asset_cfg.name}' "
            f"prim_substring='{prim_substring}'{excl_str} "
            f"shapes={shape_indices} envs={env_ids_cpu.tolist()} "
            f"static {prev_static:.3f} -> {static_friction:.3f}, "
            f"dynamic {prev_dynamic:.3f} -> {dyn:.3f}"
        )

    for shape_idx in shape_indices:
        mats[env_ids_cpu, shape_idx, 0] = static_friction
        mats[env_ids_cpu, shape_idx, 1] = dyn

    view.set_material_properties(wp.from_torch(mats), wp.from_torch(env_ids_cpu.to(torch.int32)))


def set_articulation_body_mass(
    env,
    env_ids: torch.Tensor | slice | None,
    asset_cfg: SceneEntityCfg,
    mass: float,
    recompute_inertia: bool = True,
    verbose: bool = False,
):
    """EventTerm: write a fixed mass to selected bodies of an articulation.

    Use ``SceneEntityCfg("obj_X", body_names=[...])`` to target specific
    links. Inertia is scaled by the mass ratio so the body's rotational
    dynamics remain proportionally correct (matches IsaacLab's own
    ``randomize_rigid_body_mass`` recompute path).

    Args:
        env: Environment containing the articulation.
        env_ids: Environments whose body mass to update.
        asset_cfg: must resolve to an Articulation; ``body_names`` selects
            which links to override (defaults to ALL links if unset -
            usually NOT what you want for a multi-link articulation).
        mass: new mass value in kg.
        recompute_inertia: if True, scale the body's diagonal inertia by
            the new/old mass ratio.
        verbose: print one ``[MASS]`` line per call.
    """
    asset: Articulation | RigidObject = env.scene[asset_cfg.name]
    view = asset.root_view

    env_ids_cpu = resolve_env_ids(env, env_ids, device="cpu")
    if env_ids_cpu.numel() == 0:
        return

    # Resolve body_ids the same way IsaacLab's own mass event does.
    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    else:
        body_ids = torch.as_tensor(asset_cfg.body_ids, dtype=torch.int, device="cpu")

    masses = wp.to_torch(view.get_masses()).clone()
    prev_masses = masses[env_ids_cpu[:, None], body_ids].clone()
    masses[env_ids_cpu[:, None], body_ids] = float(mass)
    view.set_masses(wp.from_torch(masses), wp.from_torch(env_ids_cpu.to(torch.int32)))

    if recompute_inertia:
        # Scale inertia by mass ratio (per-body). Avoid div-by-zero by clamping previous mass.
        ratios = float(mass) / torch.clamp(prev_masses, min=1e-9)
        inertias = wp.to_torch(view.get_inertias()).clone()
        # inertias shape: (num_envs, num_bodies, 9) for Articulation.
        inertias[env_ids_cpu[:, None], body_ids] *= ratios.unsqueeze(-1)
        view.set_inertias(wp.from_torch(inertias), wp.from_torch(env_ids_cpu.to(torch.int32)))

    if verbose:
        prev_first = float(prev_masses[0, 0].item()) if prev_masses.numel() > 0 else float("nan")
        print(
            f"[MASS] asset='{asset_cfg.name}' "
            f"body_ids={body_ids.tolist()} envs={env_ids_cpu.tolist()} "
            f"{prev_first:.3f} kg -> {mass:.3f} kg"
        )


def set_articulation_body_total_mass(
    env,
    env_ids: torch.Tensor | slice | None,
    asset_cfg: SceneEntityCfg,
    total_mass: float,
    recompute_inertia: bool = True,
    verbose: bool = False,
):
    """EventTerm: set the combined mass of selected articulation bodies.

    Existing per-body mass ratios are preserved. This lets a cabinet housing be
    treated as one mass group even when a converter represents the stationary
    structure with more than one rigid body.
    """
    if total_mass <= 0.0:
        raise ValueError(f"total_mass must be positive, got {total_mass}")

    asset: Articulation | RigidObject = env.scene[asset_cfg.name]
    view = asset.root_view
    env_ids_cpu = resolve_env_ids(env, env_ids, device="cpu")
    if env_ids_cpu.numel() == 0:
        return

    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    else:
        body_ids = torch.as_tensor(asset_cfg.body_ids, dtype=torch.int, device="cpu")
    if body_ids.numel() == 0:
        raise ValueError(f"No bodies selected for asset '{asset_cfg.name}'")

    masses = wp.to_torch(view.get_masses()).clone()
    previous_masses = masses[env_ids_cpu[:, None], body_ids].clone()
    previous_totals = previous_masses.sum(dim=1, keepdim=True)
    positive_totals = previous_totals > 1e-9
    equal_masses = torch.full_like(
        previous_masses, float(total_mass) / body_ids.numel()
    )
    scaled_masses = previous_masses * (
        float(total_mass) / torch.clamp(previous_totals, min=1e-9)
    )
    new_masses = torch.where(positive_totals, scaled_masses, equal_masses)
    masses[env_ids_cpu[:, None], body_ids] = new_masses
    view.set_masses(wp.from_torch(masses), wp.from_torch(env_ids_cpu.to(torch.int32)))

    if recompute_inertia:
        ratios = new_masses / torch.clamp(previous_masses, min=1e-9)
        inertias = wp.to_torch(view.get_inertias()).clone()
        inertias[env_ids_cpu[:, None], body_ids] *= ratios.unsqueeze(-1)
        view.set_inertias(wp.from_torch(inertias), wp.from_torch(env_ids_cpu.to(torch.int32)))

    if verbose:
        previous_first = float(previous_totals[0, 0].item())
        print(
            f"[MASS] asset='{asset_cfg.name}' body_ids={body_ids.tolist()} "
            f"envs={env_ids_cpu.tolist()} total {previous_first:.3f} kg -> "
            f"{total_mass:.3f} kg"
        )
