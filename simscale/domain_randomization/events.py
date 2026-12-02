"""Apply material and lighting randomization to an Isaac Lab environment."""

from __future__ import annotations
from typing import TYPE_CHECKING, List, Optional, Dict, Any

import torch
import numpy as np

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

from .configs import DomainRandomizationCfg
from .materials import MaterialLibrary
from .lighting import LightingRandomizer
from .properties import MaterialPropertyRandomizer, ObjectMaterialLibrary


def _find_dome_light_path(stage) -> Optional[str]:
    """Locate a dome light prim path in the stage, checking common paths then traversing.

    Args:
        stage: USD stage.

    Returns:
        None or str: Prim path of the first dome light found, or None.
    """
    try:
        from pxr import UsdLux
    except ImportError:
        return None

    # Common paths to check
    paths_to_check = [
        "/World/Light",
        "/World/DomeLight",
        "/World/skyLight",
        "/World/Lighting/DomeLight",
    ]

    for path in paths_to_check:
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid() and prim.IsA(UsdLux.DomeLight):
            return path

    # Search for any dome light
    for prim in stage.Traverse():
        if prim.IsA(UsdLux.DomeLight):
            return str(prim.GetPath())

    return None


def _iter_visual_geometry(root_prim) -> List[Any]:
    """Return visible render geometry below an asset root without relying on prim names."""
    try:
        from pxr import Usd, UsdGeom
    except ImportError:
        return []

    visual_prims = []
    for prim in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        # URDF converters commonly author collision geometry with purpose=guide.
        # A visible Gprim that also carries CollisionAPI is still a valid visual,
        # so schema presence alone must not exclude it.
        if imageable.ComputePurpose() == UsdGeom.Tokens.guide:
            continue
        visual_prims.append(prim)
    return visual_prims


def _has_effective_visual_material(prim, material_path: str) -> bool:
    """Check that every standard render purpose resolves to one material."""
    try:
        from pxr import UsdShade
    except ImportError:
        return False

    binding_api = UsdShade.MaterialBindingAPI(prim)
    for purpose in (
        UsdShade.Tokens.allPurpose,
        UsdShade.Tokens.full,
        UsdShade.Tokens.preview,
    ):
        material, _ = binding_api.ComputeBoundMaterial(purpose)
        if not material or str(material.GetPath()) != material_path:
            return False
    return True


def _prim_carries_physics(prim) -> bool:
    """Whether authoring a material relationship on ``prim`` risks a physics resync."""
    try:
        from pxr import UsdPhysics
    except ImportError:
        return True

    if (
        prim.HasAPI(UsdPhysics.RigidBodyAPI)
        or prim.HasAPI(UsdPhysics.CollisionAPI)
        or prim.HasAPI(UsdPhysics.MassAPI)
        or prim.HasAPI(UsdPhysics.ArticulationRootAPI)
        or prim.IsA(UsdPhysics.Joint)
    ):
        return True

    # PhysX extension schemas are not all represented by pxr.UsdPhysics, but
    # their applied-schema tokens consistently contain "Physics" or "Physx".
    return any(
        "Physics" in str(schema) or "Physx" in str(schema)
        for schema in prim.GetAppliedSchemas()
    )


def _nearest_physics_body_ancestor(visual_prim, root_prim):
    """Return the closest rigid/articulation body that contains ``visual_prim``."""
    try:
        from pxr import UsdPhysics
    except ImportError:
        return None

    root_path = root_prim.GetPath()
    current = visual_prim
    while current and current.IsValid() and current.GetPath().HasPrefix(root_path):
        if (
            current.HasAPI(UsdPhysics.RigidBodyAPI)
            or current.HasAPI(UsdPhysics.ArticulationRootAPI)
        ):
            return current
        if current == root_prim:
            break
        current = current.GetParent()
    return None


def _safe_visual_binding_site(visual_prim, root_prim):
    """Find a writable, visual-only binding site below the relevant physics body.

    Instance-proxy geometry cannot be edited directly. Its first non-proxy
    ancestor is the local instance root, which is writable and can carry a
    ``strongerThanDescendants`` material override. The target must remain below
    the closest rigid/articulation body: authoring a binding on an asset root or
    physics body can make PhysX rebuild the body from its authored reset pose.
    """
    root_path = root_prim.GetPath()
    physics_body = _nearest_physics_body_ancestor(visual_prim, root_prim)
    physics_path = physics_body.GetPath() if physics_body else None

    candidate = visual_prim
    while candidate and candidate.IsValid() and candidate.GetPath().HasPrefix(root_path):
        if not candidate.IsInstanceProxy():
            candidate_path = candidate.GetPath()
            below_asset_root = candidate != root_prim
            below_physics_body = (
                physics_path is None
                or (candidate_path != physics_path and candidate_path.HasPrefix(physics_path))
            )
            if below_asset_root and below_physics_body and not _prim_carries_physics(candidate):
                return candidate
        if candidate == root_prim:
            break
        candidate = candidate.GetParent()
    return None


def _bind_material_path_at_safe_visual_sites(
    stage,
    root_prim,
    library: MaterialLibrary,
    material_path: str,
) -> bool:
    """Bind one material through writable visual sites without touching physics roots."""
    visual_prims = _iter_visual_geometry(root_prim)
    if not visual_prims:
        print(f"[WARNING] No visible geometry found below material target {root_prim.GetPath()}")
        return False

    targets = {}
    unsafe_visuals = []
    for visual_prim in visual_prims:
        target = _strong_visual_binding_owner(visual_prim, root_prim)
        if target is None:
            unsafe_visuals.append(str(visual_prim.GetPath()))
            continue
        targets[str(target.GetPath())] = target

    if unsafe_visuals:
        print(
            f"[WARNING] Skipping material override for {root_prim.GetPath()}: "
            f"no writable visual-only binding site for {unsafe_visuals[0]}"
        )
        return False

    for target_path in targets:
        if not library.bind_to_prim(stage, target_path, material_path):
            return False

    unresolved = [
        str(prim.GetPath())
        for prim in visual_prims
        if not _has_effective_visual_material(prim, material_path)
    ]
    if unresolved:
        print(
            f"[WARNING] Safe material override below {root_prim.GetPath()} did not control "
            f"{len(unresolved)} visual prim(s), including {unresolved[0]}"
        )
        return False
    return True


def _bind_material_at_safe_visual_sites(
    stage,
    root_prim,
    library: MaterialLibrary,
    object_name: Optional[str] = None,
) -> bool:
    """Sample one coherent material and bind it only at safe visual sites."""
    material_path = library.get_random_material(object_name=object_name)
    if not material_path:
        print(f"[WARNING] No random material available for {object_name or root_prim.GetName()}")
        return False
    return _bind_material_path_at_safe_visual_sites(stage, root_prim, library, material_path)


def _strong_visual_binding_owner(visual_prim, root_prim):
    """Find a safe writable strong direct binding target for a visual Gprim.

    Converter-generated assets often bind a neutral material on an ancestor
    Xform using ``strongerThanDescendants``. Rebinding that owner preserves
    optional per-part material groups. Effective bindings are queried rather
    than inferred from relationship names, which also detects collection-based
    converter output. Collection bindings, instance proxies, and owners shared by
    multiple groups may require the grouped binder's visual-site fallback. For
    an instance proxy, the target is its first writable instance ancestor below
    the physics body, rather than the live asset or rigid-body root.
    """
    try:
        from pxr import UsdShade
    except ImportError:
        return None

    root_path = root_prim.GetPath()
    lineage = []
    current = visual_prim
    while current and current.IsValid() and current.GetPath().HasPrefix(root_path):
        lineage.append(current)
        if current == root_prim:
            break
        current = current.GetParent()

    if not lineage or lineage[-1] != root_prim:
        return None

    owners = set()
    binding_api = UsdShade.MaterialBindingAPI(visual_prim)
    for purpose in (
        UsdShade.Tokens.allPurpose,
        UsdShade.Tokens.full,
        UsdShade.Tokens.preview,
    ):
        _, relationship = binding_api.ComputeBoundMaterial(purpose)
        if not relationship:
            continue
        relationship_name = relationship.GetName()
        if ":collection:" in relationship_name:
            return None
        strength = UsdShade.MaterialBindingAPI.GetMaterialBindingStrength(relationship)
        if strength == UsdShade.Tokens.strongerThanDescendants:
            owners.add(str(relationship.GetPrim().GetPath()))

    # Choose the root-most effective strong owner. Writing all three visual
    # purposes there overrides any purpose-specific binding farther down.
    for candidate in reversed(lineage):
        if str(candidate.GetPath()) in owners:
            return _safe_visual_binding_site(candidate, root_prim)

    return _safe_visual_binding_site(visual_prim, root_prim)


def _is_visual_material_relationship(relationship) -> bool:
    """Whether a USD relationship controls rendering rather than physics material."""
    name = relationship.GetName()
    if name == "material:binding:physics":
        return False
    if name.startswith("material:binding:collection:physics:"):
        return False
    return name == "material:binding" or name.startswith("material:binding:")


def _bind_material_assignments_at_geometry(
    stage,
    root_prim,
    library: MaterialLibrary,
    assignments,
) -> bool:
    """Split shared converter bindings at visual Gprims without touching physics schemas.

    Some converters bind one ``strongerThanDescendants`` material at the asset root or use a
    collection spanning both a handle and its drawer. Distinct descendant bindings cannot win
    until that visual-only relationship is blocked in the runtime layer. Relationship target
    edits emit property notices only; unlike ``MaterialBindingAPI.Apply()``, they do not resync
    the rigid/articulation prim itself.
    """
    root_path = root_prim.GetPath()

    # Preflight every edit before changing any relationship. A strong visual
    # binding on an asset/rigid/articulation root cannot be cleared safely while
    # simulation is live; in that case the caller falls back to one material on
    # the available visual-only sites (or skips the asset).
    for visual_prim, _, _ in assignments:
        if _safe_visual_binding_site(visual_prim, root_prim) != visual_prim:
            return False
        current = visual_prim.GetParent()
        while current and current.IsValid() and current.GetPath().HasPrefix(root_path):
            if current.IsInstanceProxy():
                return False
            for relationship in current.GetRelationships():
                if _is_visual_material_relationship(relationship):
                    if current == root_prim or _prim_carries_physics(current):
                        return False
            if current == root_prim:
                break
            current = current.GetParent()

    for visual_prim, _, _ in assignments:
        current = visual_prim.GetParent()
        while current and current.IsValid() and current.GetPath().HasPrefix(root_path):
            for relationship in current.GetRelationships():
                if _is_visual_material_relationship(relationship):
                    relationship.SetTargets([])
            if current == root_prim:
                break
            current = current.GetParent()

    for visual_prim, material_path, _ in assignments:
        if not library.bind_to_prim(stage, str(visual_prim.GetPath()), material_path):
            return False
    return True


def _bind_material_buckets(
    stage,
    root_prim,
    library: MaterialLibrary,
    buckets: Dict[str, List[Any]],
    object_name: Optional[str],
) -> bool:
    """Apply one material per visual group, with a visual-only fallback."""
    assignments = []
    for group_name, prims in buckets.items():
        if not prims:
            continue
        material_path = library.get_random_material(object_name=object_name)
        if not material_path:
            continue
        assignments.extend((prim, material_path, group_name) for prim in prims)

    if not assignments:
        return _bind_material_at_safe_visual_sites(
            stage, root_prim, library, object_name=object_name
        )

    targets: Dict[str, Dict[str, Any]] = {}
    fallback_reason = None
    for visual_prim, material_path, group_name in assignments:
        target = _strong_visual_binding_owner(visual_prim, root_prim)
        if target is None:
            fallback_reason = f"non-writable material owner for {visual_prim.GetPath()}"
            break
        target_path = str(target.GetPath())
        entry = targets.setdefault(target_path, {"prim": target, "materials": set(), "groups": set()})
        entry["materials"].add(material_path)
        entry["groups"].add(group_name)
        if len(entry["materials"]) > 1:
            fallback_reason = (
                f"shared binding owner {target_path} spans groups {sorted(entry['groups'])}"
            )
            break

    if fallback_reason is not None:
        print(
            f"[INFO] Splitting shared visual binding for {object_name or root_prim.GetName()} "
            f"at geometry prims ({fallback_reason})"
        )
        if not _bind_material_assignments_at_geometry(
            stage, root_prim, library, assignments
        ):
            print(
                f"[WARNING] Cannot safely split material groups for "
                f"{object_name or root_prim.GetName()}; using one material on safe visual sites"
            )
            return _bind_material_path_at_safe_visual_sites(
                stage,
                root_prim,
                library,
                assignments[0][1],
            )
        targets = {}

    for entry in targets.values():
        material_path = next(iter(entry["materials"]))
        if not library.bind_to_prim(stage, str(entry["prim"].GetPath()), material_path):
            print(
                f"[WARNING] Grouped material binding failed for "
                f"{object_name or root_prim.GetName()}; using one material on safe visual sites"
            )
            return _bind_material_path_at_safe_visual_sites(
                stage,
                root_prim,
                library,
                assignments[0][1],
            )

    unresolved = [
        (str(prim.GetPath()), material_path)
        for prim, material_path, _ in assignments
        if not _has_effective_visual_material(prim, material_path)
    ]
    if unresolved:
        prim_path, expected_material = unresolved[0]
        print(
            f"[WARNING] Grouped material override for {object_name or root_prim.GetName()} "
            f"did not control {prim_path} with {expected_material}; using one material "
            f"on safe visual sites"
        )
        return _bind_material_path_at_safe_visual_sites(
            stage,
            root_prim,
            library,
            assignments[0][1],
        )
    return True


def _bind_material_ungrouped(
    stage,
    root_prim,
    library: MaterialLibrary,
    object_name: Optional[str] = None,
) -> bool:
    """Bind one shared material through safe visual sites below an asset root."""
    return _bind_material_buckets(
        stage,
        root_prim,
        library,
        {"object": _iter_visual_geometry(root_prim)},
        object_name,
    )


def _bind_material_grouped(
    stage,
    root_prim,
    library: MaterialLibrary,
    object_name: Optional[str] = None,
    prim_groups: Optional[Dict[str, List[str]]] = None,
) -> bool:
    """Bind one sampled material to every visual mesh in a USD path group.

    A mesh belongs to a group when its prim path contains one of the group's
    patterns. Group meshes that should look like a single piece of material.

    Args:
        stage: USD stage.
        root_prim: Subtree root (typically ``/World/envs/env_N/obj_0``).
        library (MaterialLibrary): Material library for sampling.
        object_name (None or str): Forwarded to ``library.get_random_material``
            so per-object category filters (``PerObjectMaterialCfg``) apply.
        prim_groups (None or dict): ``{group_name: [substring_patterns]}``. A
            Mesh prim whose path contains a substring from a group's list is
            assigned to that group; the first matching group wins (dict
            iteration order). Prims matching no group go to the implicit
            ``"default"`` group. If None or empty, one shared material is
            rebound through the asset's safe visual binding sites.
    """
    if not prim_groups:
        return _bind_material_ungrouped(stage, root_prim, library, object_name=object_name)

    # Walk the subtree and bucket visual prims by group.
    buckets: Dict[str, List[Any]] = {"default": []}
    for name in prim_groups:
        buckets.setdefault(name, [])

    for prim in _iter_visual_geometry(root_prim):
        path_str = str(prim.GetPath())
        chosen = "default"
        for group_name, patterns in prim_groups.items():
            if group_name != "default" and any(pattern in path_str for pattern in patterns):
                chosen = group_name
                break
        buckets[chosen].append(prim)

    return _bind_material_buckets(stage, root_prim, library, buckets, object_name)


def _semantic_roles_for_prim(prim, root_prim) -> set[str]:
    """Collect portable semantic roles authored on a visual prim or its ancestors."""
    roles = set()
    root_path = root_prim.GetPath()
    current = prim
    while current and current.IsValid() and current.GetPath().HasPrefix(root_path):
        attribute = current.GetAttribute("asset:semanticRoles")
        value = attribute.Get() if attribute and attribute.HasAuthoredValueOpinion() else None
        if isinstance(value, str):
            roles.add(value)
        elif value is not None:
            roles.update(str(item) for item in value)
        if current == root_prim:
            break
        current = current.GetParent()
    return roles


def _bind_material_grouped_by_semantic_role(
    stage,
    root_prim,
    library: MaterialLibrary,
    object_name: Optional[str] = None,
    semantic_groups: Optional[Dict[str, str]] = None,
) -> bool:
    """Share one material per portable semantic role group.

    ``semantic_groups`` maps a material group name to a role stored in the
    visual prim's ``asset:semanticRoles`` token-array attribute. The first
    matching group wins, and untagged visual geometry shares the implicit
    ``default`` group. Asset-specific names remain confined to the converter's
    semantic declaration rather than leaking into task code.
    """
    if not semantic_groups:
        return _bind_material_ungrouped(stage, root_prim, library, object_name=object_name)

    buckets: Dict[str, List[Any]] = {"default": []}
    for name in semantic_groups:
        buckets.setdefault(name, [])

    for prim in _iter_visual_geometry(root_prim):
        roles = _semantic_roles_for_prim(prim, root_prim)
        chosen = "default"
        for group_name, semantic_role in semantic_groups.items():
            if semantic_role in roles:
                chosen = group_name
                break
        buckets[chosen].append(prim)

    return _bind_material_buckets(stage, root_prim, library, buckets, object_name)


def _bind_random_material_for_asset(
    stage,
    root_prim,
    library: MaterialLibrary,
    object_name: Optional[str] = None,
    prim_groups: Optional[Dict[str, List[str]]] = None,
    semantic_groups: Optional[Dict[str, str]] = None,
) -> bool:
    """Select the portable grouping strategy and bind a random visual material."""
    if semantic_groups:
        return _bind_material_grouped_by_semantic_role(
            stage,
            root_prim,
            library,
            object_name=object_name,
            semantic_groups=semantic_groups,
        )
    if prim_groups:
        return _bind_material_grouped(
            stage,
            root_prim,
            library,
            object_name=object_name,
            prim_groups=prim_groups,
        )
    return _bind_material_ungrouped(stage, root_prim, library, object_name=object_name)


def _apply_color_tint_recursive(stage, prim, tint_range: tuple) -> None:
    """Apply a single random diffuse tint in-place to every bound material in a subtree.

    Modifies the shader in place without swapping the material, so the original
    texture is preserved while its color shifts slightly. One tint is sampled
    per top-level call and shared across all meshes of the asset so it looks
    uniformly tinted.

    Args:
        stage: USD stage.
        prim: Root prim to traverse.
        tint_range (tuple): (min, max) for each RGB channel of the tint multiplier.
    """
    try:
        from pxr import UsdShade, Sdf, Gf
    except ImportError:
        return

    # Sample one tint for the whole asset (called once per asset root)
    tint = Gf.Vec3f(
        float(np.random.uniform(*tint_range)),
        float(np.random.uniform(*tint_range)),
        float(np.random.uniform(*tint_range)),
    )

    def _apply(p):
        # Find material binding on this prim
        binding_api = UsdShade.MaterialBindingAPI(p)
        mat, _ = binding_api.ComputeBoundMaterial()
        if mat:
            # Find the shader within the material
            for child in mat.GetPrim().GetChildren():
                shader = UsdShade.Shader(child)
                if shader:
                    tint_input = shader.GetInput("diffuse_tint")
                    if tint_input:
                        tint_input.Set(tint)
                    else:
                        shader.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(tint)
                    break  # one shader per material is enough

        for child in p.GetChildren():
            _apply(child)

    _apply(prim)


class DomainRandomizationManager:
    """Manage one environment's appearance assets, reset events, and step intervals."""

    def __init__(self, cfg: DomainRandomizationCfg, env_name: Optional[str] = None):
        """Initialize the manager.

        Args:
            cfg (DomainRandomizationCfg): Domain randomization configuration.
            env_name (None or str): Environment name, kept for logging/back-compat.
                The objects to randomize come from ``cfg.materials.object_names``
                (set by ``configure_domain_randomization`` from the task's objects
                or the YAML ``domain_randomization`` section).
        """
        self.cfg = cfg
        self._env_name = env_name
        self._material_library: Optional[MaterialLibrary] = None
        self._material_properties = None
        self._lighting_randomizer: Optional[LightingRandomizer] = None
        self._env: Optional["ManagerBasedEnv"] = None
        self._initialized = False
        self._step_count = 0  # Track steps for interval-based randomization

    @property
    def is_enabled(self) -> bool:
        """Whether domain randomization is enabled.

        Returns:
            bool: The master enabled flag.
        """
        return self.cfg.enabled

    def initialize(self, env: "ManagerBasedEnv") -> bool:
        """Preload materials and set up the lighting randomizer for the environment.

        Args:
            env: The IsaacLab environment.

        Returns:
            bool: True if initialization succeeded.
        """
        if self._initialized:
            return True

        self._env = env

        if not self.cfg.enabled:
            print("[INFO] Domain randomization is disabled")
            self._initialized = True
            return True

        stage = env.sim.stage

        # Replacement and property edits are independent, ordered stages.
        if self.cfg.materials.enabled and self.cfg.materials.properties.enabled:
            self._material_properties = MaterialPropertyRandomizer(stage, self.cfg.materials.properties)
        # Initialize the library only when replacement is selected.
        if self.cfg.materials.enabled and self.cfg.materials.replacement_enabled:
            self._material_library = MaterialLibrary(self.cfg.materials)
            success = self._material_library.preload(stage)
            if not success:
                raise RuntimeError("Material replacement enabled but its library failed to load")

        # Initialize lighting randomizer
        if self.cfg.lighting.enabled:
            self._lighting_randomizer = LightingRandomizer(self.cfg.lighting)

            dome_light_path = _find_dome_light_path(stage)
            if dome_light_path:
                self._lighting_randomizer.set_dome_light_path(dome_light_path)
            success = self._lighting_randomizer.initialize(stage)
            if not success:
                print("[WARNING] Failed to initialize lighting randomizer")
                self.cfg.lighting.enabled = False

        self._initialized = True

        num_materials = self._material_library.num_materials if self._material_library else 0
        print(f"[INFO] Domain randomization initialized:")
        print(f"  - Materials: {self.cfg.materials.enabled} ({num_materials} variants)")
        print(f"  - Replacement: {self.cfg.materials.replacement_enabled and self.cfg.materials.enabled}")
        print(f"  - Properties: {self._material_properties is not None}")
        print(f"  - Lighting: {self.cfg.lighting.enabled}")

        return True

    def apply_randomization(self, env_ids: torch.Tensor) -> None:
        """Randomize materials (and global lighting) for the specified environments.

        Binds random materials to task objects (and optionally the workstation
        and robot arms), applies the in-place tint to the workstation/arms when
        enabled, and randomizes the global scene lighting.

        Args:
            env_ids (torch.Tensor): int, shape (N,); environment indices to randomize.
        """
        if not self.cfg.enabled or self._env is None:
            return

        stage = self._env.sim.stage

        # Get list of assets to randomize
        assets_to_randomize = []

        # Add task objects
        object_names = self.cfg.materials.object_names
        assets_to_randomize.extend(
            [(name, f"/World/envs/env_{{idx}}/{name}") for name in object_names]
        )

        # Add workstation if enabled
        if self.cfg.materials.randomize_workstation:
            assets_to_randomize.append(("Workstation", "/World/envs/env_{idx}/Workstation"))

        # Add robot arms if enabled
        if self.cfg.materials.randomize_robot_arms:
            assets_to_randomize.append(("LeftArm", "/World/envs/env_{idx}/LeftArm"))
            assets_to_randomize.append(("RightArm", "/World/envs/env_{idx}/RightArm"))

        # Material randomization. One coherent material is rebound through the
        # asset's visual binding owners, without structurally editing a live
        # rigid/articulation root. Optional groups preserve separate materials.
        if self.cfg.materials.enabled and self._material_library is not None:
            prim_groups_per_object = self.cfg.materials.prim_groups_per_object
            semantic_groups_per_object = self.cfg.materials.semantic_groups_per_object
            for env_idx in env_ids.tolist():
                for asset_name, path_template in assets_to_randomize:
                    prim_path = path_template.format(idx=env_idx)
                    prim = stage.GetPrimAtPath(prim_path)
                    if prim.IsValid():
                        # Extract object name from path (e.g., "/World/envs/env_0/obj_0" -> "obj_0")
                        # For workstation/arms, use the asset name directly
                        object_name = None
                        if asset_name in ["Workstation", "LeftArm", "RightArm"]:
                            object_name = asset_name
                        elif asset_name in self.cfg.materials.object_names:
                            object_name = asset_name

                        semantic_groups = semantic_groups_per_object.get(asset_name)
                        groups = prim_groups_per_object.get(asset_name)
                        library = self._material_library
                        if self._material_properties is not None:
                            library = ObjectMaterialLibrary(library, self._material_properties, prim_path)
                        _bind_random_material_for_asset(
                            stage,
                            prim,
                            library,
                            object_name=object_name,
                            prim_groups=groups,
                            semantic_groups=semantic_groups,
                        )

        if self.cfg.materials.enabled and self._material_properties is not None:
            for env_idx in env_ids.tolist():
                for _, path_template in assets_to_randomize:
                    prim = stage.GetPrimAtPath(path_template.format(idx=env_idx))
                    if prim.IsValid():
                        self._material_properties.apply(prim)

        # In-place color tint for workstation and robot arms (keeps original textures)
        if self.cfg.materials.enabled and self.cfg.materials.tint_workstation_and_robots:
            tint_targets = []
            tint_targets.append("/World/envs/env_{idx}/Workstation")
            tint_targets.append("/World/envs/env_{idx}/LeftArm")
            tint_targets.append("/World/envs/env_{idx}/RightArm")
            for env_idx in env_ids.tolist():
                for path_template in tint_targets:
                    prim_path = path_template.format(idx=env_idx)
                    prim = stage.GetPrimAtPath(prim_path)
                    if prim.IsValid():
                        _apply_color_tint_recursive(stage, prim, self.cfg.materials.tint_range)

        # Lighting randomization (global)
        if self.cfg.lighting.enabled and self._lighting_randomizer is not None:
            self._lighting_randomizer.randomize(stage)

    def refresh_property_rendering(self, env_ids):
        """Refresh observations after appearance edits without stepping physics."""
        if self._material_properties is None:
            return False
        cameras = [sensor for sensor in self._env.scene.sensors.values()
                   if 'rgb' in getattr(sensor.cfg, 'data_types', [])]
        if not cameras:
            return False
        if self._env.has_rtx_sensors:
            import omni.usd
            omni.usd.get_context().reset_renderer_accumulation()
        for camera in cameras:
            camera.reset(env_ids)
        for _ in range(self.cfg.materials.properties.render_settle_frames):
            self._env.sim.render()
        for camera in cameras:
            camera.update(0.0, force_recompute=True)
        self._env.obs_buf = self._env.observation_manager.compute(update_history=False)
        return True

    def maybe_apply_randomization_on_step(self) -> None:
        """Re-randomize all environments at the configured step interval.

        Should be called every step. Applies randomization only when
        ``randomize_interval_steps > 0`` and the step count is a multiple of it.
        """
        if not self.cfg.enabled or self._env is None:
            return

        if self.cfg.randomize_interval_steps <= 0:
            return

        self._step_count += 1

        # Apply randomization every N steps
        if self._step_count % self.cfg.randomize_interval_steps == 0:
            # Randomize all environments
            env_ids = torch.arange(self._env.num_envs, device=self._env.device)
            self.apply_randomization(env_ids)
            self.refresh_property_rendering(env_ids)

    def reset_step_count(self) -> None:
        """Reset the interval step counter; called on environment reset."""
        self._step_count = 0

    def cleanup(self) -> None:
        """Release the material library, lighting randomizer, and environment references."""
        self._material_library = None
        if self._material_properties is not None:
            self._material_properties.cleanup()
        self._material_properties = None
        self._lighting_randomizer = None
        self._env = None
        self._initialized = False
