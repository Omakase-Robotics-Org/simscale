"""Configure the existing physics prims in imported task and robot USD assets."""

from collections.abc import Iterator
from typing import TypeVar

from pxr import Usd

from isaaclab.sim.schemas import SchemaFragment
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
from isaaclab.sim.spawners.utils import fragment_mapping
from isaaclab.sim.utils import clone

_Fragment = TypeVar("_Fragment", bound=SchemaFragment)


def existing_physics(*fragments: SchemaFragment) -> dict[str, list[SchemaFragment]]:
    """Apply schema fragments to existing carriers at the asset root or below it.

    Explicit subtree targeting preserves the physics topology authored in the USD,
    including assets whose rigid body and collision shapes live on different prims.
    """
    return {"(/.*)?": list(fragments)}


def iter_physics_fragments(slot, kind: type[_Fragment]) -> Iterator[_Fragment]:
    """Yield matching fragments across the prim patterns in a spawner configuration slot."""
    for fragments in (fragment_mapping(slot) or {}).values():
        yield from (fragment for fragment in fragments if isinstance(fragment, kind))


@clone
def spawn_from_usd_with_rigid_body_ccd(
    prim_path: str,
    cfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn a USD and enable sweep CCD on every contained rigid body.

    The per-body ``physxRigidBody:enableCCD`` setting is authored on every prim
    carrying ``UsdPhysics.RigidBodyAPI`` after the standard spawner loads the asset.

    Scene-level CCD must also be enabled through ``SimulationCfg.physics.enable_ccd``;
    the generic task-config loader derives that switch when any object declares
    ``enable_ccd: true``. The standard spawner's undecorated body is intentionally
    called here: this function owns the clone pass so the CCD opinion is authored
    before cloning.
    """
    from pxr import PhysxSchema, UsdPhysics

    prim = spawn_from_usd.__wrapped__(
        prim_path,
        cfg,
        translation=translation,
        orientation=orientation,
        **kwargs,
    )

    rigid_body_count = 0
    for child in Usd.PrimRange(prim):
        if not child.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        PhysxSchema.PhysxRigidBodyAPI.Apply(child).CreateEnableCCDAttr().Set(True)
        rigid_body_count += 1

    if rigid_body_count == 0:
        raise RuntimeError(
            f"Cannot enable CCD under '{prim_path}': the referenced USD contains no "
            "prim with UsdPhysics.RigidBodyAPI."
        )

    return prim
