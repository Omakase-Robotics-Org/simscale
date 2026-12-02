"""OVRTX camera profiles for the Isaac Sim PhysX bridge.

The balanced and quality profiles set the maximum ray bounces and control path
splitting on each camera's USD RenderProduct. Balanced also uses matte gate trim.
"""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class OvrtxProfile:
    """Settings authored on each OVRTX camera RenderProduct."""

    max_bounces: int | None = None
    antialiasing: str | None = None
    matte_gate_trim: bool = False
    use_path_splitting: bool | None = None


OVRTX_PROFILES = {
    # Use the renderer's own defaults.
    "original": OvrtxProfile(),
    # Three bounces let polished metal reflect the illuminated workstation.
    "balanced": OvrtxProfile(max_bounces=3, matte_gate_trim=True, use_path_splitting=False),
    "quality": OvrtxProfile(max_bounces=3, use_path_splitting=True),
}


def resolve_ovrtx_profile(name: str, antialiasing: str | None = None) -> OvrtxProfile:
    """Return a profile with an optional per-camera antialiasing override."""
    try:
        profile = OVRTX_PROFILES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown OVRTX profile {name!r}. Choose from {tuple(OVRTX_PROFILES)}.") from exc
    if antialiasing is None:
        return profile
    return replace(profile, antialiasing=antialiasing)
