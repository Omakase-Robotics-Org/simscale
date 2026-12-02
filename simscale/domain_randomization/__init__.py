"""Configure scene appearance and apply material and lighting randomization."""

from .configs import (
    DomainRandomizationCfg,
    MaterialRandomizationCfg,
    LightingRandomizationCfg,
    PerObjectMaterialCfg,
)
from .materials import (
    MaterialLibrary,
    preload_materials,
    bind_random_material,
)
from .lighting import (
    randomize_dome_light,
)
from .events import DomainRandomizationManager
from .builder import build_domain_randomization_cfg

__all__ = [
    # Configs
    "DomainRandomizationCfg",
    "MaterialRandomizationCfg",
    "LightingRandomizationCfg",
    "PerObjectMaterialCfg",
    # Materials
    "MaterialLibrary",
    "preload_materials",
    "bind_random_material",
    # Lighting
    "randomize_dome_light",
    "DomainRandomizationManager",
    # Builder
    "build_domain_randomization_cfg",
]


