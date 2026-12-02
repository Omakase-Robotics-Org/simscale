"""YAM bimanual robot package.

Everything YAM-specific: the hardware spec (:obj:`ROBOT`), the IsaacLab arm ArticulationCfg
builder (:func:`build_yam_articulation`), the runtime :class:`YamRobot`, and the USD asset
directories — all defined in :mod:`simscale.robot.yam.yam`. The USD assets live in subfolders
(``arm/`` and ``workstation/``).
"""

from .action import YamActionLayout
from .yam import (
    ROBOT,
    build_yam_articulation,
    YAM_DIR,
    YAM_STATION_ONLY_DIR,
    YamRobot,
)

__all__ = [
    "ROBOT",
    "build_yam_articulation",
    "YAM_DIR",
    "YAM_STATION_ONLY_DIR",
    "YamRobot",
    "YamActionLayout",
]
