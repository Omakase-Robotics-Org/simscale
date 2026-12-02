"""Validate task configuration after defaults, variants, and modes are merged.

Shared sections reject unknown keys and incorrect types. Task-specific blocks
such as ``success`` and ``mimic_signals`` allow task-defined keys. Validation
returns the resolved dictionary unchanged.
"""

from typing import Any, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class _Strict(BaseModel):
    """Base for sections whose key set is fixed (unknown keys are an error)."""
    model_config = ConfigDict(extra="forbid")


# ---- Simulation / physics -------------------------------------------

class PhysxCfg(_Strict):
    """Solver iterations and continuous collision detection settings."""
    min_position_iteration_count: int
    min_velocity_iteration_count: int
    enable_ccd: bool


class SimCfg(_Strict):
    """Simulation and control rates, device, environment count and episode limit."""
    dt: float
    decimation: int
    render_interval: int
    enable_scene_query_support: bool
    physx: PhysxCfg
    episode_length_s: float
    # Mode-dependent (set under modes:[mode].sim); absent when resolving without a mode.
    device: Optional[str] = None
    num_envs: Optional[int] = None


# ---- Rendering / recording ------------------------------------------
# Camera render output + LeRobot frame trimming. (Arm controller gains and
# grasp-detection thresholds are robot properties in configs/robot/<robot>.yaml.)

class RenderingCfg(_Strict):
    """Camera resolution and recording downsampling."""
    render_width: int
    render_height: int
    image_downsample_factor: int


class RecordingCfg(_Strict):
    """Number of samples trimmed from each end of recorded episodes."""
    discard_first_n_frames: int
    discard_last_n_frames: int


class WorkstationCfg(_Strict):
    """Workstation asset used by the task scene."""
    asset: str = Field(min_length=1)


# ---- Domain randomization -------------------------------------------

class ToggleRangeCfg(_Strict):
    """A toggleable randomization knob; carries a `range` or `range_deg`."""
    enabled: bool
    range: Optional[list[float]] = None
    range_deg: Optional[list[float]] = None


class PerObjectMaterialCfg(_Strict):
    # `include` is "all" or a list of category folder names.
    """Material categories eligible for one scene object."""
    include: Union[str, list[str]]
    exclude: Optional[list[str]] = None


class MaterialReplacementCfg(_Strict):
    """Material replacement switch and allowed categories."""
    enabled: bool
    include: Optional[Union[str, list[str]]] = None
    exclude: Optional[list[str]] = None


class MaterialPropertiesCfg(_Strict):
    """Sampling ranges for visual material parameters."""
    enabled: bool = False
    base_color_multiplier: Optional[tuple[float, float]] = None
    roughness_offset: Optional[tuple[float, float]] = None
    roughness_clamp: Optional[tuple[float, float]] = None
    specular_multiplier: Optional[tuple[float, float]] = None
    ior_range: Optional[tuple[float, float]] = None
    render_settle_frames: Optional[int] = Field(default=None, ge=0)


class MaterialsCfg(_Strict):
    """Texture sampling, binding and appearance variation by scene object."""
    replacement: Optional[MaterialReplacementCfg] = None
    properties: Optional[MaterialPropertiesCfg] = None
    num_variants_per_material: int
    include: list[str]
    exclude: list[str]
    randomize_workstation: bool
    randomize_robot_arms: bool
    texture_rotation: ToggleRangeCfg
    texture_translation: ToggleRangeCfg
    color_tint: ToggleRangeCfg
    tint_workstation_and_robots: ToggleRangeCfg
    per_object: Optional[dict[str, PerObjectMaterialCfg]] = None


class LightingCfg(_Strict):
    """Dome light intensity, color temperature and environment-map rotation."""
    dome_intensity_range: list[float]
    dome_color_temperature_range: list[float]
    hdri_rotation_range_deg: list[float]


class DomainRandomizationCfg(_Strict):
    """Appearance and lighting settings applied at reset or at a step interval."""
    randomize_on_reset: bool = True
    randomize_interval_steps: int
    materials: MaterialsCfg
    lighting: LightingCfg


# ---- Objects --------------------------------------------------------

class ObjectRandomizationCfg(_Strict):
    # XY range is set EITHER as region_size (bounding box) OR position_range
    # (direct +/- distance); the two are mutually exclusive (validated in code).
    """Spawn region and orientation ranges for one object."""
    region_size: Optional[list[float]] = None
    position_range: Optional[list[float]] = None
    orientation_range_deg: float = 0.0


class ObjectCfg(_Strict):
    """Asset path and physical and randomization settings for a scene object."""
    category: Optional[str] = None        # category folder used for evaluation asset discovery
    mass: Optional[float] = None          # omitted for articulated objects
    asset: Optional[str] = None           # default instance dir; CLI --asset overrides
    enable_ccd: bool = False              # body-level sweep CCD; scene switch is derived automatically
    randomization: Optional[ObjectRandomizationCfg] = None


# ---- Top-level resolved config --------------------------------------

class ResolvedConfig(_Strict):
    """The full resolved config for one (env_name, mode) pair.

    Global sections are always present (from defaults.yaml). Mode-dependent
    fields (device/num_envs/enable_domain_randomization/pose_schedule) are
    present only after a mode layer is applied. Task-defined sections
    (objects/kwargs/success/mimic_signals/friction/robot) are present only for
    tasks that declare them.
    """
    # Always present (global defaults). sim carries the mode-dependent device/num_envs
    # (under modes:[mode].sim) and episode_length_s.
    sim: SimCfg
    rendering: RenderingCfg
    recording: RecordingCfg
    workstation: WorkstationCfg
    domain_randomization: DomainRandomizationCfg

    # Present after a mode layer is applied (modes:[mode] in the YAML).
    enable_domain_randomization: Optional[bool] = None
    pose_schedule: Optional[dict[str, list[dict[str, Any]]]] = None

    # Task-defined sections. The numeric blocks hold task-specific keys read by
    # name in the task code, so their key names are not fixed here.
    objects: Optional[dict[str, ObjectCfg]] = None
    # Per-arm grasp targets: {arm_name: [object_name, ...]} (which object each arm grasps).
    grasp_detect: Optional[dict[str, list[str]]] = None
    kwargs: Optional[dict[str, Any]] = None
    success: Optional[dict[str, float]] = None
    mimic_signals: Optional[dict[str, float]] = None
    # Shared-frame handover interpolation, alignment and live grasp-gate settings.
    mimic_handover: Optional[dict[str, float]] = None
    mimic_insertion: Optional[dict[str, float]] = None
    mimic_fastening: Optional[dict[str, float]] = None
    friction: Optional[dict[str, float]] = None
    # Persistent, object-specific physics overrides that are not grasp-assist state
    # (for example non-handle cabinet friction and moving drawer-body mass).
    object_physics: Optional[dict[str, Any]] = None
    # Grasp-assist config: a named map of assist specs (mechanism/arm/target/friction/fixed_joint).
    # Nested and mechanism-dependent, so kept loosely typed and read by build_grasp_assists().
    grasp_assist: Optional[dict[str, Any]] = None
    # Per-task robot overrides: a nested sub-document deep-merged over configs/robot/yam.yaml
    # to form this task's RobotSpec (see get_robot(overrides=...)). Free-form by design so a
    # task may override ANY robot property (e.g. {physics: {disable_gravity: false}},
    # {controller: {joint1: {stiffness: 60.0}}}) with no per-field allowlist here.
    robot: Optional[dict[str, Any]] = None


def validate_resolved(config: dict, env_name: Optional[str] = None,
                      mode: Optional[str] = None) -> dict:
    """Validate a resolved config dict against :class:`ResolvedConfig`.

    Args:
        config (dict): The merged config dict from the loader (reserved keys
            already stripped).
        env_name (str | None): Env ID being resolved, for the error message.
        mode (str | None): Mode being resolved, for the error message.

    Returns:
        dict: ``config`` unchanged (so callers keep plain-dict access).

    Raises:
        ValueError: if the config has an unknown key, a wrong value type, or an
            object that sets both ``region_size`` and ``position_range``.
    """
    try:
        ResolvedConfig.model_validate(config)
    except ValidationError as e:
        raise ValueError(
            f"Invalid config for env_name={env_name!r}, mode={mode!r}:\n{e}"
        ) from None

    for name, spec in (config.get("objects") or {}).items():
        rand = (spec or {}).get("randomization") or {}
        if rand.get("region_size") is not None and rand.get("position_range") is not None:
            raise ValueError(
                f"Object {name!r} (env_name={env_name!r}) sets both 'region_size' and "
                f"'position_range' under randomization; they are mutually exclusive."
            )
    return config


VALID_OBSERVATION_MODALITIES = ("rgb", "depth", "proprioception", "background_mask")


def validate_observation_modalities(modalities):
    """Assert every entry is a supported observation modality.

    Args:
        modalities: Iterable of modality strings (already split/stripped).

    Returns:
        The modalities as a list.

    Raises:
        AssertionError: If any modality is not in VALID_OBSERVATION_MODALITIES.
    """
    modalities = list(modalities)
    invalid = [m for m in modalities if m not in VALID_OBSERVATION_MODALITIES]
    assert not invalid, (
        f"Invalid observation_modalities {invalid}. "
        f"Valid options: {list(VALID_OBSERVATION_MODALITIES)}"
    )
    return modalities
