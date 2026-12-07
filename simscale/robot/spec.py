"""Typed robot specification loaded from ``configs/robot/<name>.yaml``.

A :class:`RobotSpec` is the single structured source of a robot's hardware facts —
gripper limits, arm base poses, camera calibration, table geometry, finger topology,
controller gains, and physics (gravity). It is intentionally **IsaacLab-free** so it can
be imported anywhere (including before the simulator launches); the IsaacLab
``ArticulationCfg`` is built from it in :mod:`simscale.robot.yam`.

Use :func:`get_robot` to obtain the spec for a named robot, e.g. ``get_robot("yam")``. Pass
``overrides=`` to deep-merge a task's ``robot:`` block over the YAML for a per-task spec.
"""

import os
import math
from copy import deepcopy
from pathlib import Path

import yaml

from simscale.configs.loader import deep_merge

_ROBOT_CFG_DIR = os.path.join(Path(__file__).resolve().parent.parent, "configs", "robot")

# A finger contact sensor's scene attribute is "<arm_name>_<finger_key>" + this suffix
# (e.g. "left_arm_lf_contact"). The grasp detector keys off the same convention.
_CONTACT_SENSOR_SUFFIX = "_contact"


class RobotSpec:
    """Structured, read-only view over a robot's ``configs/robot/<name>.yaml``.

    Property accessors return the parsed sub-dicts as-is; the typed accessors below them
    return calibrated values in the shapes the rest of the codebase expects (tuples for
    poses, floats for joint positions). ``raw`` is the full parsed document — an escape
    hatch for fields that do not yet have a dedicated accessor.
    """

    def __init__(self, name: str, data: dict):
        """Wrap a parsed robot-calibration document.

        Args:
            name (str): Robot name (the YAML stem under ``configs/robot/``).
            data (dict): The parsed ``configs/robot/<name>.yaml`` document.
        """
        self.name = name
        self.raw = data

    # ---- gripper -------------------------------------------------------
    @property
    def gripper(self) -> dict:
        """Raw gripper block.

        Returns:
            dict: Finger open/closed joint positions (``left_finger_open_pos`` etc.).
        """
        return self.raw["gripper"]

    @property
    def finger_friction(self) -> float:
        """Baseline static/dynamic friction for every finger on both arms."""
        value = float(self.gripper["finger_friction"])
        if value < 0.0:
            raise ValueError(
                f"{self.name} gripper finger_friction must be non-negative, got {value}"
            )
        return value

    @property
    def gripper_model(self) -> str:
        """Selected gripper model name.

        The robot YAML defines available models and selects ``yam`` by default.
        A task can select a configured model with ``robot.gripper.model``.
        """
        model = str(self.gripper.get("model", "yam"))
        if model not in self.gripper.get("models", {}):
            available = sorted(self.gripper.get("models", {}))
            raise ValueError(
                f"Unknown {self.name} gripper model {model!r}; available: {available}"
            )
        return model

    @property
    def gripper_model_config(self) -> dict:
        """Configuration for :attr:`gripper_model`."""
        return self.gripper["models"][self.gripper_model]

    def with_gripper_model(self, model: str) -> "RobotSpec":
        """Return a copy of this specification using ``model`` for its gripper."""
        available = sorted(self.gripper.get("models", {}))
        if model not in available:
            raise ValueError(
                f"Unknown {self.name} gripper model {model!r}; available: {available}"
            )
        data = deepcopy(self.raw)
        data["gripper"]["model"] = model
        return RobotSpec(self.name, data)

    @property
    def gripper_usd_file(self) -> str:
        """Robot USD filename associated with the selected gripper model."""
        usd_file = self.gripper_model_config.get("usd_file")
        if not isinstance(usd_file, str) or not usd_file:
            raise ValueError(
                f"Gripper model {self.gripper_model!r} has no non-empty usd_file"
            )
        return usd_file

    def finger_open(self, side: str) -> float:
        """Open joint position of one finger.

        Args:
            side (str): ``"left"`` or ``"right"``.

        Returns:
            float: The finger's fully-open linear joint position in meters.
        """
        return self.raw["gripper"][f"{side}_finger_open_pos"]

    def finger_closed(self, side: str) -> float:
        """Closed joint position of one finger.

        Args:
            side (str): ``"left"`` or ``"right"``.

        Returns:
            float: The finger's fully-closed linear joint position in meters.
        """
        return self.raw["gripper"][f"{side}_finger_closed_pos"]

    @property
    def gripper_delta_per_step(self) -> float:
        """Per-step gripper travel for continuous open/close control.

        Returns:
            float: One twentieth of the open-to-closed finger travel in meters, so a held button
                fully opens the gripper over ~20 control steps.
        """
        return abs(self.finger_closed("left") - self.finger_open("left")) / 20

    # ---- arms ----------------------------------------------------------
    @property
    def arms(self) -> dict:
        """Raw per-arm block.

        Returns:
            dict: Keyed ``"left"``/``"right"``; each has ``position``, ``quaternion``
                (wxyz), and ``prim_root``.
        """
        return self.raw["arms"]

    @property
    def arm_names(self) -> list:
        """Runtime arm names, in left-then-right order.

        Returns:
            list[str]: e.g. ``["left_arm", "right_arm"]`` — one per side in ``arms``.
        """
        return [f"{side}_arm" for side in self.raw["arms"]]

    def arm_position(self, side: str) -> tuple:
        """World base position of one arm.

        Args:
            side (str): ``"left"`` or ``"right"``.

        Returns:
            tuple[float, float, float]: ``(x, y, z)`` in meters, world frame.
        """
        return tuple(self.raw["arms"][side]["position"])

    def arm_quaternion(self, side: str) -> tuple:
        """World base orientation of one arm.

        Args:
            side (str): ``"left"`` or ``"right"``.

        Returns:
            tuple[float, float, float, float]: Quaternion ``(x, y, z, w)``.
        """
        w, x, y, z = self.raw["arms"][side]["quaternion"]
        return x, y, z, w

    def arm_prim_root(self, arm_name: str) -> str:
        """Scene prim-root name for an arm instance.

        Args:
            arm_name (str): Runtime arm name (``"left_arm"``/``"right_arm"``).

        Returns:
            str: The prim under ``{ENV}/`` for that arm (e.g. ``"LeftArm"``), as placed
                by :class:`~simscale.envs.yam_bimanual_scene.YamBimanualSceneCfg`.
        """
        return self.raw["arms"][arm_name.replace("_arm", "")]["prim_root"]

    # ---- arm bindings --------------------------------------------------
    # A robot either spawns one articulation per arm (YAM: scene entities
    # "left_arm"/"right_arm", joints joint1..6, finger joints left/right_finger) or
    # one whole-body articulation that holds both arms (D1). The accessors below
    # resolve an arm to its scene entity, joints, gripper joints and wrist link.
    # Every key is optional; the defaults reproduce the YAM layout.

    @staticmethod
    def arm_side(arm_name: str) -> str:
        """``"left"`` for ``"left_arm"``; the side key used under ``arms:``."""
        return arm_name[:-len("_arm")] if arm_name.endswith("_arm") else arm_name

    def _arm_block(self, arm_name: str) -> dict:
        return self.raw["arms"][self.arm_side(arm_name)]

    def _format(self, template: str, arm_name: str) -> str:
        return template.format(side=self.arm_side(arm_name))

    def arm_articulation(self, arm_name: str) -> str:
        """Scene entity name of the articulation that carries ``arm_name``."""
        return self._arm_block(arm_name).get("articulation", arm_name)

    @property
    def articulation_names(self) -> list:
        """Distinct robot articulation entity names, in arm order."""
        names = []
        for arm_name in self.arm_names:
            name = self.arm_articulation(arm_name)
            if name not in names:
                names.append(name)
        return names

    def arm_joint_names(self, arm_name: str) -> list:
        """Ordered arm joint names that the action and proprioception columns address."""
        joints = self._arm_block(arm_name).get("joints")
        if joints is None:
            return [f"joint{i}" for i in range(1, 7)]
        return [self._format(j, arm_name) for j in joints]

    def arm_dof(self, arm_name: str) -> int:
        """Number of arm joints (excluding the gripper) for one arm."""
        return len(self.arm_joint_names(arm_name))

    def gripper_drive_joint(self, arm_name: str) -> str:
        """Joint the gripper action column drives."""
        return self._format(self.gripper.get("drive_joint", "left_finger"), arm_name)

    def gripper_mirror_joints(self, arm_name: str) -> list:
        """Joints the environment sets to the drive target each step.

        Empty when the asset couples the jaws itself (for example PhysX mimic joints).
        """
        return [self._format(j, arm_name)
                for j in self.gripper.get("mirror_joints", ["right_finger"])]

    def eef_link(self, arm_name: str) -> str:
        """Body whose pose Mimic uses as the end-effector frame."""
        return self._format(self._arm_block(arm_name).get("eef_link", "link_6"), arm_name)

    def finger_link(self, finger_key: str, arm_name: str) -> str:
        """Finger body name of one arm (finger paths may contain ``{side}``)."""
        return self._format(self.fingers[finger_key]["link"], arm_name)

    def lerobot_joint_names(self, arm_name: str) -> list:
        """LeRobot feature names for one arm: arm joints then the gripper."""
        block = self._arm_block(arm_name)
        side = self.arm_side(arm_name)
        names = block.get("lerobot_names")
        if names is None:
            names = [f"{side}_joint{i}.pos" for i in range(1, self.arm_dof(arm_name) + 1)]
            names.append(f"{side}_finger.pos")
        if len(names) != self.arm_dof(arm_name) + 1:
            raise ValueError(f"arms.{side}.lerobot_names must name every arm joint and the gripper")
        return list(names)

    @property
    def action_dim(self) -> int:
        """Length of the joint-position action: per arm, its joints and one gripper column."""
        return sum(self.arm_dof(a) + 1 for a in self.arm_names)

    # ---- cameras -------------------------------------------------------
    @property
    def cameras(self) -> dict:
        """Raw cameras block.

        Returns:
            dict: Per-camera ``position`` / ``quaternion_opengl`` / ``intrinsics``,
                plus the shared ``intrinsic_resolution``.
        """
        return self.raw["cameras"]

    @property
    def camera_names(self) -> list:
        """Camera names, in declaration order.

        Returns:
            list[str]: The keys under ``cameras:`` excluding ``intrinsic_resolution``.
        """
        return [k for k in self.raw["cameras"] if k != "intrinsic_resolution"]

    def camera_prim_path(self, name: str) -> str:
        """Scene prim path (mount) of a camera.

        Args:
            name (str): A camera name from :attr:`camera_names`.

        Returns:
            str: Its prim path; the parent prim decides world-fixed vs arm-mounted.
        """
        return self.raw["cameras"][name]["prim_path"]

    def camera_lerobot_key(self, name: str) -> str:
        """LeRobot dataset RGB key for a camera (``observation.images.<key>``).

        Args:
            name (str): A camera name from :attr:`camera_names`.

        Returns:
            str: The recorded RGB key suffix (e.g. ``"top_rgb"``).
        """
        return self.raw["cameras"][name]["lerobot_key"]

    def camera_position(self, name: str) -> tuple:
        """Position of a camera.

        Args:
            name (str): ``"top"``, ``"left_wrist"``, or ``"right_wrist"``.

        Returns:
            tuple[float, float, float]: ``(x, y, z)`` in meters.
        """
        return tuple(self.raw["cameras"][name]["position"])

    def camera_quaternion_opengl(self, name: str) -> tuple:
        """Orientation of a camera in the OpenGL convention.

        Args:
            name (str): ``"top"``, ``"left_wrist"``, or ``"right_wrist"``.

        Returns:
            tuple[float, float, float, float]: Quaternion ``(x, y, z, w)``.
        """
        w, x, y, z = self.raw["cameras"][name]["quaternion_opengl"]
        return x, y, z, w

    def camera_intrinsics(self, name: str) -> dict:
        """Pinhole intrinsics of a camera.

        Args:
            name (str): ``"top"``, ``"left_wrist"``, or ``"right_wrist"``.

        Returns:
            dict: ``{"fx", "fy", "cx", "cy"}`` in pixels.
        """
        return dict(self.raw["cameras"][name]["intrinsics"])

    def camera_distortion(self, name: str) -> dict | None:
        """Lens distortion of a camera, or None for an ideal pinhole.

        Returns:
            dict | None: ``{"model": "brown_conrady_rational", "coefficients":
                [k1, k2, p1, p2, k3, k4, k5, k6]}`` in normalized image coordinates.
        """
        block = self.raw["cameras"][name].get("distortion")
        return dict(block) if block else None

    def camera_clipping_range(self, name: str) -> tuple | None:
        """Near and far clipping distances [m] of a camera, or None for the renderer default."""
        value = self.raw["cameras"][name].get("clipping_range")
        if value is None:
            return None
        near, far = (float(x) for x in value)
        if not 0.0 < near < far:
            raise ValueError(f"cameras.{name}.clipping_range must satisfy 0 < near < far")
        return near, far

    @property
    def intrinsic_resolution(self) -> tuple:
        """Resolution the camera intrinsics were calibrated at.

        Returns:
            tuple[int, int]: ``(width, height)`` in pixels. Decoupled from the render
                resolution so a render override preserves the field of view.
        """
        return tuple(self.raw["cameras"]["intrinsic_resolution"])

    # ---- table ---------------------------------------------------------
    @property
    def table(self) -> dict:
        """Raw table block.

        Returns:
            dict: Table top-surface ``position`` and corner extents (world frame).
        """
        return self.raw["table"]

    @property
    def table_position(self) -> tuple:
        """World position of the table top surface.

        Returns:
            tuple[float, float, float]: ``(x, y, z)`` in meters.
        """
        return tuple(self.raw["table"]["position"])

    # ---- fingers / grasp geometry --------------------------------------
    @property
    def finger_keypoints(self) -> dict:
        """Finger-pad keypoints per side.

        Returns:
            dict: ``{"lf": [tip, base1, base2], "rf": [...]}``; each keypoint is a
                3-list in the finger-link frame, after applying the selected
                gripper model's geometry override.
        """
        return {
            finger_key: finger["keypoints"]
            for finger_key, finger in self.fingers.items()
        }

    @property
    def fingers(self) -> dict:
        """Per-finger contact topology and pad geometry.

        Returns:
            dict: ``{finger_key: {"path", "link", "keypoints"}}`` keyed by finger key
                (``"lf"``/``"rf"``). ``path`` is the finger link's prim subpath within an
                arm articulation, ``link`` its last segment (the link name), and
                ``keypoints`` the ``[tip, base1, base2]`` pad points (3-lists) in the
                finger-link frame.
        """
        keypoint_overrides = self.gripper_model_config.get("finger_keypoints", {})
        unknown = sorted(set(keypoint_overrides) - set(self.raw["fingers"]))
        if unknown:
            raise ValueError(
                f"Gripper model {self.gripper_model!r} overrides unknown fingers: "
                f"{unknown}"
            )
        return {
            key: {
                "path": v["path"],
                "link": v["path"].split("/")[-1],
                "sensor_path": v["path"],
                "keypoints": [
                    list(point)
                    for point in keypoint_overrides.get(key, v["keypoints"])
                ],
            }
            for key, v in self.raw["fingers"].items()
        }

    @property
    def attach_link(self) -> str:
        """Arm-relative prim subpath of the end-effector link a grasped object welds to.

        Used by the fixed_joint grasp assist as the joint's arm-side body (the wrist link,
        e.g. ``"arm/link_6"``). A robot property, read from ``gripper.attach_link``.
        """
        return self.raw["gripper"]["attach_link"]

    @property
    def attach_link_name(self) -> str:
        """Last path segment of :attr:`attach_link` (the link name, e.g. ``"link_6"``)."""
        return self.attach_link.split("/")[-1]

    def contact_sensor_name(self, arm_name: str, finger_key: str) -> str:
        """Scene attribute name for one finger's contact sensor.

        Args:
            arm_name (str): Runtime arm name (``"left_arm"``/``"right_arm"``).
            finger_key (str): Finger key (``"lf"``/``"rf"``).

        Returns:
            str: Scene attribute / sensor key, e.g. ``"left_arm_lf_contact"``.
        """
        return f"{arm_name}_{finger_key}{_CONTACT_SENSOR_SUFFIX}"

    def contact_sensor_topology(self) -> dict:
        """Finger contact-sensor layout for every arm.

        Combines the arm prim roots with the finger topology. Consumed by the contact-sensor
        setup (``envs/tasks/yam_bimanual_env_cfg.py``) and the grasp detector (``utils/grasp.py``).

        Returns:
            dict: ``{arm_name: [(sensor_name, prim_subpath), ...]}`` where ``sensor_name``
                is :meth:`contact_sensor_name` and ``prim_subpath`` is
                ``"<prim_root>/<finger_path>"`` (e.g. ``"LeftArm/arm/left_finger"``).
        """
        fingers = self.fingers
        return {
            arm_name: [
                (self.contact_sensor_name(arm_name, fkey),
                 f"{self.arm_prim_root(arm_name)}/{self._format(finger['sensor_path'], arm_name)}")
                for fkey, finger in fingers.items()
            ]
            for arm_name in self.arm_names
        }

    # ---- grasp detection -----------------------------------------------
    @property
    def grasp_detection(self) -> dict:
        """Grasp-detection thresholds (a gripper property).

        Returns:
            dict: ``{normal_force_thresh, check_pad, pad_min_frac, pad_max_frac}`` (any
                missing key falls back to the detector default).
        """
        return self.raw.get("grasp", {})

    # ---- controller ----------------------------------------------------
    @property
    def controller(self) -> dict:
        """Raw controller block.

        Returns:
            dict: ``{joint: {"stiffness", "damping"}}``.
        """
        return self.raw["controller"]

    @property
    def controller_randomization(self) -> dict | None:
        """Validated reset-time arm gain scales, or None when disabled."""
        config = self.raw.get("controller_randomization", {})
        if not isinstance(config, dict):
            raise ValueError("robot.controller_randomization must be a mapping")
        if set(config) - {"enabled", "kp_scale", "kd_scale"}:
            raise ValueError("Unknown robot.controller_randomization field")
        if not isinstance(config.get("enabled", False), bool):
            raise ValueError("robot.controller_randomization.enabled must be a boolean")
        ranges = {}
        for key in ("kp_scale", "kd_scale"):
            value = config.get(key, [1.0, 1.0])
            if (not isinstance(value, (list, tuple)) or len(value) != 2
                    or any(isinstance(x, bool) or not isinstance(x, (int, float))
                           or not math.isfinite(x) or x <= 0 for x in value)
                    or value[0] > value[1]):
                raise ValueError(f"robot.controller_randomization.{key} must be two positive finite ordered scales")
            ranges[key] = tuple(float(x) for x in value)
        return ranges if config.get("enabled", False) else None

    def controller_gains(self, side: str | None = None) -> dict:
        """Return resolved PD gains keyed by actuator group.

        ``controller`` supplies shared defaults. For ``side="left"`` or
        ``"right"``, ``arms.<side>.controller`` overrides individual fields on
        top of those defaults. Set a side override to null to restore shared
        gains in a task profile. Omitting side returns only the shared gains.
        The returned map is independent of this spec and the other arm.
        """
        if side is not None and side not in ("left", "right"):
            raise ValueError(f"Controller side must be 'left' or 'right', got {side!r}")
        gains = deepcopy(self.controller)
        if side is not None:
            override = self.arms[side].get("controller", {})
            if override is None:
                override = {}
            if not isinstance(override, dict):
                raise ValueError(f"arms.{side}.controller must be a joint-to-gains mapping")
            unknown = set(override) - set(gains)
            if unknown:
                raise ValueError(f"Unknown controller joints for {side}: {sorted(unknown)}")
            gains = deep_merge(gains, override)
        obsolete = {"default", "base", "high_pd"}.intersection(gains)
        if obsolete:
            raise ValueError(
                "Named controller presets are no longer supported; set "
                "robot.controller.<joint>.stiffness/damping directly "
                f"(obsolete keys: {sorted(obsolete)})"
            )
        for joint, values in gains.items():
            if not isinstance(values, dict) or set(values) != {"stiffness", "damping"}:
                raise ValueError(f"Controller {joint} must contain stiffness and damping")
            for field, value in values.items():
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value) or value < 0):
                    raise ValueError(f"Controller {joint}.{field} must be finite and non-negative")
        return gains

    # ---- physics -------------------------------------------------------
    @property
    def disable_gravity(self) -> bool:
        """Whether the arms spawn gravity-compensated (no gravity on the robot bodies).

        A robot property, read from the optional ``physics`` block in
        ``configs/robot/<name>.yaml``. Defaults to ``True`` (arms gravity-compensated in
        sim) when unset. The physics scene itself always keeps real gravity; this only
        toggles it on the robot's rigid bodies.

        Returns:
            bool: ``True`` to disable gravity on the arm bodies (the default).
        """
        return self.raw.get("physics", {}).get("disable_gravity", True)


def get_robot(name: str = "yam", overrides: dict | None = None) -> RobotSpec:
    """Load the :class:`RobotSpec` for a named robot from ``configs/robot/<name>.yaml``.

    ``overrides`` is an optional nested dict deep-merged over the parsed YAML before the
    spec is built — the generic channel through which a task can override *any* robot
    property (e.g. ``{"physics": {"disable_gravity": False}}`` or ``{"controller":
    {"joint1": {"stiffness": 60.0}}}``). Because every :class:`RobotSpec` accessor reads lazily from
    the merged document, no per-field wiring is needed: a key present in the YAML is
    overridable here. Callers that want the robot's own defaults pass ``overrides=None``.

    Args:
        name (str): Robot name (the YAML stem under ``configs/robot/``).
        overrides (dict | None): Nested override document deep-merged over the YAML.

    Returns:
        RobotSpec: The parsed, structured spec (with overrides applied if given).
    """
    path = os.path.join(_ROBOT_CFG_DIR, f"{name}.yaml")
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    if overrides:
        data = deep_merge(data, overrides)
    return RobotSpec(name, data)
