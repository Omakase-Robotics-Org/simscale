"""Runtime robot, arm, gripper, and finger models bound to a simulator scene.

``Robot`` creates the arms listed in its ``RobotSpec``. Each arm has an end
effector; the provided ``Gripper`` is a parallel-jaw example. ``BimanualRobot``
specializes this structure for two arms. Subclasses can provide other end
effectors through ``ARM_CLS`` and ``END_EFFECTOR_CLS``.

Grasp detection checks contact force on each finger and can also require
contact within the finger pad. Link names, sensor names, and pad geometry come
from the robot specification.
"""

import torch

from isaaclab.utils.math import quat_apply_inverse


def _filter_indices_for_target(filter_exprs, target_object: str) -> tuple[int, ...]:
    """Find all indices for ``target_object`` on a contact sensor's filter axis.

    A rigid object contributes one filter path. An articulated grasp target may contribute
    several (for example every movable drawer body), and its rigid-body path may be nested
    arbitrarily below the object root. Therefore matching is by an exact path segment and all
    matching filter-axis indices are returned.

    Args:
        filter_exprs (list[str]): The sensor's ``filter_prim_paths_expr`` entries.
        target_object (str): Scene object name to locate (e.g. ``"obj_0"``).

    Returns:
        tuple[int, ...]: Indices into the filtered-object axis; empty if the sensor does not
            filter this logical target.
    """
    return tuple(
        i
        for i, expr in enumerate(filter_exprs)
        if target_object in tuple(part for part in expr.rstrip("/").split("/") if part)
    )


class Finger:
    """One gripper finger and its contact sensor.

    Owns the finger's geometry (link name, pad keypoints) and the binding to its contact
    sensor, and computes the per-finger contact force and contact-pad position against a
    given target object.
    """

    def __init__(self, scene, spec, arm_name: str, finger_key: str):
        """Bind a finger to its contact sensor.

        Args:
            scene (InteractiveScene): The live scene (holds the contact sensors and arms).
            spec (RobotSpec): The robot's hardware spec (finger geometry, sensor naming).
            arm_name (str): Runtime arm name (``"left_arm"``/``"right_arm"``).
            finger_key (str): Finger key (``"lf"``/``"rf"``) into ``spec.fingers``.
        """
        finger_spec = spec.fingers[finger_key]
        self.scene = scene
        self.arm_name = arm_name
        self.finger_key = finger_key
        self.link = spec.finger_link(finger_key, arm_name)
        self.articulation_name = spec.arm_articulation(arm_name)
        self.sensor_name = spec.contact_sensor_name(arm_name, finger_key)
        # Keypoints in the local finger-link frame: [tip, base1, base2]. The tip and the
        # base-corner midpoint define the finger's long axis, along which a contact's
        # fractional position is measured (0.0 at tip, 1.0 at base).
        self._keypoints = torch.tensor(finger_spec["keypoints"], dtype=torch.float32)
        try:
            self._sensor = scene[self.sensor_name]
        except KeyError:
            self._sensor = None
        self._filter_indices_by_target = {}  # logical target -> all matching M-axis indices
        self._axis_by_device = {}         # device -> (tip, axis_unit, axis_len)

    @property
    def has_contact_sensor(self) -> bool:
        """Whether this finger's contact sensor exists in the scene.

        Returns:
            bool: ``True`` if the sensor was created (its arm is in the task's grasp_detect).
        """
        return self._sensor is not None

    def _filter_indices(self, target_object: str) -> tuple[int, ...]:
        """Resolve all filter-axis indices belonging to one logical target object.

        Args:
            target_object (str): Scene-object name to locate.

        Returns:
            tuple[int, ...]: Matching indices into the ``normal_force_matrix_w`` / ``contact_pos_w``
                M dimension; empty if this sensor does not filter the target.
        """
        if target_object not in self._filter_indices_by_target:
            exprs = list(getattr(getattr(self._sensor, "cfg", None), "filter_prim_paths_expr", []) or [])
            self._filter_indices_by_target[target_object] = _filter_indices_for_target(
                exprs, target_object
            )
        return self._filter_indices_by_target[target_object]

    def _tip_base_axis(self, device):
        """Return the finger's tip->base axis, cached per device.

        Args:
            device (torch.device): Device to place the (constant) keypoint tensors on.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ``(tip, axis_unit, axis_len)`` —
                tip keypoint ``(3,)``, unit tip->base axis ``(3,)``, axis length (scalar).
        """
        cached = self._axis_by_device.get(str(device))
        if cached is not None:
            return cached
        keypoints = self._keypoints.to(device)
        tip = keypoints[0]
        axis = 0.5 * (keypoints[1] + keypoints[2]) - tip
        axis_len = torch.norm(axis)
        result = (tip, axis / axis_len, axis_len)
        self._axis_by_device[str(device)] = result
        return result

    def contact_force(self, target_object: str, env_ids: torch.Tensor) -> torch.Tensor:
        """Contact-force magnitude (N) on the target object, per environment.

        Args:
            target_object (str): Scene-object name to measure contact force against.
            env_ids (torch.Tensor): Environment indices to check, shape ``(n,)``.

        Returns:
            torch.Tensor: Force magnitude (N) per env, float, shape ``(n,)``; all zeros if
                force data is unavailable or this finger does not filter the target.
        """
        return self.contact_force_by_target_body(target_object, env_ids).sum(dim=1)

    def contact_force_by_target_body(
        self, target_object: str, env_ids: torch.Tensor
    ) -> torch.Tensor:
        """Contact-force magnitude for each filtered rigid body of one logical target.

        The contact sensor keeps one filtered-object column per configured target rigid body.
        Preserving that axis lets an articulated-object grasp identify *which* body is held
        (for example, which drawer in a cabinet) instead of only reporting that some part of
        the object is touched.

        Args:
            target_object: Logical scene-object name whose configured body filters to read.
            env_ids: Environment indices, shape ``(n,)``.

        Returns:
            Tensor of shape ``(n, num_target_bodies)`` in the same order as this target's
            ``filter_prim_paths_expr`` entries. Missing/unavailable columns are zero.
        """
        device = self.scene.device
        filter_indices = self._filter_indices(target_object)
        forces = torch.zeros((len(env_ids), len(filter_indices)), device=device)
        if not filter_indices:
            return forces
        force_matrix = self._sensor.data.normal_force_matrix_w
        force_matrix = force_matrix.torch if force_matrix is not None else None
        if force_matrix is None or force_matrix.shape[0] == 0:
            return forces
        valid_pairs = tuple(
            (local_idx, filter_idx)
            for local_idx, filter_idx in enumerate(filter_indices)
            if filter_idx < force_matrix.shape[2]
        )
        valid_indices = tuple(filter_idx for _, filter_idx in valid_pairs)
        if not valid_indices:
            return forces
        # When the sensor buffers physics substeps, average the total force over time.
        history = self._sensor.data.normal_force_matrix_w_history
        history = history.torch if history is not None else None
        if (
            history is not None
            and history.ndim == 5
            and history.shape[1] > 1
            and all(i < history.shape[3] for i in valid_indices)
        ):
            force_vectors = history[env_ids][:, :, :, valid_indices, :]
            selected = torch.linalg.vector_norm(force_vectors, dim=-1).sum(
                dim=2
            ).mean(dim=1)
        else:
            # Sum across finger bodies while keeping each target body's force separate.
            force_vectors = force_matrix[env_ids][:, :, valid_indices, :]
            selected = torch.linalg.vector_norm(force_vectors, dim=-1).sum(dim=1)
        local_indices = torch.tensor(
            [local_idx for local_idx, _ in valid_pairs], dtype=torch.long, device=device
        )
        forces[:, local_indices] = selected
        return forces

    def is_touching(self, target_object: str, normal_force_thresh: float, env_ids: torch.Tensor) -> torch.Tensor:
        """Contact-force gate: force magnitude on the target object >= threshold.

        Args:
            target_object (str): Scene-object name to test contact against.
            normal_force_thresh (float): Minimum contact force (N) to count as touching.
            env_ids (torch.Tensor): Environment indices to check, shape ``(n,)``.

        Returns:
            torch.Tensor: Bool, shape ``(n,)``, ``True`` where the finger touches the target.
        """
        return self.contact_force(target_object, env_ids) >= normal_force_thresh

    def _contact_pad_fractions(self, target_object: str, env_ids: torch.Tensor):
        """Project contacts onto the finger axis, retaining the sensor-body and target-body axes."""
        filters = self._filter_indices(target_object)
        buffer = self._sensor.data.contact_pos_w if filters else None
        positions = buffer.torch if buffer is not None else None
        available = positions.shape[2] if positions is not None else 0
        indices = tuple(i for i in filters if i < available)
        if not indices:
            return torch.empty((len(env_ids), 0, 0), device=self.scene.device), indices

        world = positions[env_ids][:, :, indices, :]
        arm = self.scene[self.articulation_name]
        body_idx = arm.data.body_names.index(self.link)
        pose = arm.data.body_link_pose_w.torch[env_ids, body_idx]
        rotation = pose[:, None, None, 3:].expand(*world.shape[:-1], 4)
        local = quat_apply_inverse(
            rotation.reshape(-1, 4), (world - pose[:, None, None, :3]).reshape(-1, 3)
        ).reshape_as(world)
        tip, axis, length = self._tip_base_axis(self.scene.device)
        return ((local - tip) * axis).sum(dim=-1) / length, indices

    def contact_pad_fraction(self, target_object: str, env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Locate contact along the finger, from zero at the tip to one at the base.

        Use the first valid contact for a rigid finger. For a segmented finger,
        prefer the strongest valid contact when the sensor reports forces.
        Return one fraction and validity flag per environment. Missing contacts yield NaN.
        """
        fractions, indices = self._contact_pad_fractions(target_object, env_ids)
        if fractions.numel() == 0:
            missing = torch.full((len(env_ids),), float("nan"), device=self.scene.device)
            return missing, torch.isfinite(missing)

        values = fractions.flatten(1)
        valid = torch.isfinite(values)
        scores = valid.to(torch.float32)
        if fractions.shape[1] > 1:
            forces = self._sensor.data.normal_force_matrix_w
            if forces is not None and indices[-1] < forces.torch.shape[2]:
                scores = forces.torch[env_ids][:, :, indices, :].norm(dim=-1).flatten(1)
        selected = scores.masked_fill(~valid, -1).argmax(dim=1, keepdim=True)
        has_contact = valid.any(dim=1)
        fraction = values.gather(1, selected).squeeze(1)
        return fraction.masked_fill(~has_contact, float("nan")), has_contact

    def is_contact_on_pad(self, target_object: str, env_ids: torch.Tensor, evaluate_mask: torch.Tensor,
                          pad_min_frac: float, pad_max_frac: float) -> torch.Tensor:
        """Whether the finger's contact lies on the pad band, for the flagged envs.

        Only the env rows flagged in ``evaluate_mask`` are computed (the coordinate transform is
        skipped for envs that already failed the force gate).

        Args:
            target_object (str): Scene-object name whose contact to test.
            env_ids (torch.Tensor): Environment indices, shape ``(n,)``.
            evaluate_mask (torch.Tensor): Bool, shape ``(n,)``; only ``True`` rows are computed.
            pad_min_frac (float): Lower bound of the valid pad band (0 = tip, 1 = base).
            pad_max_frac (float): Upper bound of the valid pad band.

        Returns:
            torch.Tensor: Bool, shape ``(n,)``; ``True`` where the contact lies on the pad band,
                ``False`` wherever ``evaluate_mask`` is ``False`` or there is no valid contact.
        """
        device = self.scene.device
        on_pad = torch.zeros(len(env_ids), dtype=torch.bool, device=device)
        if not torch.any(evaluate_mask):
            return on_pad
        rows = torch.nonzero(evaluate_mask, as_tuple=False).squeeze(-1)
        by_body = self.contact_on_pad_by_target_body(target_object, env_ids[rows], pad_min_frac, pad_max_frac)
        on_pad[rows] = by_body.any(dim=1)
        return on_pad

    def contact_on_pad_by_target_body(
        self,
        target_object: str,
        env_ids: torch.Tensor,
        pad_min_frac: float,
        pad_max_frac: float,
    ) -> torch.Tensor:
        """Whether pad contact exists for each filtered target rigid body.

        Returns a body-resolved counterpart to :meth:`is_contact_on_pad`, retaining the
        contact sensor's target/filter axis so both fingers can be required to grasp the same
        articulated link.
        """
        fractions, indices = self._contact_pad_fractions(target_object, env_ids)
        on_pad = torch.zeros(
            (len(env_ids), len(self._filter_indices(target_object))), dtype=torch.bool, device=self.scene.device
        )
        # Sensor filter indices are ordered. Any columns absent from the buffer trail the valid ones.
        on_pad[:, :len(indices)] = ((fractions >= pad_min_frac) & (fractions <= pad_max_frac)).any(dim=1)
        return on_pad


class EndEffector:
    """Base class for an arm's end-effector — the part that grasps.

    Concrete end-effectors (the parallel-jaw :class:`Gripper`, or a future dexterous hand)
    implement :meth:`is_grasping` and report :attr:`has_contact_sensors`. They are constructed
    as ``EndEffector(scene, spec, arm_name, grasp_cfg, default_target)``.
    """

    def is_grasping(self, target_object: str = None, env_ids=None, normal_force_thresh: float = None):
        """Whether the end-effector is grasping a target object, per environment.

        Args:
            target_object (str | None): Scene-object name; ``None`` uses ``default_target``.
            env_ids (None | torch.Tensor): Environment indices, shape ``(n,)``; ``None`` = all.
            normal_force_thresh (None | float): Override the contact-force threshold (N).

        Returns:
            torch.Tensor: Bool tensor, shape ``(num_envs,)`` or ``(n,)``.
        """
        raise NotImplementedError

    def grasped_body_index(
        self, target_object: str = None, env_ids=None, normal_force_thresh: float = None
    ) -> torch.Tensor:
        """Return the per-environment target-body index, or ``-1`` when not grasping."""
        raise NotImplementedError

    @property
    def has_contact_sensors(self) -> bool:
        """Whether this end-effector is wired for grasp detection in the scene.

        Returns:
            bool: ``True`` if the end-effector's contact sensors exist (its arm is in the
                task's grasp_detect). An end-effector without them never reports a grasp.
        """
        raise NotImplementedError


class Gripper(EndEffector):
    """One arm's parallel-jaw gripper: two :class:`Finger` objects and a grasp check.

    A :class:`Gripper` is one kind of :class:`EndEffector`.
    Reports a grasp when both fingers touch the target object with sufficient force and (when
    enabled) on the pad. Grasp parameters (force threshold, pad band) are fixed at construction;
    the target object is an argument, defaulting to the robot's ``default_target``.
    """

    def __init__(self, scene, spec, arm_name: str, grasp_cfg: dict, default_target: str):
        """Build the gripper's fingers.

        Args:
            scene (InteractiveScene): The live scene.
            spec (RobotSpec): The robot's hardware spec.
            arm_name (str): Runtime arm name (``"left_arm"``/``"right_arm"``).
            grasp_cfg (dict): ``{"normal_force_thresh", "check_pad", "pad_min_frac",
                "pad_max_frac"}``.
            default_target (str): Scene-object name used when ``is_grasping`` is called without
                an explicit target.
        """
        self.scene = scene
        self.arm_name = arm_name
        self.default_target = default_target
        self._cfg = grasp_cfg
        self.fingers = [Finger(scene, spec, arm_name, fkey) for fkey in spec.fingers]
        # Grasp-assist geometry (robot facts from the spec): the link a grasped object welds
        # to (wrist), and the finger link names. Consumed by simscale/utils/grasp.py so the
        # assist stays robot/gripper-agnostic.
        self.attach_link_name = spec.attach_link_name.format(side=spec.arm_side(arm_name))

        equipped = [f for f in self.fingers if f.has_contact_sensor]
        assert len(equipped) in (0, len(self.fingers)), (
            f"Gripper '{arm_name}' has a partial set of finger contact sensors "
            f"{[f.sensor_name for f in equipped]}; configure_contact_sensors must create both "
            f"fingers or neither."
        )
        self._has_contact_sensors = bool(equipped) and len(equipped) == len(self.fingers)

    @property
    def has_contact_sensors(self) -> bool:
        """Whether this gripper's finger contact sensors exist in the scene.

        Returns:
            bool: ``True`` if both fingers have sensors (the arm is in the task's grasp_detect).
                A gripper without sensors never reports a grasp.
        """
        return self._has_contact_sensors

    @property
    def finger_link_names(self) -> list:
        """Finger link names (e.g. ``["left_finger", "right_finger"]``).

        Used by the friction grasp assist to pick which arm bodies to modulate; a robot fact
        derived from the spec's finger topology, so the assist stays gripper-agnostic.
        """
        return [f.link for f in self.fingers]

    def is_grasping(self, target_object: str = None, env_ids: torch.Tensor = None,
                    normal_force_thresh: float = None) -> torch.Tensor:
        """Whether this gripper is grasping a target object, per environment.

        Both fingers must pass every enabled check, evaluated in order with short-circuiting:
        contact force (always), then the contact-pad check (only if ``check_pad``).

        Args:
            target_object (str | None): Scene-object name; ``None`` uses ``default_target``.
            env_ids (None | torch.Tensor | list[int]): Environment indices to check, shape ``(n,)``;
                ``None`` means all environments.
            normal_force_thresh (None | float): Override the per-finger force threshold (N);
                ``None`` uses the configured value.

        Returns:
            torch.Tensor: Bool, shape ``(num_envs,)`` or ``(n,)``; ``True`` where the gripper
                grasps the target. All-``False`` if the gripper has no contact sensors.
        """
        target_object = target_object or self.default_target
        device = self.scene.device
        if env_ids is None:
            env_ids = torch.arange(self.scene.num_envs, device=device)
        else:
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=device).reshape(-1)
        if not self._has_contact_sensors:
            return torch.zeros(len(env_ids), dtype=torch.bool, device=device)

        thresh = self._cfg["normal_force_thresh"] if normal_force_thresh is None else normal_force_thresh
        try:
            # (1) Contact force on the target object -- mandatory. Every finger must touch.
            grasping = torch.ones(len(env_ids), dtype=torch.bool, device=device)
            for finger in self.fingers:
                grasping &= finger.is_touching(target_object, thresh, env_ids)
            if not torch.any(grasping):
                return grasping

            # (2) Contact point on the finger pad -- optional. Localize the pad only for the
            # envs that have passed so far (evaluate_mask=grasping).
            if self._cfg["check_pad"]:
                for finger in self.fingers:
                    grasping = grasping & finger.is_contact_on_pad(
                        target_object, env_ids, grasping,
                        self._cfg["pad_min_frac"], self._cfg["pad_max_frac"])
                if not torch.any(grasping):
                    return grasping
            return grasping
        except Exception as e:
            print(f"[grasp] error for {self.arm_name} on '{target_object}': {e}")
            return torch.zeros(len(env_ids), dtype=torch.bool, device=device)

    def grasped_body_index(
        self,
        target_object: str = None,
        env_ids: torch.Tensor = None,
        normal_force_thresh: float = None,
    ) -> torch.Tensor:
        """Identify which target rigid body is grasped in every environment.

        Unlike :meth:`is_grasping`, which intentionally aggregates all bodies belonging to a
        logical object, this method requires both fingers to pass the force (and optional pad)
        checks against the *same* contact-filter column. When multiple bodies qualify, the one
        with the largest weaker-finger force is selected deterministically.

        The returned index is local to ``target_object``'s ordered contact-filter entries, not
        the contact sensor's global filter axis. This order is established by task asset
        discovery (for cabinets, it is ``CabinetUsdDescriptor.drawer_body_paths``).
        """
        target_object = target_object or self.default_target
        device = self.scene.device
        if env_ids is None:
            env_ids = torch.arange(self.scene.num_envs, device=device)
        else:
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=device).reshape(-1)
        result = torch.full((len(env_ids),), -1, dtype=torch.long, device=device)
        if not self._has_contact_sensors:
            return result

        thresh = (
            self._cfg["normal_force_thresh"]
            if normal_force_thresh is None
            else normal_force_thresh
        )
        try:
            per_finger_force = [
                finger.contact_force_by_target_body(target_object, env_ids)
                for finger in self.fingers
            ]
            if not per_finger_force or per_finger_force[0].shape[1] == 0:
                return result
            num_bodies = per_finger_force[0].shape[1]
            if any(force.shape[1] != num_bodies for force in per_finger_force):
                raise RuntimeError("finger contact sensors have different target-body filters")

            force_stack = torch.stack(per_finger_force, dim=0)  # (fingers, n, bodies)
            same_body_grasp = (force_stack >= thresh).all(dim=0)
            if self._cfg["check_pad"]:
                for finger in self.fingers:
                    same_body_grasp &= finger.contact_on_pad_by_target_body(
                        target_object,
                        env_ids,
                        self._cfg["pad_min_frac"],
                        self._cfg["pad_max_frac"],
                    )
            has_grasp = same_body_grasp.any(dim=1)
            if not torch.any(has_grasp):
                return result

            # Maximize the weaker finger's force so a strong one-sided contact cannot win.
            score = force_stack.min(dim=0).values
            score = score.masked_fill(~same_body_grasp, -torch.inf)
            result[has_grasp] = score[has_grasp].argmax(dim=1)
            return result
        except Exception as e:
            print(
                f"[grasp] body-selection error for {self.arm_name} on "
                f"'{target_object}': {e}"
            )
            return result


class Arm:
    """One arm and its end-effector.

    The end-effector type is :attr:`END_EFFECTOR_CLS` (default: the parallel-jaw
    :class:`Gripper`); a robot with a different end-effector subclasses ``Arm`` and overrides it.
    """

    END_EFFECTOR_CLS = Gripper

    def __init__(self, scene, spec, arm_name: str, grasp_cfg: dict, default_target: str):
        """Build the arm's end-effector.

        Args:
            scene (InteractiveScene): The live scene.
            spec (RobotSpec): The robot's hardware spec.
            arm_name (str): Runtime arm name (``"left_arm"``/``"right_arm"``).
            grasp_cfg (dict): Grasp parameters (see :class:`Gripper`).
            default_target (str): Scene-object name used when ``is_grasping`` has no explicit target.
        """
        self.name = arm_name
        self.end_effector = self.END_EFFECTOR_CLS(scene, spec, arm_name, grasp_cfg, default_target)

    def is_grasping(self, target_object: str = None, env_ids: torch.Tensor = None,
                    normal_force_thresh: float = None) -> torch.Tensor:
        """Whether this arm is grasping a target object (delegates to its end-effector).

        Args:
            target_object (str | None): Scene-object name; ``None`` uses the default target.
            env_ids (None | torch.Tensor): Environment indices, shape ``(n,)``; ``None`` = all.
            normal_force_thresh (None | float): Override the contact-force threshold (N).

        Returns:
            torch.Tensor: Bool tensor, shape ``(num_envs,)`` or ``(n,)``.
        """
        return self.end_effector.is_grasping(target_object, env_ids, normal_force_thresh)

    def grasped_body_index(
        self,
        target_object: str = None,
        env_ids: torch.Tensor = None,
        normal_force_thresh: float = None,
    ) -> torch.Tensor:
        """Identify the grasped target rigid body (delegates to the end-effector)."""
        return self.end_effector.grasped_body_index(
            target_object, env_ids, normal_force_thresh
        )


def _grasp_cfg_from_spec(spec) -> dict:
    """Build the per-end-effector grasp config from the robot spec, filling defaults.

    Args:
        spec (RobotSpec): The robot spec; its ``grasp_detection`` block supplies the
            thresholds (grasp detection is a robot property).

    Returns:
        dict: ``{"normal_force_thresh", "check_pad", "pad_min_frac", "pad_max_frac"}``.
    """
    grasp = spec.grasp_detection
    return {
        "normal_force_thresh": grasp.get("normal_force_thresh", 0.1),
        "check_pad": grasp.get("check_pad", True),
        "pad_min_frac": grasp.get("pad_min_frac", 0.0),
        "pad_max_frac": grasp.get("pad_max_frac", 1.0),
    }


class Robot:
    """Runtime manipulation robot bound to a scene — a set of arms with grasp queries.

    Generic over the number of arms (taken from ``spec.arm_names``) and the end-effector type
    (each arm's :attr:`Arm.END_EFFECTOR_CLS`); the arm type is :attr:`ARM_CLS`.
    :class:`BimanualRobot` specializes it to the two-arm case used by the tasks.
    """

    ARM_CLS = Arm

    def __init__(self, scene, spec, grasp_target: str):
        """Build the robot's arms. Arms without contact sensors report no grasp.

        Args:
            scene (InteractiveScene): The live scene (holds the arms + contact sensors).
            spec (RobotSpec): The robot's hardware spec (arm names, finger geometry, sensors,
                grasp-detection thresholds).
            grasp_target (str): Scene-object name the arms grasp by default (e.g. ``"obj_0"``);
                the target used when ``is_grasping`` is called without one.
        """
        self.scene = scene
        self.spec = spec
        self.grasp_target = grasp_target
        grasp_cfg = _grasp_cfg_from_spec(spec)
        self.arms = {name: self.ARM_CLS(scene, spec, name, grasp_cfg, grasp_target) for name in spec.arm_names}

        equipped = sorted(name for name, arm in self.arms.items() if arm.end_effector.has_contact_sensors)
        if equipped:
            print(f"[robot] grasp model ready; default target='{grasp_target}'; arms equipped: {equipped}")

    def arm(self, arm_name: str) -> Arm:
        """Return the :class:`Arm` for one side.

        Args:
            arm_name (str): An entry of ``spec.arm_names`` (e.g. ``"left_arm"``).

        Returns:
            Arm: The requested arm.
        """
        return self.arms[arm_name]

    def is_grasping(self, target_object: str = None, env_ids: torch.Tensor = None,
                    normal_force_thresh: float = None) -> dict:
        """Whether each arm is grasping a target object, per environment.

        Args:
            target_object (str | None): Scene-object name; ``None`` uses ``grasp_target``.
            env_ids (None | torch.Tensor): Environment indices, shape ``(n,)``; ``None`` = all.
            normal_force_thresh (None | float): Override the contact-force threshold (N).

        Returns:
            dict[str, torch.Tensor]: Per-arm grasp result, keyed by arm name.
        """
        return {name: arm.is_grasping(target_object, env_ids, normal_force_thresh)
                for name, arm in self.arms.items()}
