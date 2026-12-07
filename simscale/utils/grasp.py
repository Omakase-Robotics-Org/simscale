"""Teleoperation grasp-ray overlay and runtime grasp-assist mechanisms.

:class:`GraspRayVisualizer` is a teleop-only on-screen hint: it draws a green/red beam
between each gripper's fingertips, green when closing the gripper would likely grasp an
object. (Runtime grasp *detection* lives in :mod:`simscale.robot.robot`.)

:class:`GraspAssist` and subclasses are the runtime grasp-assist mechanisms that make weak
grasps reliable (e.g. on a thin handle). They share one re-armable, per-env state machine
(engage while a grasp holds, disable when the disable condition holds, re-arm, repeat) and
differ only in the physical trick applied: :class:`FrictionGraspAssist` raises fingertip
friction, :class:`TargetFrictionGraspAssist` changes selected object collision friction, and
:class:`FixedJointGraspAssist` creates a runtime PhysX joint between the gripper link and the
object. Built from a task's ``grasp_assist`` config by :func:`build_grasp_assists`.
"""
import math
from collections.abc import Sequence

import numpy as np
import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_from_angle_axis, quat_mul

from simscale.robot.binding import arm_asset, env_robot_spec as robot_spec_of
from simscale.robot.yam import ROBOT
from simscale.utils.physics_events import (
    resolve_env_ids,
    set_rigid_body_friction,
    set_rigid_body_friction_by_prim_substring,
)


class GraspRayVisualizer:
    """Teleop-only on-screen grasp hint: a translucent green/red beam between the fingertips.

    Per gripper, casts a sparse set of inter-finger rays (every left-finger keypoint to every
    right-finger keypoint) and draws one fingertip-to-fingertip beam, green if ANY ray hits a
    target object, else red. Sparse rays -> approximate hint, not a guarantee. Visual only (no
    collider; no effect on physics, actions, or recording). CPU-only PhysX raycast (teleop is CPU).
    """

    _GRASPABLE_MARKER_IDX, _NON_GRASPABLE_MARKER_IDX = 0, 1   # marker prototype order: green (graspable), red (none)

    def __init__(self, env, target_objects, beam_radius: float = 0.006, opacity: float = 0.4):
        """Initialize the grasp-ray visualization and build the beam markers.

        Args:
            env (ManagerBasedRLEnv): Task environment (exposes ``scene[arm]`` with finger bodies).
            target_objects (list of str): Scene-object names counted as graspable (a ray hits when
                a collider's prim path contains one of these; the table/robot/ground are ignored).
            beam_radius (float): Beam cylinder radius in meters (visual only).
            opacity (float): Beam opacity, 0 (clear) .. 1 (opaque).
        """
        self.env = env
        self.device = env.device
        self.target_objects = [str(n) for n in (target_objects or [])]
        robot_spec = getattr(getattr(env, "cfg", None), "_robot_spec", ROBOT)

        # Arm -> two (finger link, finger key) pairs, using the task-selected
        # gripper rather than the process-wide default.
        self._arm_fingers = {
            arm: tuple(
                (robot_spec.finger_link(finger_key, arm), finger_key)
                for finger_key in robot_spec.fingers
            )
            for arm in robot_spec.arm_names
        }

        # Per-finger local keypoints [tip, base1, base2], keyed by finger key (lf/rf).
        self._kp = {
            finger_key: torch.tensor(
                finger["keypoints"], dtype=torch.float32, device=self.device
            )
            for finger_key, finger in robot_spec.fingers.items()
        }
        self._z_axis = torch.tensor([0.0, 0.0, 1.0], device=self.device)
        self._ray_pairs = [(i, j) for i in range(3) for j in range(3)]   # (0,0) = tip-to-tip

        from omni.physx import get_physx_scene_query_interface
        self._physx = get_physx_scene_query_interface()

        # Translucent emissive green/red rods (real USD prims, so they show in the wrist cam).
        self._markers = None
        try:
            import isaaclab.sim as sim_utils
            from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

            def _beam(diffuse, emissive):
                return sim_utils.CylinderCfg(
                    radius=beam_radius, height=1.0, axis="Z",
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=diffuse, emissive_color=emissive,
                        opacity=opacity, roughness=1.0, metallic=0.0))

            self._markers = VisualizationMarkers(VisualizationMarkersCfg(
                prim_path="/Visuals/GraspBeam",
                markers={"hit": _beam((0.55, 0.95, 0.55), (0.25, 0.75, 0.25)),    # light green
                         "miss": _beam((0.90, 0.18, 0.12), (0.65, 0.08, 0.05))}))  # red
        except Exception as e:
            print(f"[GraspRayVisualizer] markers unavailable, overlay disabled: {e}")

    @property
    def enabled(self) -> bool:
        """Whether the overlay is active.

        Returns:
            bool: True if the beam markers were created successfully (e.g. debug-draw available).
        """
        return self._markers is not None

    def _finger_keypoints_world(self, arm, body_name, finger_key, env_id) -> torch.Tensor:
        """Compute one finger's keypoints in the world frame.

        Args:
            arm (Articulation): Arm articulation holding the finger body.
            body_name (str): Finger link name ("left_finger" / "right_finger").
            finger_key (str): Finger key ("lf"/"rf"), selecting the keypoint set.
            env_id (int): Environment index.

        Returns:
            torch.Tensor: Keypoints [tip, base1, base2] in the world frame, shape (3, 3).
        """
        idx = arm.data.body_names.index(body_name)
        pose = arm.data.body_link_pose_w.torch[env_id, idx, :]   # [pos(3), quat xyzw(4)]
        kp = self._kp[finger_key]
        return pose[:3].unsqueeze(0) + quat_apply(pose[3:].unsqueeze(0).expand(kp.shape[0], 4), kp)

    def _ray_hits_target(self, start: np.ndarray, end: np.ndarray) -> bool:
        """Test whether a ray segment crosses any target object's collider.

        Args:
            start (np.ndarray): Ray start point in world frame, shape (3,).
            end (np.ndarray): Ray end point in world frame, shape (3,).

        Returns:
            bool: True if the segment intersects a collider whose prim path matches a
                target object (non-target hits, e.g. fingers/table, are ignored).
        """
        d = end - start
        dist = float(np.linalg.norm(d))
        if dist < 1e-6:
            return False
        state = {"hit": False}

        def _report(hit):
            if any(n in (getattr(hit, "collision", "") or "") for n in self.target_objects):
                state["hit"] = True
                return False   # stop
            return True        # ignore non-targets, keep going

        self._physx.raycast_all(origin=start.tolist(), dir=(d / dist).tolist(),
                                distance=dist, reportFn=_report)
        return state["hit"]

    def _z_to_dir_quat(self, d: torch.Tensor) -> torch.Tensor:
        """Compute the quaternion that rotates the cylinder's +Z axis onto a direction.

        Args:
            d (torch.Tensor): Unit direction, shape (3,).

        Returns:
            torch.Tensor: Quaternion (xyzw) rotating +Z onto d, shape (4,).
        """
        cos_a = torch.dot(self._z_axis, d).clamp(-1.0, 1.0)
        axis = torch.linalg.cross(self._z_axis, d)
        s = torch.linalg.norm(axis)
        if s < 1e-6:   # parallel / anti-parallel
            return torch.tensor([0, 0, 0, 1.0] if cos_a > 0 else [1.0, 0, 0, 0], device=self.device)
        return quat_from_angle_axis(torch.atan2(s, cos_a).unsqueeze(0), (axis / s).unsqueeze(0))[0]

    def update(self, env_id: int = 0):
        """Recompute grasp state and redraw the beams.

        Driven by a render callback (once per rendered frame), so errors are reported once and
        then suppressed to avoid spamming or tearing down the render loop.

        Args:
            env_id (int): Environment index whose finger poses and objects to read (teleop uses 0).
        """
        if self._markers is None:
            return
        try:
            self._update(env_id)
        except Exception as e:
            if not getattr(self, "_warned", False):
                self._warned = True
                print(f"[GraspRayVisualizer] update() error (suppressed hereafter): {e}")

    def _update(self, env_id: int):
        """Cast the per-gripper rays and draw the tip-to-tip beams (the work behind update()).

        Args:
            env_id (int): Environment index to read finger poses and cast rays for.
        """
        translations, orientations, scales, indices = [], [], [], []
        for arm_name, ((b0, s0), (b1, s1)) in self._arm_fingers.items():
            try:
                arm = self.env.scene[robot_spec_of(self.env).arm_articulation(arm_name)]
            except KeyError:
                continue
            kps0 = self._finger_keypoints_world(arm, b0, s0, env_id)   # (3, 3) [tip, b1, b2]
            kps1 = self._finger_keypoints_world(arm, b1, s1, env_id)
            kps0_np, kps1_np = kps0.detach().cpu().numpy(), kps1.detach().cpu().numpy()

            arm_hit = any(self._ray_hits_target(kps0_np[i], kps1_np[j]) for i, j in self._ray_pairs)

            # Draw only the tip-to-tip beam; color = OR over all detection rays.
            seg = kps1[0] - kps0[0]
            length = torch.linalg.norm(seg)
            if length < 1e-5:
                continue
            translations.append(0.5 * (kps0[0] + kps1[0]))
            orientations.append(self._z_to_dir_quat(seg / length))
            scales.append(torch.tensor([1.0, 1.0, float(length)], device=self.device))
            indices.append(self._GRASPABLE_MARKER_IDX if arm_hit else self._NON_GRASPABLE_MARKER_IDX)

        if not translations:
            self._markers.set_visibility(False)
            return
        self._markers.set_visibility(True)
        self._markers.visualize(translations=torch.stack(translations),
                                orientations=torch.stack(orientations),
                                scales=torch.stack(scales),
                                marker_indices=torch.tensor(indices, device=self.device))

    def clear(self):
        """Hide the beams."""
        if self._markers is not None:
            self._markers.set_visibility(False)


# =====================================================================
# Grasp assist
# =====================================================================

class GraspAssist:
    """Re-armable, per-env grasp-assist state machine (mechanism-agnostic).

    Bound to one ``(arm, target)`` pair. Each control step the task calls
    :meth:`update` with two per-env boolean masks:

    * ``engage``  — the assist should be ON  (e.g. this arm is grasping the target).
    * ``disable`` — the assist should be OFF (e.g. both arms grasp -> handover done).

    Transitions are **edge-triggered**: the mechanism's engage action fires once, after
    ``engage`` has held continuously for the ``engage_delay_s`` grasp window (immediately if the
    window is 0); the disable action fires once on the falling edge (``disable`` holds while
    engaged). After disabling, the env re-arms automatically, so a long-horizon task can
    engage/disable the *same* assist many times. For concurrent grasps of *different* targets,
    use one :class:`GraspAssist` instance per target.

    Subclasses implement the actual trick via :meth:`_do_engage` / :meth:`_do_disable` /
    :meth:`_do_reset` (all receive a long tensor of env indices).
    """

    def __init__(self, env, arm: str, target: dict, engage_delay_s: float = 0.3):
        """
        Args:
            env: The task environment (exposes ``num_envs``, ``device``, ``scene``, ``robot``).
            arm: Scene asset name of the assisting arm (e.g. ``"left_arm"``).
            target: ``{"object": <scene object name>, "link": <link name | None>}``.
                ``link`` is optional; ``None`` means the object's sole rigid body
                (rigid objects) and it is required for articulated objects.
            engage_delay_s: Grasp window — seconds the engage condition must hold continuously
                before the assist actually engages. The window lets the gripper close and settle
                so the engage-time relative pose reflects the settled contact; it resets if the
                condition lapses. ``0`` engages on the first step. Disable is always immediate.
        """
        self.env = env
        self.arm = arm
        self.target = dict(target or {})
        self._engaged = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        # Grasp window as a count of consecutive control steps (update() is called once per step).
        self._delay_steps = 0 if engage_delay_s <= 0 else max(1, math.ceil(engage_delay_s / env.step_dt))
        self._engage_counter = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    @property
    def engaged(self) -> torch.Tensor:
        """Per-env bool tensor: whether the assist is currently engaged."""
        return self._engaged

    @property
    def end_effector(self):
        """This assist's arm end-effector (robot abstraction) — the source of gripper link
        facts (``attach_link_name``, ``finger_link_names``) so mechanisms stay robot-agnostic."""
        return self.env.robot.arms[self.arm].end_effector

    def update(
        self,
        engage: torch.Tensor,
        disable: torch.Tensor,
        target_body_indices: torch.Tensor | None = None,
    ) -> None:
        """Advance the state machine one step from the engage/disable conditions.

        ``target_body_indices`` is ignored by mechanisms that modify material friction. A
        dynamic fixed-joint assist uses it to select one articulated target body independently
        in every environment before its engage edge fires.
        """
        engage = engage.to(self.env.device)
        disable = disable.to(self.env.device)
        # A candidate wants to engage: engage holds, not already engaged, not simultaneously
        # disabling (so a same-step engage+disable while un-engaged is a no-op). The per-env
        # counter tracks how long the candidate has held and resets whenever it lapses.
        candidate = engage & ~self._engaged & ~disable
        self._engage_counter = torch.where(candidate, self._engage_counter + 1,
                                           torch.zeros_like(self._engage_counter))
        # Engage once the candidate has held for the whole grasp window (_delay_steps).
        start = candidate & (self._engage_counter >= self._delay_steps)
        if torch.any(start):
            self._do_engage(start.nonzero(as_tuple=False).squeeze(-1))
            self._engaged |= start
            self._engage_counter[start] = 0
        # Falling edge -> disable (immediate; no window). Re-arms the env.
        stop = disable & self._engaged
        if torch.any(stop):
            self._do_disable(stop.nonzero(as_tuple=False).squeeze(-1))
            self._engaged &= ~stop

    def reset(self, env_ids=None) -> None:
        """Clear assist state for the given envs (called on episode reset)."""
        ids = resolve_env_ids(self.env, env_ids)
        if ids.numel() == 0:
            return
        self._do_reset(ids)
        self._engaged[ids] = False
        self._engage_counter[ids] = 0

    # ---- subclass hooks (env_ids is a long tensor of indices) ----
    def _do_engage(self, env_ids: torch.Tensor) -> None:
        raise NotImplementedError

    def _do_disable(self, env_ids: torch.Tensor) -> None:
        raise NotImplementedError

    def _do_reset(self, env_ids: torch.Tensor) -> None:
        pass


class NullGraspAssist(GraspAssist):
    """No-op assist (``mechanism: none``) — leaves grasping to raw physics."""

    def __init__(self, env):
        super().__init__(env, arm="", target={})

    def update(self, engage, disable, target_body_indices=None):
        """Leave contacts unchanged when grasp assistance is disabled."""
        pass

    def _do_engage(self, env_ids):
        pass

    def _do_disable(self, env_ids):
        pass


class FrictionGraspAssist(GraspAssist):
    """Grasp assist by raising fingertip friction while grasping.

    Sets the assisting arm's fingertip friction to ``high`` on engage and back to ``low`` on
    disable and reset. If the assist config omits ``low``, the builder uses the shared
    robot-level finger baseline. Updates use the runtime PhysX material API
    (:func:`~simscale.utils.physics_events.set_rigid_body_friction`). Works on the CPU and GPU
    pipelines. ``target`` is unused (friction lives on the finger, not the object); it is
    accepted only for interface parity. Finger link names come from the robot abstraction, so
    this works for any gripper.
    """

    def __init__(self, env, arm, target, *, high: float, low: float,
                 verbose: bool = False, engage_delay_s: float = 0.3):
        super().__init__(env, arm, target, engage_delay_s=engage_delay_s)
        self.high = float(high)
        self.low = float(low)
        self.body_names = self.end_effector.finger_link_names  # robot fact, gripper-agnostic
        self.verbose = bool(verbose)
        self._asset_cfg = SceneEntityCfg(robot_spec_of(env).arm_articulation(arm))

    def _set(self, env_ids: torch.Tensor, value: float) -> None:
        set_rigid_body_friction(
            self.env, env_ids, self._asset_cfg,
            body_names=self.body_names, static_friction=value, verbose=self.verbose,
        )

    def _do_engage(self, env_ids):
        print(f"\033[96m[GRASP ASSIST/friction] Env(s) {env_ids.tolist()}: "
              f"raising {self.arm} fingertip friction -> {self.high}.\033[0m")
        self._set(env_ids, self.high)

    def _do_disable(self, env_ids):
        print(f"\033[96m[GRASP ASSIST/friction] Env(s) {env_ids.tolist()}: "
              f"dropping {self.arm} fingertip friction -> {self.low}.\033[0m")
        self._set(env_ids, self.low)

    def _do_reset(self, env_ids):
        # PhysX retains per-shape runtime material values across episodes, so reset to LOW.
        self._set(env_ids, self.low)


class TargetFrictionGraspAssist(GraspAssist):
    """Grasp assist by changing friction on target-object collision shapes.

    This is distinct from :class:`FrictionGraspAssist`, which modifies the robot fingers.
    A rigid target can be selected as a whole. An articulated target can select exact
    collision paths (normally supplied by runtime USD discovery through
    ``target.collision_group``) or named rigid bodies. ``reset`` may differ from ``low``:
    this supports an object that should be high-friction while resting on the table, low after
    release, and high again after a later re-grasp.
    """

    def __init__(self, env, arm, target, *, high: float, low: float,
                 reset: float | None = None, verbose: bool = False,
                 engage_delay_s: float = 0.3):
        super().__init__(env, arm, target, engage_delay_s=engage_delay_s)
        self.high = float(high)
        self.low = float(low)
        self.reset_value = self.low if reset is None else float(reset)
        self.verbose = bool(verbose)
        self.object_name = self.target["object"]
        self.body_names = self.target.get("body_names")
        self.collision_paths = self.target.get("collision_paths")

        collision_group = self.target.get("collision_group")
        if collision_group and self.collision_paths is None:
            groups = getattr(env.cfg, "collision_prim_groups", {}) or {}
            self.collision_paths = (
                (groups.get(self.object_name) or {}).get(str(collision_group))
            )
        if collision_group and not self.collision_paths:
            raise ValueError(
                "TargetFrictionGraspAssist: collision group "
                f"{collision_group!r} was not discovered for object {self.object_name!r}"
            )
        self._asset_cfg = SceneEntityCfg(self.object_name)

    def _set(self, env_ids: torch.Tensor, value: float) -> None:
        if self.collision_paths:
            set_rigid_body_friction_by_prim_substring(
                self.env,
                env_ids,
                self._asset_cfg,
                prim_substring=self.collision_paths,
                static_friction=value,
                verbose=self.verbose,
            )
        else:
            set_rigid_body_friction(
                self.env,
                env_ids,
                self._asset_cfg,
                body_names=self.body_names,
                static_friction=value,
                verbose=self.verbose,
            )

    def _do_engage(self, env_ids):
        print(
            f"\033[96m[GRASP ASSIST/target_friction] Env(s) {env_ids.tolist()}: "
            f"raising {self.object_name} target friction -> {self.high}.\033[0m"
        )
        self._set(env_ids, self.high)

    def _do_disable(self, env_ids):
        print(
            f"\033[96m[GRASP ASSIST/target_friction] Env(s) {env_ids.tolist()}: "
            f"dropping {self.object_name} target friction -> {self.low}.\033[0m"
        )
        self._set(env_ids, self.low)

    def _do_reset(self, env_ids):
        self._set(env_ids, self.reset_value)


class FixedJointGraspAssist(GraspAssist):
    """Grasp assist by creating a runtime PhysX joint between the gripper link and the object.

    On engage, per env, it defines a ``UsdPhysics.FixedJoint`` (or ``SphericalJoint``) whose
    ``body0`` is the arm's end-effector link (from the robot abstraction) and ``body1`` is the
    target object body. Both body prim paths are resolved from the live PhysX views rather than
    constructed, so this works for any robot / gripper / object USD layout. The joint's local
    frames are set from the current relative pose so the object is held where it is (no snap),
    and the physics views are refreshed so the arm's command path survives the topology change.
    On disable/reset the joint prim is deleted, re-arming the env.

    ``target["link"]`` selects one static object body. Alternatively, ``target["links"]`` lists
    candidate articulated bodies and :meth:`update` receives one body index per environment.
    This is used for multi-drawer cabinets: each environment welds the wrist to only the drawer
    that both fingers currently grasp.
    """

    def __init__(self, env, arm, target, *, joint_type: str = "fixed",
                 disable_pair_collision: bool = True, verbose: bool = False,
                 engage_delay_s: float = 0.3):
        super().__init__(env, arm, target, engage_delay_s=engage_delay_s)
        self.attach_link_name = self.end_effector.attach_link_name  # robot fact (wrist link)
        self.joint_type = "SphericalJoint" if str(joint_type).lower().startswith("spher") else "FixedJoint"
        self.disable_pair_collision = bool(disable_pair_collision)
        self.verbose = bool(verbose)
        self.object_name = self.target["object"]
        self.link_name = self.target.get("link")            # None => rigid single body
        self.link_names = tuple(self.target.get("links") or ())
        self._joint_paths: dict[int, str] = {}              # env_id -> created joint prim path
        self._filtered_pairs: dict[int, tuple[str, str]] = {}
        self._selected_link_indices = torch.full(
            (env.num_envs,), -1, dtype=torch.long, device=env.device
        )
        self._candidate_link_indices = torch.full_like(
            self._selected_link_indices, -1
        )
        self._pending_link_indices = torch.full_like(
            self._selected_link_indices, -1
        )

        # Validate the target link exists for articulated objects.
        obj = self.env.scene[self.object_name]
        body_names = list(getattr(obj.data, "body_names", []) or [])
        if self.link_name is not None and self.link_names:
            raise ValueError(
                "FixedJointGraspAssist target must use either 'link' or 'links', not both"
            )
        if self.link_name is None and not self.link_names and len(body_names) > 1:
            raise ValueError(
                f"FixedJointGraspAssist: object '{self.object_name}' is articulated "
                f"({len(body_names)} links: {body_names}); target.link or target.links is "
                "required to disambiguate which link to lock to the gripper."
            )
        if self.link_name is not None and body_names and self.link_name not in body_names:
            raise ValueError(
                f"FixedJointGraspAssist: link '{self.link_name}' not found on object "
                f"'{self.object_name}'. Available links: {body_names}"
            )
        missing_links = [name for name in self.link_names if name not in body_names]
        if missing_links:
            raise ValueError(
                f"FixedJointGraspAssist: candidate links {missing_links} not found on object "
                f"'{self.object_name}'. Available links: {body_names}"
            )

    @property
    def uses_dynamic_target_links(self) -> bool:
        """Whether this assist selects one of several articulated links per environment."""
        return bool(self.link_names)

    @property
    def release_before_gripper_opening(self) -> bool:
        """Runtime joints must be deleted before an opening command is applied."""
        return True

    def update(
        self,
        engage: torch.Tensor,
        disable: torch.Tensor,
        target_body_indices: torch.Tensor | None = None,
    ) -> None:
        """Advance the assist, optionally selecting a dynamic target link per environment."""
        engage = engage.to(self.env.device)
        if self.uses_dynamic_target_links:
            if target_body_indices is None:
                # Disable-only calls (for example immediately before gripper opening) do not
                # need a new target. Any attempt to engage without one is an API error.
                if torch.any(engage & ~self._engaged):
                    raise ValueError(
                        "Dynamic FixedJointGraspAssist requires target_body_indices when engaging"
                    )
                pending = torch.full_like(self._pending_link_indices, -1)
            else:
                pending = target_body_indices.to(
                    device=self.env.device, dtype=torch.long
                ).reshape(-1)
                if pending.numel() != self.env.num_envs:
                    raise ValueError(
                        "target_body_indices must contain one index per environment; "
                        f"got {pending.numel()}, expected {self.env.num_envs}"
                    )
                invalid = (pending < -1) | (pending >= len(self.link_names))
                if torch.any(invalid):
                    raise ValueError(
                        "target_body_indices contains an out-of-range candidate-link index"
                    )

            # A delayed engage window may not span contacts on two different drawers.
            changed = pending != self._candidate_link_indices
            self._engage_counter[changed & ~self._engaged] = 0
            self._candidate_link_indices.copy_(pending)
            self._pending_link_indices.copy_(pending)
            engage = engage & (pending >= 0)

        super().update(engage, disable, target_body_indices=target_body_indices)

    def _link_name_for_env(self, env_id: int) -> str | None:
        """Resolve the static or selected dynamic object-link name for one environment."""
        if self.link_names:
            selected = int(self._selected_link_indices[env_id].item())
            if selected < 0:
                raise RuntimeError(
                    f"FixedJointGraspAssist env {env_id} engaged without a selected target link"
                )
            return self.link_names[selected]
        return self.link_name

    def _arm_link_prim(self, env_id: int) -> str:
        """Prim path of the arm's end-effector link, from the arm's live PhysX view.

        Resolved from the view (not constructed) so any arm USD layout works.
        """
        arm = arm_asset(self.env, self.arm)
        idx = arm.data.body_names.index(self.attach_link_name)
        return str(arm.root_view.link_paths[env_id][idx])

    def _object_body_prim(self, env_id: int) -> str:
        """Prim path of the target body, from the object's live PhysX view.

        Resolved from the view because the ``{env}/obj`` prim is often an Xform wrapper with the
        RigidBodyAPI on a child (e.g. ``.../obj/base_link``). Rigid object -> its sole body;
        articulated object -> the named ``target.link``.
        """
        obj = self.env.scene[self.object_name]
        view = obj.root_view
        link_name = self._link_name_for_env(env_id)
        if link_name is None:
            return str(view.prim_paths[env_id])
        lidx = obj.data.body_names.index(link_name)
        return str(view.link_paths[env_id][lidx])

    def _arm_link_pose_w(self, env_id: int):
        """World pose ``(pos, quat xyzw)`` of the arm's end-effector link for one env."""
        arm = arm_asset(self.env, self.arm)
        idx = arm.data.body_names.index(self.attach_link_name)
        pose = arm.data.body_link_pose_w.torch[env_id, idx, :]
        return pose[:3], pose[3:]

    def _object_body_pose_w(self, env_id: int):
        """World pose ``(pos, quat xyzw)`` of the target body for one env (root for a rigid
        object, the named link for an articulated one)."""
        obj = self.env.scene[self.object_name]
        link_name = self._link_name_for_env(env_id)
        if link_name is None:
            return obj.data.root_pos_w.torch[env_id], obj.data.root_quat_w.torch[env_id]
        lidx = obj.data.body_names.index(link_name)
        pose = obj.data.body_link_pose_w.torch[env_id, lidx, :]
        return pose[:3], pose[3:]

    def _do_engage(self, env_ids):
        from pxr import Gf, Sdf, UsdPhysics, PhysxSchema
        from isaaclab.sim.utils import stage as stage_utils

        stage = stage_utils.get_current_stage()
        env_prims = self.env.scene.env_prim_paths
        if self.uses_dynamic_target_links:
            self._selected_link_indices[env_ids] = self._pending_link_indices[env_ids]
        for env_id in env_ids.tolist():
            arm_link_prim = self._arm_link_prim(env_id)
            obj_body_prim = self._object_body_prim(env_id)

            # Joint local frames = the current relative pose, so the joint holds the object
            # where it is at engage rather than snapping the bodies together.
            p0, q0 = self._arm_link_pose_w(env_id)
            p1, q1 = self._object_body_pose_w(env_id)
            q0_inv = quat_conjugate(q0.unsqueeze(0))
            rel_pos = quat_apply(q0_inv, (p1 - p0).unsqueeze(0))[0]
            rel_quat = quat_mul(q0_inv, q1.unsqueeze(0))[0]

            # The joint parser reads body transforms from the USD authoring stage, which under
            # fabric is not updated from physics (it still holds the spawn poses). Write each
            # body's current world pose onto the stage first so the parse matches the local frames
            # above. This only touches the authoring stage (physics runs off fabric), not the sim.
            self._author_world_pose(stage, arm_link_prim, p0, q0)
            self._author_world_pose(stage, obj_body_prim, p1, q1)

            # Author the joint at the env root, not under the arm link: a joint nested in an
            # articulation's prim tree can be absorbed into that articulation. Bodies are
            # referenced by relationship, so the prim's location is independent of them.
            joint_path = f"{env_prims[env_id]}/grasp_assist_joint_{self.arm}"
            joint = getattr(UsdPhysics, self.joint_type).Define(stage, Sdf.Path(joint_path))
            joint.GetBody0Rel().SetTargets([Sdf.Path(arm_link_prim)])
            joint.GetBody1Rel().SetTargets([Sdf.Path(obj_body_prim)])
            joint.CreateLocalPos0Attr(Gf.Vec3f(*[float(v) for v in rel_pos.tolist()]))
            joint.CreateLocalRot0Attr(Gf.Quatf(*[float(v) for v in rel_quat.roll(1).tolist()]))  # (w, x, y, z)
            joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
            joint.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            joint.CreateJointEnabledAttr(True)
            joint.CreateExcludeFromArticulationAttr(True)
            PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim())
            self._joint_paths[env_id] = joint_path

            if self.disable_pair_collision:
                self._set_pair_collision(stage, obj_body_prim, arm_link_prim, enabled=False)
                self._filtered_pairs[env_id] = (obj_body_prim, arm_link_prim)

        if self.verbose:
            selected = {
                env_id: self._link_name_for_env(env_id) for env_id in env_ids.tolist()
            }
            print(f"\033[96m[GRASP ASSIST/fixed_joint] Env(s) {env_ids.tolist()}: engaged "
                  f"({self.object_name} links {selected} <-> "
                  f"{self.arm}/{self.attach_link_name}).\033[0m")

    def _do_disable(self, env_ids):
        self._delete_joints(env_ids)
        if self.verbose:
            print(f"\033[96m[GRASP ASSIST/fixed_joint] Env(s) {env_ids.tolist()}: "
                  "disabled (deleted joint).\033[0m")

    def _do_reset(self, env_ids):
        self._delete_joints(env_ids)

    def _delete_joints(self, env_ids) -> int:
        """Delete this assist's joint prims for the given envs; return how many were removed."""
        from isaaclab.sim.utils import stage as stage_utils

        stage = stage_utils.get_current_stage()
        n = 0
        for env_id in env_ids.tolist():
            path = self._joint_paths.pop(env_id, None)
            if path and stage.GetPrimAtPath(path).IsValid():
                stage.RemovePrim(path)
                n += 1
            pair = self._filtered_pairs.pop(env_id, None)
            if pair is not None:
                self._set_pair_collision(stage, pair[0], pair[1], enabled=True)
            self._selected_link_indices[env_id] = -1
            self._candidate_link_indices[env_id] = -1
            self._pending_link_indices[env_id] = -1
        return n

    @staticmethod
    def _author_world_pose(stage, prim_path: str, pos_w, quat_w) -> None:
        """Write a prim's current world pose (pos_w, quat_w xyzw) onto the USD authoring stage.

        The runtime joint parser reads body poses from the authoring stage, which under fabric
        is not updated from physics. Writing the live pose here lets a newly created joint lock
        the current relative pose instead of snapping the bodies to their spawn poses. The prim's
        local xform is derived from its parent's authoring transform, so it lands at the intended
        world pose regardless of parent staleness. Assumes rigid (no-scale) parent transforms and
        leaves the prim's own scale op untouched.
        """
        from pxr import Gf, UsdGeom
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            return
        world = Gf.Matrix4d()
        world.SetRotate(Gf.Quatd(float(quat_w[3]), float(quat_w[0]), float(quat_w[1]), float(quat_w[2])))
        world.SetTranslateOnly(Gf.Vec3d(float(pos_w[0]), float(pos_w[1]), float(pos_w[2])))
        parent = prim.GetParent()
        parent_ltw = (UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(0)
                      if parent and parent.IsValid() else Gf.Matrix4d(1.0))
        local = world * parent_ltw.GetInverse()
        t = local.ExtractTranslation()
        q = local.ExtractRotationQuat()
        ta, oa = prim.GetAttribute("xformOp:translate"), prim.GetAttribute("xformOp:orient")
        ma = prim.GetAttribute("xformOp:transform")
        if ta and ta.IsValid():
            ta.Set(Gf.Vec3d(t[0], t[1], t[2]))
        if oa and oa.IsValid():
            qcls = type(oa.Get()) if oa.Get() is not None else Gf.Quatd
            vc = Gf.Vec3f if "Quatf" in qcls.__name__ else Gf.Vec3d
            im = q.GetImaginary()
            oa.Set(qcls(float(q.GetReal()), vc(float(im[0]), float(im[1]), float(im[2]))))
        elif ma and ma.IsValid():
            ma.Set(local)

    @staticmethod
    def _set_pair_collision(stage, prim_a: str, prim_b: str, enabled: bool) -> None:
        """Best-effort enable/disable collision between two body prims via FilteredPairsAPI."""
        try:
            from pxr import Sdf, UsdPhysics
            prim = stage.GetPrimAtPath(prim_a)
            if not prim.IsValid():
                return
            api = UsdPhysics.FilteredPairsAPI.Apply(prim)
            rel = api.GetFilteredPairsRel()
            targets = list(rel.GetTargets())
            path = Sdf.Path(prim_b)
            if not enabled and path not in targets:
                rel.AddTarget(path)
            elif enabled and path in targets:
                rel.RemoveTarget(path)
        except Exception as e:  # pragma: no cover - best effort, mechanism still works without it
            print(f"[GRASP ASSIST/fixed_joint] pair-collision toggle failed ({e}); continuing.")


def resolve_articulated_handle_assist(
    assist: dict | None,
    *,
    moving_body_names: Sequence[str],
    has_target_collision_group: bool,
) -> dict | None:
    """Resolve one handle assist against an articulated object's discovered structure.

    ``target_friction`` operates on separately selectable collision geometry, so it is unsafe
    when no such collision group exists. ``fixed_joint`` operates on rigid bodies instead and
    therefore targets the ordered moving bodies discovered from the object's joints. This also
    covers handles fused into a moving body: contact identifies that body and the runtime joint
    attaches to it.

    The input is mutated in place and returned. Callers should pass their private config copy.
    ``None`` means the assist cannot be applied safely to this asset.
    """
    if not assist:
        return assist

    mechanism = assist.get("mechanism", "friction")
    if mechanism == "target_friction":
        return assist if has_target_collision_group else None

    if mechanism != "fixed_joint":
        return assist

    target = assist.setdefault("target", {})
    if target.get("link") is not None:
        return assist

    resolved_body_names = [str(name) for name in moving_body_names]
    if not resolved_body_names:
        return None
    # Keep this order identical to the contact-filter order. The per-environment contact-body
    # index can then select the corresponding fixed-joint target without naming assumptions.
    target["links"] = resolved_body_names
    return assist


def build_grasp_assists(env, config: dict) -> dict:
    """Build a ``name -> GraspAssist`` map from a task's ``grasp_assist`` config.

    ``grasp_assist`` is a **named map** ``{name: assist_block, ...}`` — one entry per assist
    (typically one per arm). Each block is a single-assist spec with its own ``mechanism`` /
    ``arm`` / ``target`` and mechanism tuning. Entries that are omitted, ``None``, or empty are
    skipped, so a task that assists a single arm lists just that arm.

    Each task manager supplies one Boolean per environment for the engage and
    disable masks. For example, the mug manager tracks whether the left arm
    has released the mug during handover. For a configured left assist::

        left_holds_mug, _ = self.robot.is_grasping("mug")
        released = self._left_assist_released_for_handover
        self.grasp_assists["left"].update(engage=left_holds_mug & ~released, disable=released)

    Args:
        env: The task environment.
        config: The ``grasp_assist`` named map.

    Returns:
        dict[str, GraspAssist]: One entry per non-empty assist block.
    """
    return {str(name): _make_grasp_assist(env, spec)
            for name, spec in dict(config or {}).items() if spec}


def _make_grasp_assist(env, spec: dict) -> GraspAssist:
    """Build one :class:`GraspAssist` from a single assist spec (a value of the named map).

    Args:
        env: The task environment.
        spec: ``{mechanism, arm, target, grasp_delay_s, friction{...}, fixed_joint{...}}``.
            ``mechanism`` is one of ``"friction"`` (default), ``"target_friction"``,
            ``"fixed_joint"``, or ``"none"``;
            ``grasp_delay_s`` is the grasp window applied before engaging (see :class:`GraspAssist`).
    """
    spec = dict(spec or {})
    mechanism = spec.get("mechanism", "friction")
    if mechanism == "none":
        return NullGraspAssist(env)

    arm = spec.get("arm", "left_arm")
    target = spec.get("target", {})
    delay = float(spec.get("grasp_delay_s", 0.3))

    if mechanism == "friction":
        f = dict(spec.get("friction", {}))
        return FrictionGraspAssist(
            env, arm, target, engage_delay_s=delay,
            high=f.get("high", 100.0),
            low=f.get("low", env.robot.spec.finger_friction),
            verbose=f.get("verbose", False),
        )
    if mechanism == "target_friction":
        f = dict(spec.get("friction", {}))
        return TargetFrictionGraspAssist(
            env, arm, target, engage_delay_s=delay,
            high=f.get("high", 100.0), low=f.get("low", 0.5),
            reset=f.get("reset"), verbose=f.get("verbose", False),
        )
    if mechanism == "fixed_joint":
        j = dict(spec.get("fixed_joint", {}))
        return FixedJointGraspAssist(
            env, arm, target, engage_delay_s=delay,
            joint_type=j.get("joint_type", "fixed"),
            disable_pair_collision=j.get("disable_pair_collision", True),
            verbose=j.get("verbose", False),
        )
    raise ValueError(f"grasp assist: unknown mechanism {mechanism!r} "
                     "(expected 'friction', 'target_friction', 'fixed_joint', or 'none').")


def is_runtime_joint_grasp_assist(config: dict) -> bool:
    """Whether any assist in a ``grasp_assist`` config creates physics joints at runtime.

    Currently only ``fixed_joint`` does. Such assists change the physics topology per env, which
    needs independent (non-replicated) physics — ``scene.replicate_physics = False``; replicated
    physics shares env_0's cooked physics across envs, so per-env runtime joints would only take
    effect for env_0. Friction / none need no topology change and can keep replication on.
    """
    return any(spec and spec.get("mechanism") == "fixed_joint"
               for spec in dict(config or {}).values())
