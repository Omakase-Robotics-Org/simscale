"""Convert recorded D1 LeRobot episodes into SimScale source-demo HDF5.

The output follows the Isaac Lab dataset layout SimScale's annotation and
generation read (``data/demo_<i>/actions``, ``initial_state``, ``obs``) and carries
no per-step ``states``: object poses are not in the recordings, so annotation
replays the actions from the initial state (the fitted per-episode layout).

D1 recordings store ``observation.state`` and ``action`` as
``[left_arm(7), left_grip, right_arm(7), right_grip, lift, neck_pan, neck_tilt]``
(d1-isaaclab ``pour_reembody``; the action may stop after the grips). Grips are
closedness, 1.0 = closed. SimScale's D1 action is
``[left_arm(7), left_jaw, right_arm(7), right_jaw]`` with the jaw joint in meters;
the only transformation is :mod:`simscale.robot.d1.gripper`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from simscale.datasets.metadata import write_asset_paths
from simscale.robot.d1.gripper import closedness_to_joint, joint_to_closedness

LEFT_ARM, LEFT_GRIP, RIGHT_ARM, RIGHT_GRIP = slice(0, 7), 7, slice(8, 15), 15
LIFT, NECK_PAN, NECK_TILT = 16, 17, 18
MIN_COLUMNS = 16


@dataclass
class LeRobotEpisode:
    """One recorded episode: ``state`` and ``action`` arrays of shape ``(T, D)``."""

    index: int
    state: np.ndarray
    action: np.ndarray
    fps: float


def read_lerobot_episodes(root: str | Path, episodes: list[int]) -> list[LeRobotEpisode]:
    """Read selected episodes from a local LeRobot dataset (v2.x or v3.0 parquet layout)."""
    import pyarrow.parquet as pq

    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    fps = float(info.get("fps", 30))
    wanted = set(int(e) for e in episodes)
    rows: dict[int, list] = {e: [] for e in wanted}
    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(path, columns=["episode_index", "frame_index", "observation.state", "action"])
        ep = np.asarray(table.column("episode_index").to_pylist())
        hit = np.isin(ep, list(wanted))
        if not hit.any():
            continue
        frames = np.asarray(table.column("frame_index").to_pylist())[hit]
        states = [table.column("observation.state")[i].as_py() for i in np.flatnonzero(hit)]
        actions = [table.column("action")[i].as_py() for i in np.flatnonzero(hit)]
        for e, f, s, a in zip(ep[hit], frames, states, actions):
            rows[int(e)].append((int(f), s, a))
    out = []
    for e in sorted(wanted):
        if not rows[e]:
            raise KeyError(f"episode {e} not found under {root / 'data'}")
        rows[e].sort(key=lambda r: r[0])
        state = np.asarray([r[1] for r in rows[e]], dtype=np.float64)
        action = np.asarray([r[2] for r in rows[e]], dtype=np.float64)
        out.append(LeRobotEpisode(e, state, action, fps))
    return out


def to_simscale_action(spec, recorded: np.ndarray) -> np.ndarray:
    """Recorded ``(T, >=16)`` rows -> SimScale D1 actions ``(T, 16)`` (jaws in meters)."""
    recorded = np.asarray(recorded, dtype=np.float64)
    if recorded.ndim != 2 or recorded.shape[1] < MIN_COLUMNS:
        raise ValueError(f"expected (T, >= {MIN_COLUMNS}) D1 rows, got {recorded.shape}")
    out = np.empty((len(recorded), 16), dtype=np.float64)
    out[:, 0:7] = recorded[:, LEFT_ARM]
    out[:, 7] = closedness_to_joint(spec, "left", recorded[:, LEFT_GRIP])
    out[:, 8:15] = recorded[:, RIGHT_ARM]
    out[:, 15] = closedness_to_joint(spec, "right", recorded[:, RIGHT_GRIP])
    return out


def from_simscale_action(spec, action: np.ndarray) -> np.ndarray:
    """Inverse of :func:`to_simscale_action` for the first 16 columns (grips as closedness)."""
    action = np.asarray(action, dtype=np.float64)
    out = np.empty((len(action), 16), dtype=np.float64)
    out[:, LEFT_ARM] = action[:, 0:7]
    out[:, LEFT_GRIP] = joint_to_closedness(spec, "left", action[:, 7])
    out[:, RIGHT_ARM] = action[:, 8:15]
    out[:, RIGHT_GRIP] = joint_to_closedness(spec, "right", action[:, 15])
    return out


def _yaw_quat_xyzw(yaw_rad: float) -> list[float]:
    return [0.0, 0.0, math.sin(yaw_rad / 2.0), math.cos(yaw_rad / 2.0)]


def initial_state(spec, joint_order: list[str], first_state: np.ndarray, layout: dict,
                  table_z: float, cup_height: float, server_clearance: float) -> dict:
    """Scene state before the first action, as nested arrays with a leading batch dim of 1.

    Robot joints not in the recording (linkage bars, second jaw) are set from their
    leader through the URDF mimic multipliers by the simulator; here they start at the
    value their leader implies only for the driven jaws, and 0 otherwise.
    """
    q = {name: 0.0 for name in joint_order}
    body = spec.raw["body"]
    q.update({k: float(v) for k, v in body.get("base", {}).items()})
    q["lift_joint"] = float(first_state[LIFT]) if len(first_state) > LIFT else float(body["lift_joint"])
    if len(first_state) > NECK_TILT:
        q["neck_pan_joint"] = float(first_state[NECK_PAN])
        q["neck_tilt_joint"] = -float(first_state[NECK_TILT])   # dataset tilt sign is opposite to the URDF
    else:
        q["neck_pan_joint"] = float(body["neck_pan_joint"])
        q["neck_tilt_joint"] = float(body["neck_tilt_joint"])
    for arm, arm_slice, grip in (("left_arm", LEFT_ARM, LEFT_GRIP), ("right_arm", RIGHT_ARM, RIGHT_GRIP)):
        for name, value in zip(spec.arm_joint_names(arm), first_state[arm_slice]):
            q[name] = float(value)
        q[spec.gripper_drive_joint(arm)] = float(closedness_to_joint(spec, spec.arm_side(arm), first_state[grip]))
    missing = [name for name in q if name not in joint_order]
    if missing:
        raise ValueError(f"joint order lacks {missing}")
    joint_position = np.asarray([[q[name] for name in joint_order]], dtype=np.float32)
    sx, sy, syaw = layout["server"]
    cx, cy = layout["cup"][:2]
    zero7 = np.zeros((1, 6), dtype=np.float32)
    return {
        "articulation": {
            spec.raw["asset"]["scene_entity"]: {
                "joint_position": joint_position,
                "joint_velocity": np.zeros_like(joint_position),
                "root_pose": np.asarray([[0, 0, 0, 0, 0, 0, 1]], dtype=np.float32),
                "root_velocity": zero7.copy(),
            }
        },
        "rigid_object": {
            "server": {
                "root_pose": np.asarray([[sx, sy, table_z + server_clearance,
                                          *_yaw_quat_xyzw(math.radians(syaw))]], dtype=np.float32),
                "root_velocity": zero7.copy(),
            },
            "cup": {
                "root_pose": np.asarray([[cx, cy, table_z + cup_height / 2.0, 0, 0, 0, 1]], dtype=np.float32),
                "root_velocity": zero7.copy(),
            },
        },
    }


def proprioception(spec, recorded_state: np.ndarray) -> dict:
    """Per-step policy observations in SimScale's names (jaws in meters)."""
    s = np.asarray(recorded_state, dtype=np.float64)
    return {
        "left_arm_joint_pos": s[:, LEFT_ARM].astype(np.float32),
        "left_gripper_state": closedness_to_joint(spec, "left", s[:, LEFT_GRIP])[:, None].astype(np.float32),
        "right_arm_joint_pos": s[:, RIGHT_ARM].astype(np.float32),
        "right_gripper_state": closedness_to_joint(spec, "right", s[:, RIGHT_GRIP])[:, None].astype(np.float32),
    }


def _write_tree(group: h5py.Group, tree: dict) -> None:
    for key, value in tree.items():
        if isinstance(value, dict):
            _write_tree(group.require_group(key), value)
        else:
            group.create_dataset(key, data=np.asarray(value), compression="lzf")


# Isaac Lab's HDF5DatasetFileHandler reads a file without this root attribute as the
# legacy WXYZ format (version 0) and reorders every stored quaternion; poses here are XYZW.
HDF5_FORMAT_VERSION_XYZW = 1


def write_simscale_hdf5(path: str | Path, spec, episodes: list[LeRobotEpisode], layouts: dict,
                        *, joint_order: list[str], env_name: str, table_z: float, cup_heights: dict,
                        server_asset: str, server_clearance: float = 0.002) -> list[str]:
    """Write ``episodes`` as SimScale source demos; returns the demo names written."""
    names = []
    with h5py.File(path, "w") as f:
        f.attrs["format_version"] = HDF5_FORMAT_VERSION_XYZW
        data = f.create_group("data")
        data.attrs["env_args"] = json.dumps({"env_name": env_name, "type": 2})
        write_asset_paths(data, {"server": server_asset})
        data.attrs["D1_JOINT_ORDER"] = json.dumps(list(joint_order))
        total = 0
        for i, ep in enumerate(episodes):
            layout = layouts[str(ep.index)]
            demo = data.create_group(f"demo_{i}")
            actions = to_simscale_action(spec, ep.action).astype(np.float32)
            demo.create_dataset("actions", data=actions, compression="lzf")
            _write_tree(demo.require_group("initial_state"), initial_state(
                spec, joint_order, ep.state[0], layout, table_z,
                cup_heights[layout["cup_kind"]], server_clearance))
            _write_tree(demo.require_group("obs"), proprioception(spec, ep.state))
            demo.attrs["num_samples"] = len(actions)
            demo.attrs["success"] = True
            demo.attrs["seed"] = int(ep.index)
            demo.attrs["source_episode_index"] = int(ep.index)
            demo.attrs["source_fps"] = float(ep.fps)
            total += len(actions)
            names.append(f"demo_{i}")
        data.attrs["total"] = total
    return names


def read_simscale_actions(path: str | Path) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as f:
        return {name: f["data"][name]["actions"][()] for name in f["data"]}


def right_arm_subtask_proposal(recorded_action: np.ndarray, *, close_threshold: float = 0.85) -> dict:
    """Proposed right-arm subtask boundaries (frame indices) from the jaw command alone.

    ``grasp`` = first frame of the longest closed run, ``release`` = its last frame + 1.
    Pour boundaries need object poses and come from the simulator's signals during
    annotation; this proposal brackets them between grasp and release.
    """
    closed = np.asarray(recorded_action)[:, RIGHT_GRIP] > close_threshold
    edges = np.flatnonzero(np.diff(np.r_[0, closed.astype(int), 0]))
    if len(edges) == 0:
        return {"grasp": None, "release": None}
    starts, ends = edges[::2], edges[1::2]
    k = int(np.argmax(ends - starts))
    return {"grasp": int(starts[k]), "release": int(ends[k])}
