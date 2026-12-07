"""LeRobot -> SimScale HDF5 conversion of D1 episodes, on a synthetic dataset.

Round trip: arm joint trajectories are identical after conversion, the jaw column
is exactly the closedness map and inverts back, and the initial state places every
joint by name in the given simulator order.
"""

import importlib.util
import json

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import ROOT
from simscale.datasets.d1_lerobot import (
    from_simscale_action,
    read_lerobot_episodes,
    right_arm_subtask_proposal,
    write_simscale_hdf5,
)
from simscale.datasets.metadata import read_asset_paths
from simscale.robot.d1.gripper import closedness_to_joint


def _script():
    path = ROOT / "scripts" / "d1" / "lerobot_to_simscale_hdf5.py"
    module_spec = importlib.util.spec_from_file_location("lerobot_to_simscale_hdf5", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def _episode(rng, T, index):
    state = np.zeros((T, 19), dtype=np.float32)
    state[:, 0:7] = rng.uniform(-1, 1, size=(T, 7))
    state[:, 8:15] = rng.uniform(-1, 1, size=(T, 7))
    grip = np.full(T, 0.70, dtype=np.float32)
    grip[30:80] = 1.0
    state[:, 7] = 0.70
    state[:, 15] = np.where(grip > 0.9, 0.87, 0.70)
    state[:, 16] = 0.115
    state[:, 17] = -0.0281
    state[:, 18] = -0.6314
    action = state.copy()
    action[:, 15] = grip
    action[:, 0:7] += rng.normal(0, 1e-3, size=(T, 7)).astype(np.float32)
    return state, action


@pytest.fixture()
def dataset(tmp_path):
    rng = np.random.default_rng(3)
    root = tmp_path / "lerobot"
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"fps": 30, "codebase_version": "v2.1"}))
    chunk = root / "data" / "chunk-000"
    chunk.mkdir(parents=True)
    episodes = {}
    for index, T in ((7, 120), (12, 95)):
        state, action = _episode(rng, T, index)
        order = rng.permutation(T)
        table = pa.table({
            "episode_index": pa.array(np.full(T, index), pa.int64()),
            "frame_index": pa.array(np.arange(T)[order], pa.int64()),
            "observation.state": pa.array(list(state[order]), pa.list_(pa.float32())),
            "action": pa.array(list(action[order]), pa.list_(pa.float32())),
        })
        pq.write_table(table, chunk / f"episode_{index:06d}.parquet")
        episodes[index] = (state, action)
    return root, episodes


def test_round_trip(tmp_path, dataset, coffee_spec, layouts):
    spec = coffee_spec
    root, source = dataset
    script = _script()
    order = script.urdf_joint_order(spec)
    rng = np.random.default_rng(0)
    order = [order[i] for i in rng.permutation(len(order))]   # an arbitrary simulator order
    eps = read_lerobot_episodes(root, [7, 12])
    out = tmp_path / "src.hdf5"
    names = write_simscale_hdf5(out, spec, eps, layouts["episodes"], joint_order=order,
                                env_name="D1-CoffeePour-v0", table_z=0.745,
                                cup_heights={"kraft": 0.092, "clear": 0.0984},
                                server_asset="objects/CoffeeServer_d1/hario_v60_server_02")
    assert names == ["demo_0", "demo_1"]
    with h5py.File(out, "r") as f:
        for name, index in zip(names, (7, 12)):
            state, action = source[index]
            demo = f["data"][name]
            act = demo["actions"][()]
            assert act.shape == (len(action), 16) and act.dtype == np.float32
            assert np.array_equal(act[:, 0:7], action[:, 0:7])
            assert np.array_equal(act[:, 8:15], action[:, 8:15])
            assert np.array_equal(act[:, 7], closedness_to_joint(spec, "left", action[:, 7]).astype(np.float32))
            assert np.array_equal(act[:, 15], closedness_to_joint(spec, "right", action[:, 15]).astype(np.float32))
            back = from_simscale_action(spec, act)
            assert np.allclose(back[:, [7, 15]], action[:, [7, 15]], atol=1e-6)
            assert np.array_equal(demo["obs"]["right_arm_joint_pos"][()], state[:, 8:15])
            q = demo["initial_state"]["articulation"]["robot"]["joint_position"][()][0]
            by_name = dict(zip(order, q))
            for i, joint in enumerate(spec.arm_joint_names("right_arm")):
                assert by_name[joint] == state[0, 8 + i]
            assert np.isclose(by_name["neck_tilt_joint"], 0.6314)
            assert np.isclose(by_name["lift_joint"], 0.115)
            assert np.isclose(by_name["right_ee_jaw_r_joint"], 0.70 * 0.0503791, atol=1e-7)
            server = demo["initial_state"]["rigid_object"]["server"]["root_pose"][()][0]
            assert np.allclose(server[:2], layouts["episodes"][str(index)]["server"][:2], atol=1e-6)
            assert demo.attrs["num_samples"] == len(action)
        assert json.loads(f["data"].attrs["D1_JOINT_ORDER"]) == order
        # without it Isaac Lab treats the XYZW root poses as legacy WXYZ and reorders them
        assert f.attrs["format_version"] == 1
    assert read_asset_paths(out) == {"server": "CoffeeServer_d1/hario_v60_server_02"}


def test_right_arm_proposal(dataset):
    _, source = dataset
    assert right_arm_subtask_proposal(source[7][1]) == {"grasp": 30, "release": 80}


def test_rejects_short_rows(spec):
    from simscale.datasets.d1_lerobot import to_simscale_action
    with pytest.raises(ValueError):
        to_simscale_action(spec, np.zeros((3, 15)))


REAL = ROOT.parent / "coffee-lerobot-sample"


@pytest.mark.skipif(not (REAL / "data").is_dir(), reason="no local copy of recorded episodes")
def test_round_trip_real_episodes(tmp_path, coffee_spec, layouts):
    """Episodes 7 and 12 of the recorded dataset (LeRobot v3.0 parquet)."""
    spec = coffee_spec
    order = _script().urdf_joint_order(spec)
    eps = read_lerobot_episodes(REAL, [7, 12])
    out = tmp_path / "real.hdf5"
    write_simscale_hdf5(out, spec, eps, layouts["episodes"], joint_order=order,
                        env_name="D1-CoffeePour-v0", table_z=0.745,
                        cup_heights={"kraft": 0.092, "clear": 0.0984},
                        server_asset="objects/CoffeeServer_d1/hario_v60_server_02")
    with h5py.File(out, "r") as f:
        for i, ep in enumerate(eps):
            demo = f["data"][f"demo_{i}"]
            act = demo["actions"][()]
            rec = ep.action.astype(np.float32)
            assert len(act) == len(rec) == demo.attrs["num_samples"]
            assert np.array_equal(act[:, 0:7], rec[:, 0:7]) and np.array_equal(act[:, 8:15], rec[:, 8:15])
            back = from_simscale_action(spec, act.astype(np.float64))
            assert np.allclose(back[:, [7, 15]], rec[:, [7, 15]], atol=1e-6)
            q = dict(zip(order, demo["initial_state"]["articulation"]["robot"]["joint_position"][()][0]))
            assert np.isclose(q["lift_joint"], 0.115, atol=1e-4)
            assert np.isclose(q["neck_tilt_joint"], -ep.state[0, 18], atol=1e-6)
            lay = layouts["episodes"][str(ep.index)]
            proposal = right_arm_subtask_proposal(ep.action)
            assert proposal["grasp"] == lay["close_frame"]
            assert proposal["release"] == lay["release_frame"]
            print(f"episode {ep.index}: {len(rec)} frames, proposal {proposal}, "
                  f"fitted close/hold/release {lay['close_frame']}/{lay['hold_frame']}/{lay['release_frame']}")
