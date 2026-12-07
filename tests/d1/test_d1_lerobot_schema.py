"""Generated D1 LeRobot episodes use the recorded dataset's schema.

``tests/d1/data/coffee_pour_info.json`` is the ``features``/``fps``/``robot_type`` of
``OmakaseAI/coffee-pour-20261127-eyhd`` meta/info.json. With a local copy of real
episodes (``SIMSCALE_D1_COFFEE_LEROBOT``, default the scratch sample next to the
clone), the encoders are also checked against recorded rows.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from conftest import ROOT
from simscale.configs import get_task_config
from simscale.datasets.d1_lerobot import read_lerobot_episodes, to_simscale_action
from simscale.datasets.lerobot_schema import schema_for

INFO = json.loads((Path(__file__).parent / "data" / "coffee_pour_info.json").read_text())
# Added by LeRobotDataset itself, not by the writer's feature list.
LEROBOT_DEFAULT = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
REAL = Path(os.environ.get("SIMSCALE_D1_COFFEE_LEROBOT", ROOT.parent / "coffee-lerobot-sample"))


@pytest.fixture(scope="module")
def schema(coffee_spec):
    return schema_for(coffee_spec)


@pytest.fixture(scope="module")
def generated(schema):
    render = get_task_config("D1-CoffeePour-v0")["rendering"]
    return schema.dataset_features(width=render["render_width"] // render["image_downsample_factor"],
                                   height=render["render_height"] // render["image_downsample_factor"],
                                   fps=30)


def test_feature_keys_equal(generated):
    assert set(generated) == set(INFO["features"]) - LEROBOT_DEFAULT


def test_lowdim_names_shapes_dtypes(generated):
    for key in ("action", "observation.state"):
        assert generated[key]["dtype"] == INFO["features"][key]["dtype"]
        assert list(generated[key]["shape"]) == INFO["features"][key]["shape"]
        assert generated[key]["names"] == INFO["features"][key]["names"]
    assert generated["subtask_index"]["dtype"] == INFO["features"]["subtask_index"]["dtype"]
    assert list(generated["subtask_index"]["shape"]) == INFO["features"]["subtask_index"]["shape"]


def test_video_shapes_and_fps(generated):
    for key, real in INFO["features"].items():
        if real["dtype"] != "video":
            continue
        assert generated[key]["dtype"] == "video"
        assert list(generated[key]["shape"]) == real["shape"]
        assert generated[key]["video_info"]["video.fps"] == real["info"]["video.fps"] == INFO["fps"] == 30


def test_robot_type_and_fps(schema, coffee_spec):
    assert schema.robot_type == INFO["robot_type"]
    assert coffee_spec.raw["lerobot"]["fps"] == INFO["fps"]


@pytest.mark.skipif(not (REAL / "data").is_dir(), reason="no local copy of recorded episodes")
def test_encoders_reproduce_recorded_rows(schema, coffee_spec):
    for ep in read_lerobot_episodes(REAL, [7, 12]):
        joint_state = to_simscale_action(coffee_spec, ep.state)
        joint_action = to_simscale_action(coffee_spec, ep.action)
        state = np.stack([schema.encode_state(v) for v in joint_state])
        action = np.stack([schema.encode_action(v) for v in joint_action])
        assert state.dtype == action.dtype == np.float32
        rec_s, rec_a = ep.state.astype(np.float32), ep.action.astype(np.float32)
        arms = np.r_[0:7, 8:15]
        assert np.array_equal(state[:, arms], rec_s[:, arms])
        assert np.array_equal(action[:, arms], rec_a[:, arms])
        assert np.allclose(state[:, [7, 15]], rec_s[:, [7, 15]], atol=1e-6)
        assert np.array_equal(action[:, [7, 15]], rec_a[:, [7, 15]])
        assert set(np.unique(action[:, 15])) <= {np.float32(0.7), np.float32(1.0)}
        # lift and neck are the held body pose: lift and tilt exact to the recording's
        # spread, pan within its 17 mrad range.
        assert np.allclose(state[:, 16], rec_s[:, 16], atol=1e-6)
        assert np.allclose(state[:, 18], rec_s[:, 18], atol=1e-3)
        assert np.allclose(state[:, 17], rec_s[:, 17], atol=0.02)
