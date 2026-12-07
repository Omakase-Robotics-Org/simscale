import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
URDF = ROOT / "simscale" / "robot" / "d1" / "description" / "d1_bimanual_ag100.urdf"
CAMERAS = ROOT / "simscale" / "robot" / "d1" / "calibration" / "d1-jp-202611130002" / "cameras.json"
LAYOUTS = ROOT / "simscale" / "configs" / "tasks" / "data" / "d1_coffee_pour_layouts.json"
LANDMARKS = ROOT / "objects" / "CoffeeServer_d1" / "hario_v60_server_02" / "landmarks.json"


@pytest.fixture(scope="session")
def spec():
    from simscale.robot.spec import get_robot
    return get_robot("d1")


@pytest.fixture(scope="session")
def model(spec):
    from simscale.robot.d1.model import D1Model
    return D1Model(spec)


@pytest.fixture(scope="session")
def coffee_spec():
    from simscale.configs import get_task_config
    from simscale.robot.spec import get_robot
    return get_robot("d1", overrides=get_task_config("D1-CoffeePour-v0").get("robot"))


@pytest.fixture(scope="session")
def coffee_model(coffee_spec):
    from simscale.robot.d1.model import D1Model
    return D1Model(coffee_spec)


@pytest.fixture(scope="session")
def yurdf():
    yourdfpy = pytest.importorskip("yourdfpy")
    return yourdfpy.URDF.load(str(URDF), load_meshes=False, build_collision_scene_graph=False,
                              load_collision_meshes=False)


@pytest.fixture(scope="session")
def layouts():
    return json.loads(LAYOUTS.read_text())


@pytest.fixture(scope="session")
def landmarks():
    return json.loads(LANDMARKS.read_text())
