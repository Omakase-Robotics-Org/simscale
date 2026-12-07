"""The D1 coffee-pour task resolves in every mode and binds to the D1 spec."""

import pytest

from simscale.configs import get_task_config, loader, pose_range_for
from simscale.robot.binding import action_columns
from simscale.robot.spec import get_robot

TASKS = ("D1-CoffeePour-v0", "D1-CoffeePour-Mimic-v0")


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("mode", [None, *loader.VALID_MODES])
def test_resolves(task, mode):
    cfg = loader.resolve(task, mode)
    assert cfg["grasp_detect"] == {"right_arm": ["server"]}
    assert set(cfg["mimic_signals"]) == {"lift_clearance_m", "over_cup_radius_m", "pour_tilt_deg", "pour_end_tilt_deg"}


def test_ranges_and_bindings():
    task = get_task_config(TASKS[0])
    spec = get_robot("d1", overrides=task["robot"])
    assert pose_range_for(TASKS[0], "server")["x"] == (-0.06, 0.06)
    assert action_columns(spec) == {"left_arm": (slice(0, 7), 7), "right_arm": (slice(8, 15), 15)}
    assert spec.articulation_names == ["robot"]
    names = [n for arm in spec.arm_names for n in spec.lerobot_joint_names(arm)]
    assert len(names) == spec.action_dim == 16
    assert spec.gripper_delta_per_step == pytest.approx(0.0503791 / 20)
