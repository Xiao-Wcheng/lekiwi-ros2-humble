"""The training schema excludes the independently controlled mobile base."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


ARM_KEYS = ["arm_" + joint + ".pos" for joint in
            ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]
BASE_KEYS = ["x.vel", "y.vel", "theta.vel"]


def runtime():
    path = Path(__file__).parents[3] / "runtime/lekiwi_recording.py"
    spec = importlib.util.spec_from_file_location("arm_schema_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("cameras", [{"wrist": (4, 4, 3)}, {"front": (4, 6, 3), "wrist": (6, 4, 3)}])
def test_only_six_arm_states_actions_and_configured_images_are_in_training_schema(cameras):
    physical = dict.fromkeys(ARM_KEYS + BASE_KEYS, float)
    robot = SimpleNamespace(action_features=physical, observation_features=physical | cameras | {"unused": (2, 2, 3)})
    features = runtime().arm_dataset_features(robot, cameras)
    assert features["action"]["shape"] == (6,)
    assert features["observation.state"]["shape"] == (6,)
    assert features["action"]["names"] == ARM_KEYS
    assert features["observation.state"]["names"] == ARM_KEYS
    assert set(features) == {"action", "observation.state"} | {"observation.images." + key for key in cameras}
    assert list(robot.action_features) == ARM_KEYS + BASE_KEYS


@pytest.mark.parametrize("missing", ["arm_elbow_flex.pos", "arm_gripper.pos"])
def test_missing_arm_joint_refuses_recording_schema(missing):
    physical = dict.fromkeys(ARM_KEYS + BASE_KEYS, float)
    physical.pop(missing)
    robot = SimpleNamespace(action_features=physical, observation_features=physical)
    with pytest.raises(ValueError, match="six|6|arm"):
        runtime().arm_dataset_features(robot, {})


def test_old_nine_dimensional_schema_is_rejected_instead_of_silently_recorded():
    features = {key: {"shape": (9,), "names": ARM_KEYS + BASE_KEYS} for key in ("action", "observation.state")}
    with pytest.raises(ValueError, match="six|6|arm"):
        runtime().validate_arm_dataset_features(features)
