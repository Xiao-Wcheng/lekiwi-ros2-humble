"""ACT sees six arm dimensions; keyboard base is injected only into physical commands."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
from lerobot.robots.lekiwi.freshness import stamp, unpack_command
from lerobot.utils.constants import ACTION, OBS_STATE

ARM = ("arm_shoulder_pan.pos", "arm_shoulder_lift.pos", "arm_elbow_flex.pos",
       "arm_wrist_flex.pos", "arm_wrist_roll.pos", "arm_gripper.pos")
BASE = ("x.vel", "y.vel", "theta.vel")


def client():
    config = LeKiwiClientConfig(remote_ip="unused", cameras={})
    config.arm_only = True
    robot = LeKiwiClient(config)
    robot._is_connected = True
    sent = []
    robot.zmq_cmd_socket = SimpleNamespace(send_string=sent.append)
    return robot, sent


def test_arm_only_policy_features_and_observation_have_exactly_six_arm_dimensions():
    robot, _ = client()
    assert tuple(robot.action_features) == ARM
    assert tuple(robot.observation_features) == ARM
    state = dict.fromkeys(ARM + BASE, 10.0)
    robot._poll_and_get_latest_message = lambda: [json.dumps(state | {"_cams": [], "_lekiwi": stamp()}).encode()]
    observation = robot.get_observation()
    assert set(observation) == set(ARM) | {OBS_STATE}
    np.testing.assert_array_equal(observation[OBS_STATE], np.full(6, 10.0))


def test_keyboard_base_changes_only_wire_command_and_teardown_defaults_to_zero():
    robot, sent = client()
    values = dict(zip(ARM, [1, 2, 3, 4, 5, 60]))
    assert hasattr(robot, "set_base_action_provider"), "Need explicit keyboard base provider"
    robot.set_base_action_provider(lambda: {"x.vel": .1, "y.vel": -.1, "theta.vel": 30.0})
    returned = robot.send_action(values)
    assert unpack_command(json.loads(sent[-1]), .5)[0] == values | {"x.vel": .1, "y.vel": -.1, "theta.vel": 30.0}
    assert set(returned) == set(ARM) | {ACTION}
    np.testing.assert_array_equal(returned[ACTION], [1, 2, 3, 4, 5, 60])
    robot.set_base_action_provider(None)
    robot.send_action(values)
    assert unpack_command(json.loads(sent[-1]), .5)[0] == values | dict.fromkeys(BASE, 0.0)


@pytest.mark.parametrize("action", [dict.fromkeys(ARM[:-1], 0.0), dict.fromkeys(ARM + BASE, 0.0)])
def test_policy_cannot_supply_partial_arm_or_learned_base_commands(action):
    robot, sent = client()
    with pytest.raises(ValueError):
        robot.send_action(action)
    assert not sent


@pytest.mark.parametrize("base", [{"x.vel": 0.0}, dict.fromkeys(BASE, float("nan")), dict.fromkeys(BASE, True)])
def test_invalid_keyboard_base_is_never_sent(base):
    robot, sent = client()
    assert hasattr(robot, "set_base_action_provider"), "Need explicit keyboard base provider"
    robot.set_base_action_provider(lambda: base)
    with pytest.raises(ValueError):
        robot.send_action(dict.fromkeys(ARM, 0.0))
    assert not sent


def test_default_client_retains_physical_nine_dimensional_interface():
    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip="unused", cameras={}))
    assert tuple(robot.action_features) == ARM + BASE
