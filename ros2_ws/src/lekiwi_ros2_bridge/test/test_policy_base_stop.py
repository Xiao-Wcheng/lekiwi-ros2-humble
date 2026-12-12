"""Connect the real arm-only client and policy runtime to the real bridge in memory."""

import json
from threading import Event
from types import SimpleNamespace

import pytest

from lekiwi_ros2_bridge.core import Controller, KEYS, POSITION_KEYS, VELOCITY_KEYS
from lekiwi_ros2_bridge.freshness import unpack_command
from test_arm_policy import load


BASE_STOP = dict.fromkeys(VELOCITY_KEYS, 0.0)


@pytest.mark.parametrize("stop_source", ["keyboard", "signal"])
@pytest.mark.parametrize("home", [False, True])
def test_operator_stop_zeros_an_already_moving_base_without_forwarding_old_arm(monkeypatch, stop_source, home):
    run = run_policy_stop(monkeypatch, stop_source, home=home)
    packets = run.packets
    assert packets[0]["action"]["x.vel"] == pytest.approx(.1)
    assert set(packets[0]["action"]) == set(KEYS)
    assert packets[0]["_lekiwi"]["sampled_at"] == pytest.approx(100.0)
    assert run.bridge_before_homing == BASE_STOP
    assert run.bridge_after_original_deadline == BASE_STOP
    assert packets[1]["action"] == BASE_STOP
    assert packets[1]["_lekiwi"]["sampled_at"] == pytest.approx(100.1)
    assert len(packets) == 2 + home
    if home:
        assert packets[2]["action"] == dict.fromkeys(POSITION_KEYS, 1.0) | BASE_STOP
    assert run.wrapper.hardware_failure is None


def test_base_stop_write_failure_blocks_configured_homing(monkeypatch):
    with pytest.raises(OSError, match="base stop transport failed"):
        run_policy_stop(monkeypatch, "keyboard", home=True, fail_stop=True)


def run_policy_stop(monkeypatch, stop_source, *, home, fail_stop=False):
    from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
    from lerobot.rollout.robot_wrapper import ThreadSafeRobot
    from lerobot.utils.errors import ActionDispatchCancelled

    now = [100.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    stop_requested = Event()
    pressed = {"w": None}
    state = dict.fromkeys(KEYS, 1.0)
    controller = Controller()
    controller.observe(state, now[0])
    controller.select("policy", now[0])

    result = SimpleNamespace(packets=[])
    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip="unused", cameras={}, arm_only=True))
    wrapper = result.wrapper = ThreadSafeRobot(robot)
    goals = dict.fromkeys(robot.action_features, 20.0)

    def send_string(payload, **kwargs):
        packet = json.loads(payload)
        action, sampled_at = unpack_command(packet, controller.command_timeout, now[0])
        if action == BASE_STOP and fail_stop:
            raise OSError("base stop transport failed")
        result.packets.append(packet)
        assert controller.external(
            "policy", action, now[0], sampled_at=sampled_at, expires_at=packet["_lekiwi"]["expires_at"],
        )

    robot.zmq_cmd_socket = SimpleNamespace(send_string=send_string)
    robot._is_connected = True

    class Keyboard:
        is_connected = False

        def connect(self):
            self.is_connected = True

        def get_action(self):
            return pressed

        def disconnect(self):
            self.is_connected = False

    class Strategy:
        def setup(self, context):
            pass

        def run(self, context):
            wrapper.send_action(goals)
            assert controller.action(now[0])["x.vel"] == pytest.approx(.1)
            now[0] = 100.1
            if stop_source == "keyboard":
                pressed["q"] = None
                with pytest.raises(ActionDispatchCancelled):
                    wrapper.send_action(dict.fromkeys(goals, 40.0))
            else:
                stop_requested.set()

        def teardown(self, context):
            result.bridge_before_homing = controller.action(now[0])
            result.bridge_after_original_deadline = controller.action(100.31)
            if fail_stop:
                assert wrapper.hardware_failure is not None
            if home and wrapper.hardware_failure is None:
                wrapper.send_action(dict.fromkeys(goals, 1.0))
            robot._is_connected = False

    context = SimpleNamespace(hardware=SimpleNamespace(robot_wrapper=wrapper))
    load("arm_policy").run_policy_with_keyboard(context, Strategy(), stop_requested, keyboard_factory=Keyboard)
    return result


@pytest.mark.parametrize("invalid", [
    BASE_STOP | {"x.vel": .1},
    BASE_STOP | {"x.vel": False},
    BASE_STOP | {"y.vel": float("nan")},
    BASE_STOP | {"theta.vel": "0"},
    {"x.vel": 0.0},
])
def test_only_exact_numeric_zero_base_stop_is_accepted_from_policy(invalid):
    controller = Controller()
    controller.observe(dict.fromkeys(KEYS, 1.0), 100.0)
    controller.select("policy", 100.0)
    moving = dict.fromkeys(POSITION_KEYS, 2.0) | BASE_STOP | {"x.vel": .1}
    assert controller.external("policy", moving, 100.0)
    assert not controller.external("policy", invalid, 100.1)
    assert controller.action(100.1) == moving
    assert controller.external("policy", BASE_STOP, 100.1)
    assert controller.action(100.1) == BASE_STOP
    assert controller.action(100.31) == BASE_STOP


def test_base_stop_cannot_override_a_new_owner_latched_estop_or_expired_source():
    controller = Controller()
    controller.observe(dict.fromkeys(KEYS, 1.0), 100.0)
    controller.select("policy", 100.0)
    assert not controller.external("policy", BASE_STOP, 100.1, sampled_at=99.6)
    assert not controller.external("policy", BASE_STOP, 100.1, sampled_at=100.0, expires_at=100.05)
    assert not controller.external("policy", BASE_STOP, 100.6)
    controller.select("ros", 100.1)
    assert not controller.external("policy", BASE_STOP, 100.1)
    assert not controller.external("ros", BASE_STOP, 100.1)
    controller.select("policy", 100.1)
    controller.estop(True, 100.1)
    assert not controller.external("policy", BASE_STOP, 100.1)
