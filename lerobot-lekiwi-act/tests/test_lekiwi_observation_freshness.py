"""Freshness and complete camera packets without opening sockets or hardware."""

import json
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
from lerobot.rollout.robot_wrapper import ThreadSafeRobot
from lerobot.utils.errors import DeviceNotConnectedError
from lerobot.robots.lekiwi.freshness import stamp


@pytest.fixture
def client(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("lerobot.robots.lekiwi.lekiwi_client.time.monotonic", lambda: clock[0])
    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip="unused", cameras={}))
    robot._is_connected = True
    packets = []
    robot._poll_and_get_latest_message = lambda: packets.pop(0) if packets else None
    return robot, clock, packets


def packet(robot, *, cameras=None, value=10.0):
    cameras = cameras or {}
    state = dict.fromkeys(robot.action_features, value)
    return [json.dumps(state | {"_cams": list(cameras), "_lekiwi": stamp()}).encode(), *cameras.values()]


def test_initial_missing_observation_fails_without_disconnecting_transport(client):
    robot, _, _ = client
    with pytest.raises(DeviceNotConnectedError, match="observation"):
        robot.get_observation()
    assert robot.is_connected


def test_camera_free_cache_expires_without_refreshing_receive_time(client):
    robot, clock, packets = client
    packets.append(packet(robot))
    assert robot.get_observation()["arm_elbow_flex.pos"] == 10.0
    clock[0] = 100.49
    assert robot.get_observation()["arm_elbow_flex.pos"] == 10.0
    assert robot.last_observation_at == 100.0
    clock[0] = 100.51
    with pytest.raises(DeviceNotConnectedError, match="observation"):
        robot.get_observation()
    assert robot.is_connected


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True])
def test_client_rejects_unbounded_or_nonpositive_observation_timeout(timeout):
    config = LeKiwiClientConfig(remote_ip="unused", cameras={})
    config.observation_timeout_s = timeout
    with pytest.raises(ValueError, match="observation_timeout_s"):
        LeKiwiClient(config)


def test_client_obeys_custom_cache_expiry(client):
    robot, clock, packets = client
    robot.config.observation_timeout_s = 0.1
    packets.append(packet(robot))
    robot.get_observation()
    clock[0] = 100.11
    with pytest.raises(DeviceNotConnectedError):
        robot.get_observation()


@pytest.mark.parametrize("bad_packet", ["absent", "corrupt", "bad_header", "missing_state"])
def test_incomplete_packet_cannot_refresh_or_partially_replace_last_complete_observation(client, bad_packet):
    robot, clock, packets = client
    robot._cameras_ft = {"front": (4, 5, 3)}
    jpeg = cv2.imencode(".jpg", np.full((4, 5, 3), 71, np.uint8))[1].tobytes()
    packets.append(packet(robot, cameras={"front": jpeg}))
    first = robot.get_observation()
    clock[0] = 100.25
    if bad_packet == "absent":
        invalid = packet(robot, value=30.0)
    elif bad_packet == "corrupt":
        invalid = packet(robot, cameras={"front": b"not jpeg"}, value=30.0)
    elif bad_packet == "bad_header":
        invalid = [b"not json"]
    else:
        invalid = [json.dumps({"_cams": ["front"]}).encode(), jpeg]
    packets.append(invalid)
    cached = robot.get_observation()
    assert cached["arm_elbow_flex.pos"] == 10.0
    np.testing.assert_array_equal(cached["front"], first["front"])
    assert robot.last_observation_at == 100.0
    clock[0] = 100.51
    packets.append(invalid)
    with pytest.raises(DeviceNotConnectedError):
        robot.get_observation()


def test_initial_missing_configured_camera_never_becomes_valid_observation(client):
    robot, _, packets = client
    robot._cameras_ft = {"front": (4, 5, 3)}
    packets.append(packet(robot))
    with pytest.raises(DeviceNotConnectedError):
        robot.get_observation()
    assert not robot.last_remote_state
    assert robot.last_observation_at == float("-inf")


def test_wrapper_uses_actual_receive_time_and_latches_observation_failure(client):
    robot, clock, packets = client
    wrapper = ThreadSafeRobot(robot)
    packets.append(packet(robot))
    wrapper.get_observation()
    clock[0] = 100.25
    wrapper.get_observation()
    assert wrapper.observation_time == 100.0
    clock[0] = 100.51
    with pytest.raises(DeviceNotConnectedError):
        wrapper.get_observation()
    assert "get_observation" in wrapper.hardware_failure
    assert wrapper.observation_time == 100.0
    packets.append(packet(robot))
    wrapper.get_observation()
    assert wrapper.hardware_failure is not None


def test_wrapper_local_robot_without_receive_timestamp_keeps_sample_bound(monkeypatch):
    monkeypatch.setattr("lerobot.rollout.robot_wrapper.time.monotonic", lambda: 123.0)
    wrapper = ThreadSafeRobot(SimpleNamespace(action_features={}, get_observation=lambda: {}))
    wrapper.get_observation()
    assert wrapper.observation_time == 123.0


def test_expired_observation_stops_real_policy_loop_and_skips_shutdown_homing(client):
    from lerobot.inference.sync import SyncInferenceEngine
    from lerobot.rollout.strategies.base import BaseStrategy
    from lerobot.utils.action_interpolator import ActionInterpolator
    from lerobot.utils.feature_utils import hw_to_dataset_features

    robot, clock, packets = client
    packets.append(packet(robot))
    initial = robot.get_observation()
    clock[0] = 101.0
    sent, policy_calls, closed = [], [], []
    # Real policy orchestration and client, with only network I/O replaced.
    robot.zmq_cmd_socket = SimpleNamespace(send_string=sent.append, close=lambda **kwargs: closed.append(True))
    wrapper = ThreadSafeRobot(robot)
    features = hw_to_dataset_features(robot.action_features, "action")
    features.update(hw_to_dataset_features(robot.observation_features, "observation"))
    policy = SimpleNamespace(
        config=SimpleNamespace(use_amp=False), select_action=policy_calls.append, drop_queued_actions=lambda: None
    )
    engine = SyncInferenceEngine(policy, lambda obs: obs, lambda action: action,
                                 features, list(robot.action_features), "Move", "cpu", robot.robot_type)
    strategy = BaseStrategy(SimpleNamespace())
    strategy._engine = engine
    strategy._interpolator = ActionInterpolator()
    hardware = SimpleNamespace(robot_wrapper=wrapper, initial_position={"arm_elbow_flex.pos": initial["arm_elbow_flex.pos"]},
                               teleop=None)
    context = SimpleNamespace(runtime=SimpleNamespace(
        shutdown_event=Event(), cadence_report=lambda summary: None,
        cfg=SimpleNamespace(fps=30, duration=1.0, use_torch_compile=False, display_data=False,
                            return_to_initial_position=True)), hardware=hardware)
    try:
        with pytest.raises(DeviceNotConnectedError):
            strategy.run(context)
    finally:
        strategy.teardown(context)
    assert not sent and not policy_calls
    assert closed == [True]
    assert not robot.is_connected
    assert "get_observation" in wrapper.hardware_failure
