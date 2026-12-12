"""Regression: queued observations and commands retain source age, not receipt age."""
import json
from pathlib import Path
from types import SimpleNamespace
import platform
import uuid
import time

lekiwi_time = time

import pytest
import zmq

from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
from lerobot.robots.lekiwi import lekiwi_client, lekiwi_host
from lerobot.utils.errors import DeviceNotConnectedError


def clock_id():
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return platform.node() + ":" + str(uuid.getnode())


def stamp(sampled_at):
    return {"version": 1, "clock": clock_id(), "sampled_at": sampled_at}


def packet(client, sampled_at, **overrides):
    header = dict.fromkeys(client.action_features, 10.0)
    header.update(_cams=[], _lekiwi=stamp(sampled_at))
    header.update(overrides)
    return [json.dumps(header).encode()]


def test_packet_source_age_cannot_be_reset_by_late_receive(monkeypatch):
    monkeypatch.setattr(lekiwi_time, "monotonic", lambda: 100.0, raising=False)
    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip="unused", cameras={}))
    robot._is_connected = True
    robot._poll_and_get_latest_message = lambda: packet(robot, 99.0)
    with pytest.raises(DeviceNotConnectedError):
        robot.get_observation()
    assert not robot.last_remote_state


def test_untimestamped_packet_never_arms_client(monkeypatch):
    monkeypatch.setattr(lekiwi_time, "monotonic", lambda: 100.0, raising=False)
    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip="unused", cameras={}))
    robot._is_connected = True
    frames = packet(robot, 100.0)
    header = json.loads(frames[0]); del header["_lekiwi"]
    robot._poll_and_get_latest_message = lambda: [json.dumps(header).encode()]
    with pytest.raises(DeviceNotConnectedError):
        robot.get_observation()


def test_actual_inproc_queued_packet_does_not_refresh_source_age(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(lekiwi_time, "monotonic", lambda: clock[0], raising=False)
    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip="unused", cameras={}, polling_timeout_ms=0))
    robot._is_connected = True
    context = zmq.Context()
    sender, receiver = context.socket(zmq.PUSH), context.socket(zmq.PULL)
    sender.setsockopt(zmq.LINGER, 0); receiver.setsockopt(zmq.LINGER, 0)
    sender.bind("inproc://queued-observation"); receiver.connect("inproc://queued-observation")
    robot.zmq_observation_socket = receiver
    try:
        sender.send_multipart(packet(robot, 100.0))
        assert receiver.poll(1000)
        clock[0] = 100.7
        with pytest.raises(DeviceNotConnectedError):
            robot.get_observation()
    finally:
        sender.close(0); receiver.close(0); context.term()


def test_host_rejects_old_queued_command_before_motor_send(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(lekiwi_host.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(lekiwi_host.time, "sleep", lambda seconds: now.__setitem__(0, now[0]+seconds))
    sent, stops = [], []
    command = json.dumps({"_lekiwi": stamp(99.0), "action": {"x.vel": .2}})
    delivered = False
    def receive(flags):
        nonlocal delivered
        if not delivered:
            delivered = True
            return command
        raise zmq.Again()
    robot = SimpleNamespace(send_action=sent.append, stop_motion=lambda: stops.append(now[0]),
                            get_observation=lambda **kw: {})
    host = SimpleNamespace(zmq_cmd_socket=SimpleNamespace(recv_string=receive),
                           connection_time_s=.05, max_loop_freq_hz=60, watchdog_timeout_ms=500)
    encoder = SimpleNamespace(submit=lambda state: None, take=lambda: None)
    run = getattr(lekiwi_host, "run_host_loop", None)
    assert run is not None, "Independent host loop required"
    run(robot, host, encoder)
    assert not sent
    assert stops, "Rejecting a stale command must immediately stop motion"


def test_encoder_source_age_includes_camera_capture_before_jpeg(monkeypatch):
    from lerobot.robots.lekiwi.freshness import stamp as source_stamp
    monkeypatch.setattr(lekiwi_host.time, "monotonic", lambda: 100.2)
    monkeypatch.setattr(lekiwi_host.cv2, "imencode", lambda *args: (True, b"jpeg"))
    camera = SimpleNamespace(read_latest_with_timestamp=lambda: (object(), 100.0))
    worker = lekiwi_host.ObservationEncoder({"wrist": camera}, 100)
    try:
        worker.submit({"arm_gripper.pos": 30.0, "_lekiwi": source_stamp(100.1)})
        result = None
        for _ in range(100):
            result = worker.take()
            if result:
                break
            lekiwi_time.sleep(.001)
        assert result is not None
        assert json.loads(result[0])["_lekiwi"]["sampled_at"] == 100.0
    finally:
        worker.close()
