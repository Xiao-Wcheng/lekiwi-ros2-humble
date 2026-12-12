"""Exercise direct startup through the worker and the real LeKiwi client."""

import json
from pathlib import Path
import runpy
import signal
import threading
import time
from types import SimpleNamespace

import pytest
import zmq

from lerobot.robots import lekiwi as robots
from lerobot.robots.lekiwi import LeKiwiClient
from lerobot.robots.lekiwi.freshness import stamp
from lerobot.teleoperators import keyboard as keyboards
from lerobot.teleoperators import so_leader as leaders
from lerobot.utils.errors import DeviceNotConnectedError

RUNTIME = Path(__file__).parents[3] / "runtime"
ARM = {
    "arm_shoulder_pan.pos": 10.0,
    "arm_shoulder_lift.pos": -20.0,
    "arm_elbow_flex.pos": 42.0,
    "arm_wrist_flex.pos": 15.0,
    "arm_wrist_roll.pos": -4.0,
    "arm_gripper.pos": 33.0,
}
BASE = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}


def observation(sampled_at):
    header = dict.fromkeys(ARM | BASE, 0.0) | {"_cams": [], "_lekiwi": stamp(sampled_at)}
    return [json.dumps(header).encode()]


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.syspath_prepend(str(RUNTIME))
    module = runpy.run_path(str(RUNTIME / "task_runner.py"))
    handlers = {}
    closed, leader_reads = [], []

    class Leader:
        calibration = {"stored": True}
        is_calibrated = True
        is_connected = False
        action_features = {key.removeprefix("arm_"): float for key in ARM}

        def __init__(self, config):
            pass

        def connect(self, **kwargs):
            self.is_connected = True

        def get_action(self):
            leader_reads.append(time.monotonic())
            return {key.removeprefix("arm_"): value for key, value in ARM.items()}

        def disconnect(self):
            self.is_connected = False
            closed.append("leader")

    class Keyboard:
        is_connected = False
        action_features = {}

        def __init__(self, config):
            pass

        def connect(self, **kwargs):
            self.is_connected = True

        def get_action(self):
            return {}

        def disconnect(self):
            self.is_connected = False
            closed.append("keyboard")

    def stop():
        handlers[signal.SIGTERM](signal.SIGTERM, None)

    def run():
        cfg = dict(robot_id="fake", leader_id="fake", leader_port="FAKE_ONLY", fps=30,
                   task="Offline direct follow")
        module["teleop"](cfg, 5565, 5566)

    monkeypatch.setattr(signal, "signal", lambda sig, handler: handlers.update({sig: handler}))
    monkeypatch.setattr(leaders, "SO101Leader", Leader)
    monkeypatch.setattr(keyboards, "KeyboardTeleop", Keyboard)
    return SimpleNamespace(run=run, stop=stop, keyboard=Keyboard, closed=closed, leader_reads=leader_reads)


@pytest.mark.parametrize("poll_error", [False, True])
def test_worker_drains_native_queue_or_propagates_socket_failure(monkeypatch, caplog, worker, poll_error):
    context = zmq.Context()
    ready, stop_source = threading.Event(), threading.Event()
    observation_endpoint = "inproc://direct-startup-observation"
    command_endpoint = "inproc://direct-startup-command"
    commands = []

    def produce():
        with context.socket(zmq.PUSH) as sender:
            sender.setsockopt(zmq.LINGER, 0)
            sender.setsockopt(zmq.SNDHWM, 2)
            sender.setsockopt(zmq.IMMEDIATE, 1)
            sender.bind(observation_endpoint)
            ready.set()
            while not stop_source.is_set():
                try:
                    sender.send_multipart(observation(time.monotonic()), zmq.NOBLOCK)
                except zmq.Again:
                    pass
                stop_source.wait(1 / 30)

    class SharedContext:
        socket = staticmethod(context.socket)

        def term(self):
            pass  # The test owns the in-process endpoints and context.

    failure = zmq.ZMQError(zmq.ENOTSOCK)

    class Poller(zmq.Poller):
        def poll(self, timeout=None):
            if poll_error and timeout == 0:
                raise failure
            return super().poll(timeout)

    connect = zmq.Socket.connect

    def connect_only_in_process(socket, endpoint):
        return connect(socket, {
            "tcp://127.0.0.1:5565": command_endpoint,
            "tcp://127.0.0.1:5566": observation_endpoint,
        }[endpoint])

    class Client(LeKiwiClient):
        def __init__(self, config):
            super().__init__(config)
            self._zmq = SimpleNamespace(
                Context=SharedContext, PUSH=zmq.PUSH, PULL=zmq.PULL, LINGER=zmq.LINGER,
                CONFLATE=zmq.CONFLATE, RCVHWM=zmq.RCVHWM, Poller=Poller, POLLIN=zmq.POLLIN,
                NOBLOCK=zmq.NOBLOCK, ZMQError=zmq.ZMQError, Again=zmq.Again,
            )

        def send_action(self, action):
            assert time.monotonic() - self.last_observation_at <= 0.5
            result = super().send_action(action)
            commands.append(sink.recv_json())
            worker.stop()
            return result

        def disconnect(self):
            super().disconnect()
            worker.closed.append("robot")

    keyboard_connect = worker.keyboard.connect

    def slow_keyboard_setup(self, **kwargs):
        time.sleep(0.65)
        keyboard_connect(self, **kwargs)

    monkeypatch.setattr(robots, "LeKiwiClient", Client)
    monkeypatch.setattr(zmq.Socket, "connect", connect_only_in_process)
    monkeypatch.setattr(worker.keyboard, "connect", slow_keyboard_setup)

    thread = threading.Thread(target=produce)
    try:
        with context.socket(zmq.PULL) as sink:
            sink.setsockopt(zmq.LINGER, 0)
            sink.setsockopt(zmq.RCVTIMEO, 500)
            sink.bind(command_endpoint)
            thread.start()
            assert ready.wait(1)
            if poll_error:
                with pytest.raises(zmq.ZMQError) as result:
                    worker.run()
                assert result.value is failure
            else:
                worker.run()
    finally:
        stop_source.set()
        thread.join(2)
        context.destroy(linger=0)

    if poll_error:
        assert not commands and not worker.leader_reads
    else:
        assert "Expired LeKiwi source sample" in caplog.text
        assert [packet["action"] for packet in commands] == [ARM | BASE]
        assert len(worker.leader_reads) == 1
    assert sorted(worker.closed) == ["keyboard", "leader", "robot"]


@pytest.fixture
def scripted(monkeypatch, worker):
    clock = [10.0]
    sent, reads = [], []
    session = SimpleNamespace(clock=clock, sent=sent, reads=reads, receive=lambda: None)

    class Client(LeKiwiClient):
        def connect(self):
            self._is_connected = True

        def _poll_and_get_latest_message(self):
            reads.append(clock[0])
            return session.receive()

        def send_action(self, action):
            sent.append(action)
            worker.stop()

        def disconnect(self):
            super().disconnect()
            worker.closed.append("robot")

    monkeypatch.setattr(robots, "LeKiwiClient", Client)
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(time, "sleep", lambda delay: clock.__setitem__(0, clock[0] + delay))
    return session


@pytest.mark.parametrize("bad_packet", ["expired", "malformed", "empty"])
def test_worker_waits_for_first_complete_packet_before_reading_leader(worker, scripted, bad_packet):
    def receive():
        if scripted.clock[0] >= 10.04 - 1e-8:
            return observation(scripted.clock[0])
        return {
            "expired": lambda: observation(9.0),
            "malformed": lambda: [b"invalid JSON"],
            "empty": lambda: None,
        }[bad_packet]()

    scripted.receive = receive
    worker.run()

    assert worker.leader_reads == pytest.approx([10.04])
    assert scripted.sent == [ARM | BASE]
    assert sorted(worker.closed) == ["keyboard", "leader", "robot"]


def test_worker_times_out_after_five_seconds_without_complete_feedback(worker, scripted):
    with pytest.raises(RuntimeError, match=r"(?i)(feedback|readiness)"):
        worker.run()

    assert scripted.clock[0] == pytest.approx(15.0)
    assert not scripted.sent and not worker.leader_reads
    assert sorted(worker.closed) == ["keyboard", "leader", "robot"]


@pytest.mark.parametrize("cancel", [False, True])
def test_worker_checks_deadline_and_stop_after_last_initial_poll(worker, scripted, cancel):
    def receive():
        if scripted.clock[0] < 14.995 - 1e-8:
            return None
        scripted.clock[0] += 0.01
        if cancel:
            worker.stop()
        return observation(scripted.clock[0])

    scripted.receive = receive
    if cancel:
        worker.run()
    else:
        with pytest.raises(RuntimeError, match=r"(?i)(feedback|readiness)"):
            worker.run()

    assert scripted.clock[0] == pytest.approx(15.005)
    assert not scripted.sent and not worker.leader_reads
    assert sorted(worker.closed) == ["keyboard", "leader", "robot"]


def test_stop_during_keyboard_setup_closes_devices_without_polling(monkeypatch, worker, scripted):
    connect = worker.keyboard.connect

    def connect_and_stop(self, **kwargs):
        connect(self, **kwargs)
        worker.stop()

    monkeypatch.setattr(worker.keyboard, "connect", connect_and_stop)
    worker.run()

    assert not scripted.reads and not scripted.sent and not worker.leader_reads
    assert sorted(worker.closed) == ["keyboard", "leader", "robot"]


@pytest.mark.parametrize("error", [
    DeviceNotConnectedError("observation socket is not initialized"),
    zmq.ZMQError(zmq.ENOTSOCK),
    ValueError("invalid local socket configuration"),
])
def test_worker_propagates_unrelated_observation_error(worker, scripted, error):
    def receive():
        raise error

    scripted.receive = receive
    with pytest.raises(type(error)) as result:
        worker.run()

    assert result.value is error
    assert scripted.reads == [10.0]
    assert not scripted.sent and not worker.leader_reads
    assert sorted(worker.closed) == ["keyboard", "leader", "robot"]
