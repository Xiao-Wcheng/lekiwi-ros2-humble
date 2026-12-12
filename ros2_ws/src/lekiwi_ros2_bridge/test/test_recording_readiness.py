"""Each take waits out startup/save backlog before its fixed-FPS clock begins."""

import importlib.util
import json
import math
from pathlib import Path
from queue import Queue
import runpy
import signal
import sys
import threading
import time
from types import SimpleNamespace
import uuid

import cv2
import numpy as np
import pytest
import zmq

from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
from lerobot.robots.lekiwi.freshness import stamp
from lerobot.utils.errors import DeviceNotConnectedError
from test_recording_source_time import source_session


def packet(robot, sampled_at):
    ok, jpeg = cv2.imencode(".jpg", np.zeros((16, 16, 3), dtype=np.uint8))
    assert ok
    header = dict.fromkeys(robot.action_features, 0.0) | {
        "_cams": ["wrist"], "_lekiwi": stamp(sampled_at),
    }
    return [json.dumps(header).encode(), jpeg.tobytes()]


@pytest.mark.parametrize("fps", [25, 30])
@pytest.mark.parametrize("old_age", [0.3, 0.8])
def test_take_clock_begins_after_fresh_source_and_first_target_is_direct(monkeypatch, fps, old_age):
    session = source_session(monkeypatch, fps=fps)
    first = True
    ready_at = 10.06

    def receive():
        nonlocal first
        if first:
            first = False
            return packet(session.robot, 10.0 - old_age)
        if session.clock[0] < ready_at - 1e-9:
            return None
        source_at = ready_at + math.floor((session.clock[0] - ready_at + 1e-9) * fps) / fps
        return packet(session.robot, source_at)

    monkeypatch.setattr(session.robot, "_poll_and_get_latest_message", receive)
    monkeypatch.setattr(session.loop.time, "sleep", lambda delay: session.clock.__setitem__(0, session.clock[0] + delay))
    session.run()
    assert len(session.sent) == 60
    assert len(session.dataset.frames) == fps
    assert session.sent[0][0] == pytest.approx(ready_at)
    assert session.sent[0][1]["action"]["arm_elbow_flex.pos"] == pytest.approx(42.6)
    assert session.dataset.sources[0] == pytest.approx(ready_at)
    assert session.clock[0] == pytest.approx(11.06)
    assert not session.events["invalid_timing"]
    assert session.dataset.cleared == 0


@pytest.mark.parametrize("event", ["q", "n", "r", "signal"])
def test_waiting_for_source_respects_phase_controls_without_commands_or_frames(monkeypatch, event):
    session = source_session(monkeypatch, freeze=True, initial_age=0.3)

    def sleep(delay):
        session.clock[0] += delay
        if session.clock[0] >= 10.02 - 1e-9:
            session.events.update(exit_early=True, stop_recording=event in ("q", "signal"),
                                  rerecord_episode=event == "r")

    monkeypatch.setattr(session.loop.time, "sleep", sleep)
    session.run()
    assert session.clock[0] <= 10.03
    assert not session.sent and not session.dataset.frames
    assert not session.events["invalid_timing"]
    assert not session.events["exit_early"]
    assert session.events["rerecord_episode"] == (event == "r")
    assert session.events["stop_recording"] == (event in ("q", "signal"))


def test_reset_waits_out_stale_source_before_moving_and_ignores_r(monkeypatch):
    session = source_session(monkeypatch, reset=True, reset_phase=True)
    old_packet = packet(session.robot, 9.2)
    ready_at = 10.06
    pressed = False

    def receive():
        nonlocal old_packet
        if old_packet is not None:
            result, old_packet = old_packet, None
            return result
        if session.clock[0] + 1e-9 >= ready_at:
            return packet(session.robot, session.clock[0])
        return None

    def sleep(delay):
        nonlocal pressed
        session.clock[0] += delay
        if not pressed and session.clock[0] + 1e-9 >= 10.02:
            session.events.update(exit_early=True, rerecord_episode=True)
            pressed = True

    monkeypatch.setattr(session.robot, "_poll_and_get_latest_message", receive)
    monkeypatch.setattr(session.loop.time, "sleep", sleep)
    session.run()
    assert pressed
    assert session.sent[0][0] == pytest.approx(ready_at)
    assert len(session.sent) == 60
    assert session.clock[0] == pytest.approx(11.06)
    assert not session.dataset.frames
    assert not session.events["rerecord_episode"]
    assert not session.events["exit_early"]


@pytest.mark.parametrize(("keys", "commands"), [
    (("r",), 60), (("n",), 3), (("q",), 3), (("r", "n"), 3), (("n", "r"), 3),
])
def test_listener_controls_during_reset_motion(monkeypatch, keys, commands):
    from lerobot.utils import keyboard_input

    def capture_dispatch(callback, **kwargs):
        nonlocal dispatch
        dispatch = callback
        return None

    dispatch = None
    monkeypatch.setattr(keyboard_input, "create_key_listener", capture_dispatch)
    _, events = keyboard_input.init_keyboard_listener()
    session = source_session(monkeypatch, reset=True, reset_phase=True, events=events)
    send = session.robot.send_action

    def send_and_press(command):
        send(command)
        if len(session.sent) == 3:
            for key in keys:
                dispatch(key)
        if keys == ("r",) and len(session.sent) == 60:
            dispatch("r")

    monkeypatch.setattr(session.robot, "send_action", send_and_press)
    session.run()
    assert len(session.sent) == commands
    assert not session.dataset.frames
    assert not session.events["rerecord_episode"]
    assert not session.events["exit_early"]
    assert not session.events.get("next_requested", False)
    assert session.events["stop_recording"] == ("q" in keys)


def test_wait_for_stalled_source_times_out_before_recording_starts(monkeypatch):
    session = source_session(monkeypatch, freeze=True, initial_age=0.3)
    monkeypatch.setattr(session.loop.time, "sleep", lambda delay: session.clock.__setitem__(0, session.clock[0] + delay))
    with pytest.raises(RuntimeError, match="(?i)recording readiness.*timed out"):
        session.run()
    assert 15.0 <= session.clock[0] <= 15.01
    assert not session.sent and not session.dataset.frames
    assert not session.events["invalid_timing"]
    assert session.dataset.cleared == 0


@pytest.mark.parametrize("quit_during_last_poll", [False, True])
def test_reset_readiness_checks_deadline_and_quit_after_last_poll(monkeypatch, quit_during_last_poll):
    session = source_session(monkeypatch, reset=True, reset_phase=True)

    def receive():
        if session.clock[0] < 14.995 - 1e-9:
            return None
        session.clock[0] += 0.01
        if quit_during_last_poll:
            session.events.update(exit_early=True, stop_recording=True)
            return None
        return packet(session.robot, session.clock[0])

    monkeypatch.setattr(session.robot, "_poll_and_get_latest_message", receive)
    if quit_during_last_poll:
        assert session.run() is False
        assert session.events["stop_recording"]
    else:
        with pytest.raises(RuntimeError, match="Reset readiness timed out"):
            session.run()
    assert session.clock[0] == pytest.approx(15.005)
    assert not session.sent and not session.dataset.frames


def test_readiness_does_not_retry_an_uninitialized_socket(monkeypatch):
    session = source_session(monkeypatch)

    def fail():
        raise DeviceNotConnectedError("observation socket is not initialized")

    monkeypatch.setattr(session.robot, "_poll_and_get_latest_message", fail)
    with pytest.raises(DeviceNotConnectedError, match="socket is not initialized"):
        session.run()
    assert session.clock[0] == 10.0
    assert not session.sent


@pytest.mark.parametrize("reset_phase", [False, True])
def test_zero_duration_neither_waits_nor_reads_source(monkeypatch, reset_phase):
    session = source_session(monkeypatch, freeze=True, initial_age=0.3)

    def unexpected():
        raise AssertionError("zero-duration phase must not poll or wait")

    monkeypatch.setattr(session.robot, "get_observation", unexpected)
    monkeypatch.setattr(session.loop.time, "sleep", unexpected)
    session.loop.record_loop(
        robot=session.robot, events=session.events, fps=30, control_hz=60,
        teleop=SimpleNamespace(get_action=unexpected), teleop_action_processor=lambda pair: pair[0],
        robot_action_processor=lambda pair: pair[0], robot_observation_processor=lambda obs: obs,
        control_time_s=0, dataset=None if reset_phase else session.dataset, reset_phase=reset_phase,
    )
    assert not session.sent and not session.dataset.frames


@pytest.mark.parametrize("key", ["n", "r", "q", "signal"])
def test_worker_retries_unstarted_take_without_entering_stale_reset(monkeypatch, tmp_path, key):
    import lerobot.datasets as datasets
    import lerobot.processor as processors
    import lerobot.robots.lekiwi as robots
    import lerobot.teleoperators.keyboard as keyboards
    import lerobot.teleoperators.so_leader as leaders
    from lerobot.utils import keyboard_input
    composite = None
    if Path(__file__).parents[4].name == "lekiwi-ros2-humble":
        import lerobot.teleoperators.composite as composite

    session = source_session(monkeypatch)
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3] / "runtime"))
    worker = runpy.run_path(str(Path(__file__).parents[3] / "runtime/task_runner.py"))
    handlers, phases, saved, pending = {}, [], [], []
    delivered = False
    first = True

    def receive():
        nonlocal first
        if first:
            first = False
            return packet(session.robot, 9.2)  # Older than the client's own timeout.
        if session.clock[0] < 10.06 - 1e-9:
            return None
        return packet(session.robot, 10.06 + math.floor((session.clock[0] - 10.06 + 1e-9) * 30) / 30)

    def sleep(delay):
        nonlocal delivered
        session.clock[0] += delay
        if not delivered and session.clock[0] >= 10.02 - 1e-9:
            delivered = True
            if key == "signal":
                handlers[signal.SIGTERM](None, None)
            else:
                session.events.update(exit_early=True, stop_recording=key == "q", rerecord_episode=key == "r")

    class Device:
        calibration = {"ready": True}
        is_calibrated = True
        is_connected = False

        def __init__(self, config=None):
            self.event_queue = Queue()

        def connect(self, **kwargs):
            self.is_connected = True

        def disconnect(self):
            self.is_connected = False

        def get_action(self):
            return {name.removeprefix("arm_"): 42.0 for name in session.loop.ARM_DATASET_KEYS}

    class Keyboard(Device):
        def get_action(self):
            return {}

    class Composite(Device):
        def __init__(self, devices, mapping):
            super().__init__()

        def get_action(self):
            return dict.fromkeys(session.robot.action_features, 42.0) | {
                "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0,
            }

    class Dataset:
        @classmethod
        def create(cls, **kwargs):
            self = cls()
            self.fps, self.features = kwargs["fps"], kwargs["features"]
            return self

        def add_frame(self, frame):
            pending.append(frame)

        def has_pending_frames(self):
            return bool(pending)

        def save_episode(self):
            saved.append(pending.copy())
            pending.clear()

        def clear_episode_buffer(self):
            phases.append("discard")
            pending.clear()

        def finalize(self):
            phases.append("finalize")

    def record_loop(**kwargs):
        phases.append("record" if kwargs.get("dataset") is not None else "reset")
        return session.loop.record_loop(**kwargs)

    monkeypatch.setattr(session.robot, "_poll_and_get_latest_message", receive)
    monkeypatch.setattr(session.robot, "connect", lambda **kwargs: None)
    monkeypatch.setattr(session.robot, "disconnect", lambda: setattr(session.robot, "_is_connected", False))
    monkeypatch.setattr(session.loop.time, "sleep", sleep)
    monkeypatch.setattr(worker["signal"], "signal", lambda sig, fn: handlers.update({sig: fn}))
    monkeypatch.setattr(robots, "LeKiwiClient", lambda cfg: session.robot)
    monkeypatch.setattr(leaders, "SO101Leader", Device)
    monkeypatch.setattr(keyboards, "KeyboardTeleop", Keyboard)
    if composite is not None:
        monkeypatch.setattr(composite, "CompositeTeleoperator", Composite)
    monkeypatch.setattr(datasets, "LeRobotDataset", Dataset)
    monkeypatch.setattr(processors, "make_default_processors", lambda **kwargs: (
        lambda pair: pair[0], lambda pair: pair[0], lambda obs: obs,
    ))
    monkeypatch.setattr(keyboard_input, "init_keyboard_listener", lambda **kwargs: (None, session.events))
    monkeypatch.setitem(sys.modules, "lekiwi_recording", SimpleNamespace(
        arm_dataset_features=session.loop.arm_dataset_features,
        validate_record_rates=session.loop.validate_record_rates, record_loop=record_loop,
    ))
    if Path(__file__).parents[4].name == "lsx":
        import start_host
        monkeypatch.setattr(start_host, "camera_configs", lambda cfg: session.robot.config.cameras)
    else:
        import lekiwi_runtime_config
        monkeypatch.setattr(lekiwi_runtime_config, "make_camera_configs", lambda cfg: session.robot.config.cameras)
        if "make_camera_configs" in worker:
            worker["record"].__globals__["make_camera_configs"] = lambda cfg: session.robot.config.cameras
    cfg = dict(
        dataset_root=str(tmp_path / "worker-dataset"), dataset_repo_id="local/readiness",
        task="Move object", robot_id="fake", leader_id="fake", leader_port="FAKE_ONLY",
        fps=30, episodes=2, episode_time_s=0.1, reset_time_s=0.1,
    )
    worker["record"](cfg, 5565, 5566)
    assert delivered
    assert phases[0] == "record"
    assert phases[-1] == "finalize"
    if key in ("q", "signal"):
        assert not saved and "reset" not in phases
    else:
        assert len(saved) == 2
        assert [phase for phase in phases if phase in ("record", "reset")] == ["record", "record", "reset", "record"]
        assert phases.count("discard") == (key == "r")
        assert not session.events["rerecord_episode"]


def test_native_inproc_backlog_waits_for_fresh_first_and_post_save_take():
    spec = importlib.util.spec_from_file_location("recording_readiness_native", Path(__file__).parents[3] / "runtime/lekiwi_recording.py")
    loop = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loop)
    fps = 25 if Path(__file__).parents[4].name == "lekiwi-ros2-humble" else 30
    robot = LeKiwiClient(LeKiwiClientConfig(
        remote_ip="127.0.0.1", polling_timeout_ms=0, observation_timeout_s=0.5,
        cameras={"wrist": OpenCVCameraConfig(index_or_path="FAKE_ONLY", fps=fps, width=16, height=16)},
    ))
    robot._is_connected = True
    context = zmq.Context()
    endpoint = "inproc://record-ready-" + uuid.uuid4().hex
    ready, stop = threading.Event(), threading.Event()
    keys = tuple(robot.action_features)
    events = dict(stop_recording=False, exit_early=False, rerecord_episode=False)
    sent, frames, source_ages = [], [], []

    def produce():
        sender = context.socket(zmq.PUSH)
        sender.setsockopt(zmq.LINGER, 0)
        sender.setsockopt(zmq.SNDHWM, 2)
        sender.setsockopt(zmq.IMMEDIATE, 1)
        sender.bind(endpoint)
        ready.set()
        try:
            while not stop.is_set():
                try:
                    sender.send_multipart(packet(robot, time.monotonic()), zmq.NOBLOCK)
                except zmq.Again:
                    pass
                stop.wait(1 / fps)
        finally:
            sender.close(0)

    def send(message):
        sent.append(json.loads(message))
        events["exit_early"] = True  # End this healthy take after its first frame.

    def add_frame(frame):
        frames.append(frame)
        source_ages.append(time.monotonic() - robot.last_observation_at)

    def unexpected_clear():
        raise AssertionError("healthy queued startup/save must not invalidate the take")

    thread = threading.Thread(target=produce)
    thread.start()
    assert ready.wait(1)
    receiver = context.socket(zmq.PULL)
    receiver.setsockopt(zmq.LINGER, 0)
    receiver.setsockopt(zmq.RCVHWM, 2)
    receiver.connect(endpoint)
    robot.zmq_observation_socket = receiver
    robot.zmq_cmd_socket = SimpleNamespace(send_string=send)
    dataset = SimpleNamespace(fps=fps, features=loop.arm_dataset_features(robot, ["wrist"]),
                              add_frame=add_frame, clear_episode_buffer=unexpected_clear)
    teleop = SimpleNamespace(get_action=lambda: dict.fromkeys(keys, 42.0) | {
        "arm_gripper.pos": 10.0, "x.vel": 0.1, "y.vel": 0.0, "theta.vel": 0.0,
    })
    try:
        for _ in range(2):
            # First: device/listener/dataset setup. Second: synchronous encoding
            # after reset. The healthy producer continues while the client is idle.
            time.sleep(0.32)
            loop.record_loop(
                robot=robot, events=events, fps=fps, control_hz=60, teleop=teleop,
                teleop_action_processor=lambda pair: pair[0], robot_action_processor=lambda pair: pair[0],
                robot_observation_processor=lambda obs: obs, control_time_s=0.15,
                dataset=dataset, single_task="Move object",
            )
        assert len(sent) == len(frames) == 2
        assert all(message["action"]["arm_elbow_flex.pos"] == 42 for message in sent)
        assert max(source_ages) <= 2 / fps + 1 / 60
        assert not events["invalid_timing"]
    finally:
        robot._is_connected = False
        stop.set()
        thread.join(2)
        receiver.close(0)
        context.term()
