"""Real client/record-loop boundary: cached motion feedback must not become new training frames."""

from contextlib import nullcontext
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
from lerobot.robots.lekiwi.freshness import stamp


def source_session(monkeypatch, *, fps=30, phase=0.0, latency=0.0, jitter=0.0,
                   freeze=False, initial_age=0.0, reset=False, reset_phase=False,
                   stop=None, stop_at=0.05, error=False, events=None):
    path = Path(__file__).parents[3] / "runtime/lekiwi_recording.py"
    spec = importlib.util.spec_from_file_location("recording_source_under_test", path)
    loop = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loop)
    start = 10.0
    clock = [start]
    if events is None:
        events = dict(stop_recording=False, exit_early=False, rerecord_episode=False)
    robot = LeKiwiClient(LeKiwiClientConfig(
        remote_ip="127.0.0.1", polling_timeout_ms=0, observation_timeout_s=0.5,
        cameras={"wrist": OpenCVCameraConfig(index_or_path=0, fps=fps, width=16, height=16)},
    ))
    robot._is_connected = True
    physical_keys = tuple(robot.action_features)
    encoded, jpeg = cv2.imencode(".jpg", np.full((16, 16, 3), 42, dtype=np.uint8))
    assert encoded

    def packet(sampled_at):
        # Stationary state/images are legitimate when the source timestamp advances.
        header = dict.fromkeys(physical_keys, 0.0) | {"_cams": ["wrist"], "_lekiwi": stamp(sampled_at)}
        return [json.dumps(header).encode(), jpeg.tobytes()]

    if freeze:
        packets = [(start, packet(start - initial_age))]
    else:
        packets = []
        for index in range(-4, fps * 2):
            sampled_at = start - phase + index / fps
            arrival = sampled_at + latency + jitter * (1 + math.sin(index)) / 2
            packets.append((arrival, packet(sampled_at)))

    def receive():
        if error and clock[0] >= start + 0.05:
            if stop:
                events.update(exit_early=True, stop_recording=stop == "q", rerecord_episode=stop == "r")
            raise RuntimeError("observation transport failed")
        latest = None
        while packets and packets[0][0] <= clock[0] + 1e-9:
            latest = packets.pop(0)[1]
        return latest

    monkeypatch.setattr(robot, "_poll_and_get_latest_message", receive)
    sent = []
    robot.zmq_cmd_socket = SimpleNamespace(send_string=lambda message: sent.append((clock[0], json.loads(message))))

    class Teleop:
        def get_action(self):
            return dict.fromkeys(physical_keys, 42 + (clock[0] - start) * 10) | {
                "arm_gripper.pos": 10.0, "x.vel": 0.1, "y.vel": 0.0, "theta.vel": 0.0}

    class Timer:
        def __init__(self, hz, **kwargs):
            self.interval = 1 / hz
        def tick(self):
            self.started = clock[0]
        def section(self, name):
            return nullcontext()
        def wait(self):
            clock[0] = self.started + self.interval
            if stop and clock[0] >= start + stop_at:
                events.update(exit_early=True, stop_recording=stop == "q", rerecord_episode=stop == "r")
        def log_run_summary(self):
            pass

    class Dataset:
        def __init__(self):
            self.fps = fps
            self.features = loop.arm_dataset_features(robot, ["wrist"])
            self.frames, self.sources, self.times = [], [], []
            self.cleared = 0
        def add_frame(self, frame):
            self.frames.append(frame)
            self.sources.append(robot.last_observation_at)
            self.times.append(clock[0])
        def clear_episode_buffer(self):
            self.frames.clear()
            self.cleared += 1

    monkeypatch.setattr(loop.time, "monotonic", lambda: clock[0])
    def wait_for_source(delay):
        clock[0] += delay
        if stop and clock[0] >= start + stop_at:
            events.update(exit_early=True, stop_recording=stop == "q", rerecord_episode=stop == "r")
    monkeypatch.setattr(loop.time, "sleep", wait_for_source)
    monkeypatch.setattr(loop, "CycleTimer", Timer)
    dataset = Dataset()
    session = SimpleNamespace(loop=loop, robot=robot, events=events, dataset=dataset, sent=sent, clock=clock)
    session.run = lambda: loop.record_loop(
        robot=robot, events=events, fps=fps, control_hz=60, teleop=Teleop(),
        teleop_action_processor=lambda pair: pair[0], robot_action_processor=lambda pair: pair[0],
        robot_observation_processor=lambda obs: obs, control_time_s=0.4 if freeze else 1.0,
        dataset=None if reset else dataset, single_task="Move an object", reset_phase=reset_phase)
    return session


@pytest.mark.parametrize("fps", [25, 30])
def test_cached_source_cannot_be_saved_as_new_frames_with_new_leader_targets(monkeypatch, fps):
    session = source_session(monkeypatch, fps=fps, freeze=True)
    with pytest.raises(RuntimeError, match="(?i)(source|observation|sample|cadence)"):
        session.run()
    assert session.events["invalid_timing"]
    assert session.dataset.cleared == 1
    assert not session.dataset.frames
    assert len(session.dataset.sources) == 1


@pytest.mark.parametrize("fps", [25, 30])
@pytest.mark.parametrize("phase,latency,jitter", [(0, 0, 0), (0.007, 0.008, 0.005), (0.019, 0.012, 0.003)])
def test_asynchronous_sources_keep_60hz_direct_control_and_unique_25_or_30fps_frames(
    monkeypatch, fps, phase, latency, jitter,
):
    session = source_session(monkeypatch, fps=fps, phase=phase, latency=latency, jitter=jitter)
    session.run()
    assert len(session.sent) == 60
    assert session.sent[0][1]["action"]["arm_elbow_flex.pos"] == 42.0
    assert len(session.dataset.frames) == fps
    assert all(after > before for before, after in zip(session.dataset.sources, session.dataset.sources[1:]))
    assert all(frame["action"].shape == (6,) and frame["observation.state"].shape == (6,)
               for frame in session.dataset.frames)
    assert session.dataset.cleared == 0


@pytest.mark.parametrize("stop", ["q", "n", "r"])
def test_operator_can_cancel_old_initial_source_wait_without_starting_take(monkeypatch, stop):
    session = source_session(monkeypatch, freeze=True, initial_age=0.4, stop=stop)
    session.run()
    assert not session.events["invalid_timing"]
    assert not session.sent
    assert not session.dataset.frames
    assert session.dataset.cleared == 0


@pytest.mark.parametrize("stop", ["q", "n", "r"])
def test_operator_exit_during_short_phase_wait_keeps_the_valid_prefix(monkeypatch, stop):
    # Source times relative to take start: -.035, .005, .045, .085, .125.
    # The .05 poll saves .045; .083 is waiting for .085. The .09 key is
    # consumed at .10, before that pending frame's .12 deadline.
    session = source_session(monkeypatch, fps=25, phase=0.035, stop=stop, stop_at=0.09)
    session.run()
    assert len(session.dataset.frames) == 2
    assert session.dataset.sources == pytest.approx([9.965, 10.045])
    assert not session.events["invalid_timing"]
    assert session.dataset.cleared == 0
    assert session.events["rerecord_episode"] == (stop == "r")
    assert session.events["stop_recording"] == (stop == "q")


@pytest.mark.parametrize("stop", ["q", "n", "r"])
def test_operator_exit_after_a_missed_source_slot_still_discards_take(monkeypatch, stop):
    session = source_session(monkeypatch, fps=25, freeze=True, stop=stop, stop_at=0.09)
    with pytest.raises(RuntimeError, match="(?i)(source|sample|cadence)"):
        session.run()
    assert session.events["invalid_timing"]
    assert session.dataset.cleared == 1
    assert not session.dataset.frames


def test_transport_error_inside_source_grace_leaves_only_valid_frames_for_salvage(monkeypatch):
    session = source_session(monkeypatch, freeze=True, error=True)
    with pytest.raises(RuntimeError, match="transport failed"):
        session.run()
    assert not session.events["invalid_timing"]
    assert session.dataset.cleared == 0
    assert len(session.dataset.frames) == 1
    assert len(session.dataset.sources) == 1


def test_short_packet_cache_remains_available_for_60hz_reset_motion(monkeypatch):
    session = source_session(monkeypatch, freeze=True, reset=True)
    session.run()
    assert len(session.sent) == 24
    assert not session.dataset.frames
    assert session.dataset.cleared == 0


def test_unique_source_frames_round_trip_official_v3_h264(monkeypatch, tmp_path):
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets import LeRobotDataset

    session = source_session(monkeypatch, fps=25, phase=0.007, latency=0.008, jitter=0.005)
    output = tmp_path / "source_time_dataset"
    writer = LeRobotDataset.create(
        repo_id="local/source_time", root=output, fps=25, features=session.dataset.features,
        robot_type="lekiwi_client", use_videos=True, image_writer_threads=0,
        video_backend="pyav", rgb_encoder=RGBEncoderConfig(vcodec="h264"),
    )
    memory_add = session.dataset.add_frame

    def add_frame(frame):
        memory_add(frame.copy())
        writer.add_frame(frame)

    monkeypatch.setattr(session.dataset, "add_frame", add_frame)
    try:
        session.run()
        writer.save_episode()
    finally:
        writer.finalize()
    reader = LeRobotDataset(repo_id="local/source_time", root=output, video_backend="pyav")
    assert reader.num_frames == 25
    assert reader.num_episodes == 1
    assert reader[0]["observation.state"].shape == (6,)
    assert reader[0]["action"].shape == (6,)
    assert reader[0]["observation.images.wrist"].shape == (3, 16, 16)
    assert float(reader[24]["timestamp"]) == pytest.approx(0.96)
    assert len(list(output.rglob("*.mp4"))) == 1
