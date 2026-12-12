"""Missed camera/control deadlines must not become a faster training trajectory."""
from contextlib import nullcontext
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def exercise(monkeypatch, *, fps=30, work=0.0, quit_after=None, fail=False, composite=False, reset=False):
    path = Path(__file__).parents[3] / "runtime/lekiwi_recording.py"
    spec = importlib.util.spec_from_file_location("recording_timing_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    clock = [0.0]
    events = dict(exit_early=False, stop_recording=False, rerecord_episode=False)
    keys = ["arm_" + name + ".pos" for name in
            ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]
    keys += ["x.vel", "y.vel", "theta.vel"]
    sent = []

    class Robot:
        action_features = dict.fromkeys(keys, float)
        config = SimpleNamespace(observation_timeout_s=0.5)
        def get_observation(self):
            self.last_observation_at = clock[0]
            return dict.fromkeys(keys, 0.0) | {"wrist": np.zeros((4, 4, 3), dtype=np.uint8)}
        def send_action(self, action):
            sent.append(dict(action))
            clock[0] += work
            if quit_after == len(sent):
                events.update(stop_recording=True, exit_early=True)
            if fail:
                raise RuntimeError("serial failed after a stall")
        def _from_keyboard_to_base_action(self, pressed):
            return {"x.vel": 0.1, "y.vel": 0.0, "theta.vel": 0.0}

    class Dataset:
        features = {
            "observation.state": {"dtype": "float32", "shape": (6,), "names": keys[:6]},
            "observation.images.wrist": {"dtype": "video", "shape": (4, 4, 3),
                                         "names": ["height", "width", "channels"]},
            "action": {"dtype": "float32", "shape": (6,), "names": keys[:6]},
        }
        def __init__(self):
            self.fps = fps
            self.frames = []
            self.cleared = 0
        def add_frame(self, frame):
            self.frames.append(frame)
        def clear_episode_buffer(self):
            self.frames.clear()
            self.cleared += 1

    class Leader:
        def get_action(self):
            return {key.removeprefix("arm_"): 40.0 for key in keys[:6]}
    class Keyboard:
        def get_action(self):
            return {"w": None}
    class Composite:
        def get_action(self):
            return dict.fromkeys(keys, 40.0) | {"x.vel": 0.1, "y.vel": 0.0, "theta.vel": 0.0}
    class Timer:
        def __init__(self, hz, **kwargs):
            self.interval = 1.0 / hz
        def tick(self):
            self.start = clock[0]
        def section(self, name):
            return nullcontext()
        def wait(self):
            clock[0] = max(clock[0], self.start + self.interval)
        def log_run_summary(self):
            pass

    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(module, "CycleTimer", Timer)
    dataset = Dataset()
    state = SimpleNamespace(dataset=dataset, events=events, sent=sent, module=module)
    state.run = lambda: module.record_loop(
        robot=Robot(), events=events, fps=fps, control_hz=60,
        teleop=Composite() if composite else [Leader(), Keyboard()],
        teleop_action_processor=lambda pair: pair[0], robot_action_processor=lambda pair: pair[0],
        robot_observation_processor=lambda obs: obs, control_time_s=1.0,
        dataset=None if reset else dataset, single_task="Move an object", display_data=False,
    )
    return state


@pytest.mark.parametrize("fps", [25, 30])
def test_healthy_take_uses_dataset_fps_and_direct_60hz_follow(monkeypatch, fps):
    state = exercise(monkeypatch, fps=fps)
    state.run()
    assert len(state.dataset.frames) == fps
    assert len(state.sent) == 60
    assert state.sent[0]["arm_elbow_flex.pos"] == 40.0
    assert state.sent[0]["x.vel"] == 0.1
    assert state.dataset.cleared == 0
    assert state.dataset.frames[0]["action"].tolist() == [40.0] * 6
    assert state.dataset.frames[0]["observation.state"].shape == (6,)


@pytest.mark.parametrize("quit_after", [None, 1])
def test_slow_take_is_cleared_even_when_quit_arrives_during_the_stall(monkeypatch, quit_after):
    state = exercise(monkeypatch, work=0.1, quit_after=quit_after)
    with pytest.raises(RuntimeError, match="(?i)(cadence|timing|sample|fps)"):
        state.run()
    assert not state.dataset.frames
    assert state.dataset.cleared == 1
    assert state.events["invalid_timing"]


def test_exception_during_slow_take_marks_prefix_invalid_for_worker_salvage(monkeypatch):
    state = exercise(monkeypatch, work=0.1, fail=True)
    with pytest.raises(RuntimeError, match="serial failed"):
        state.run()
    assert not state.dataset.frames
    assert state.dataset.cleared == 1
    assert state.events["invalid_timing"]


def test_slow_reset_writes_no_data_and_can_still_follow(monkeypatch):
    state = exercise(monkeypatch, work=0.1, reset=True)
    state.run()
    assert len(state.sent) == 10
    assert not state.dataset.frames
    assert state.dataset.cleared == 0


def test_composite_action_interface_is_supported(monkeypatch):
    state = exercise(monkeypatch, composite=True, fps=25)
    state.run()
    assert len(state.dataset.frames) == 25
    assert state.sent[0]["arm_elbow_flex.pos"] == 40.0
    assert state.sent[0]["x.vel"] == 0.1
