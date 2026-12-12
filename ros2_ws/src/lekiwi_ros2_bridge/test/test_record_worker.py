"""Exercise worker orchestration with offline device and writer substitutes."""

from pathlib import Path
import runpy
import sys
import types
import pytest


@pytest.fixture
def worker(tmp_path, monkeypatch):
    runtime = Path(__file__).parents[3] / "runtime"
    monkeypatch.syspath_prepend(str(runtime))
    module = runpy.run_path(str(runtime / "task_runner.py"))
    handlers = {}
    monkeypatch.setattr(module["signal"], "signal", lambda sig, fn: handlers.update({sig: fn}))
    lifecycle = []
    datasets = []
    devices = []
    client_configs = []
    dataset_configs = []
    keyboard_events = dict(stop_recording=False, exit_early=False, rerecord_episode=False)
    listener = types.SimpleNamespace(stopped=False, stop_count=0)

    def stop_listener():
        listener.stopped = True
        listener.stop_count += 1

    listener.stop = stop_listener

    class Device:
        def __init__(self, *a, **kw):
            self.is_connected = False
            self.is_calibrated = True
            self.calibration = {"calibrated": True}
            arm_keys = ["arm_" + joint + ".pos" for joint in
                        ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]
            self.action_features = dict.fromkeys(arm_keys + ["x.vel", "y.vel", "theta.vel"], float)
            self.observation_features = self.action_features | {"front": (4, 4, 3), "wrist": (4, 4, 3)}
            self.name = "lekiwi_client"
            self.connect_count = 0
            self.disconnect_count = 0
            devices.append(self)

        def connect(self, **kw):
            self.is_connected = True
            self.connect_count += 1

        def disconnect(self):
            self.is_connected = False
            self.disconnect_count += 1

    class CompositeTeleoperator(Device):
        def __init__(self, devices, config=None, *, mapping=None):
            super().__init__()
            self.devices = devices
            self.mapping = mapping

    class Dataset:
        def __init__(self):
            self.frames = []
            self.saved_episodes = []
            self.discarded_episodes = []
            self.finalized = False

        @property
        def pending(self):
            return bool(self.frames)

        @pending.setter
        def pending(self, value):
            self.frames = ["pending-frame"] if value else []

        @classmethod
        def create(cls, **kwargs):
            assert kwargs["features"]["action"]["shape"] == (6,)
            assert kwargs["features"]["observation.state"]["shape"] == (6,)
            assert not any(name.endswith(".vel") for name in kwargs["features"]["action"]["names"])
            # Retain the observable directory side effect at this external boundary.
            dataset_configs.append(kwargs)
            Path(kwargs["root"]).mkdir(parents=True)
            dataset = cls()
            datasets.append(dataset)
            return dataset

        def has_pending_frames(self):
            return self.pending

        def save_episode(self):
            lifecycle.append("save")
            assert self.frames, "An empty episode must not count toward the requested total"
            self.saved_episodes.append(tuple(self.frames))
            self.frames.clear()

        def clear_episode_buffer(self):
            lifecycle.append("clear")
            self.discarded_episodes.append(tuple(self.frames))
            self.frames.clear()

        def finalize(self):
            lifecycle.append("finalize")
            self.finalized = True

    class BaseMapping:
        key_bindings = {
            "forward": "w", "backward": "s", "left": "a", "right": "d",
            "rotate_left": "z", "rotate_right": "x", "speed_up": "+", "speed_down": "-",
        }

    def init_keyboard_listener(*, reserved_keys):
        assert set(reserved_keys) == {"w", "s", "a", "d", "z", "x", "+", "-"}
        return listener, keyboard_events

    def make_default_processors(*, teleop, robot):
        return None, None, None

    config = lambda *a, **kw: types.SimpleNamespace(**kw)

    def client_config(**kwargs):
        client_configs.append(kwargs)
        return config(**kwargs)

    validate_record_rates = runpy.run_path(str(
        Path(__file__).parents[3] / "runtime/lekiwi_recording.py"
    ))["validate_record_rates"]
    arm_dataset_features = runpy.run_path(str(
        Path(__file__).parents[3] / "runtime/lekiwi_recording.py"
    ))["arm_dataset_features"]
    stubs = {
        "lerobot.configs.video": dict(RGBEncoderConfig=config),
        "lerobot.datasets": dict(LeRobotDataset=Dataset),
        "lerobot.processor": dict(
            KeyboardToBaseActionProcessorStep=BaseMapping,
            make_default_processors=make_default_processors,
        ),
        "lerobot.robots.lekiwi": dict(LeKiwiClient=Device, LeKiwiClientConfig=client_config),
        "lekiwi_recording": dict(arm_dataset_features=arm_dataset_features, record_loop=None, validate_record_rates=validate_record_rates),
        "lerobot.teleoperators.composite": dict(CompositeTeleoperator=CompositeTeleoperator),
        "lerobot.teleoperators.keyboard": dict(KeyboardTeleop=Device, KeyboardTeleopConfig=config),
        "lerobot.teleoperators.so_leader": dict(SO101Leader=Device, SO101LeaderConfig=config),
        "lerobot.utils.constants": dict(ACTION="action", OBS_STR="observation"),
        "lerobot.utils.feature_utils": dict(hw_to_dataset_features=lambda *args: {}),
        "lerobot.utils.keyboard_input": dict(init_keyboard_listener=init_keyboard_listener),
    }
    for full, attrs in stubs.items():
        parts = full.split(".")
        for i in range(1, len(parts) + 1):
            name = ".".join(parts[:i])
            if name not in sys.modules:
                stub = types.ModuleType(name)
                stub.__path__ = []
                monkeypatch.setitem(sys.modules, name, stub)
        stub = types.ModuleType(full)
        stub.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, full, stub)
    cfg = dict(
        dataset_root=str(tmp_path / "data"),
        task="Move an object",
        robot_id="lekiwi",
        leader_port="fake",
        leader_id="leader",
        dataset_repo_id="local/test",
        fps=30,
        episodes=1,
        episode_time_s=30.0,
        reset_time_s=0.0,
    )
    return types.SimpleNamespace(
        module=module, handlers=handlers, lifecycle=lifecycle, cfg=cfg,
        datasets=datasets, devices=devices, listener=listener, keyboard_events=keyboard_events,
        client_configs=client_configs, dataset_configs=dataset_configs,
    )


def send_recording_control(worker, control):
    if control in ("next", "rerecord", "quit"):
        if control == "next":
            worker.keyboard_events["next_requested"] = True
        elif control == "rerecord":
            worker.keyboard_events["rerecord_episode"] = True
        elif control == "quit":
            worker.keyboard_events["stop_recording"] = True
        worker.keyboard_events["exit_early"] = True
    elif control in ("sigint", "sigterm"):
        sig = getattr(worker.module["signal"], control.upper())
        worker.handlers[sig](None, None)


def install_recording_scenario(worker, monkeypatch, steps):
    """Replace only hardware ticks; keep orchestration and dataset state observable.

    Each step is (phase, frame, control). External keys update the listener's
    event dictionary. Like upstream record_loop, the fake consumes exit_early
    while leaving rerecord/stop decisions for the worker. The reset loop
    consumes rerecord without ending the reset.
    """
    remaining = list(steps)
    visits = []

    def record_loop(**kwargs):
        phase = "record" if "dataset" in kwargs else "reset"
        assert remaining, f"Unexpected extra {phase} phase"
        expected_phase, frame, control = remaining.pop(0)
        assert phase == expected_phase
        assert not kwargs["events"]["exit_early"], "An earlier key must not skip the next phase"
        assert not kwargs["events"]["rerecord_episode"], "An earlier R must not reject a later phase"
        assert not kwargs["events"].get("next_requested", False), "An earlier N must not end a later phase"
        dataset = worker.datasets[0]
        visits.append((phase, tuple(dataset.frames), tuple(dataset.saved_episodes)))
        if phase == "record" and frame is not None:
            dataset.frames.append(frame)
        if isinstance(control, Exception):
            raise control
        send_recording_control(worker, control)
        if kwargs.get("reset_phase") and control == "rerecord":
            kwargs["events"]["rerecord_episode"] = False
        # A real record_loop notices and clears this flag before returning.
        if kwargs["events"]["exit_early"]:
            kwargs["events"]["exit_early"] = False

    monkeypatch.setattr(sys.modules["lekiwi_recording"], "record_loop", record_loop)
    return remaining, visits


def assert_recording_resources_closed(worker):
    assert worker.listener.stopped, "Recording must stop its control listener"
    assert worker.listener.stop_count == 1
    connected_devices = [device for device in worker.devices if device.connect_count]
    assert len(connected_devices) == 2
    assert all(not device.is_connected and device.disconnect_count == 1 for device in connected_devices)


@pytest.mark.parametrize("interrupt", [False, True])
def test_record_saves_pending_frames_and_finalizes_on_stop(worker, monkeypatch, interrupt):
    if interrupt:
        # Stopping the first episode must not start another episode or a reset loop.
        worker.cfg["episodes"] = 2

    def record_loop(**kwargs):
        kwargs["dataset"].pending = True
        if interrupt:
            worker.handlers[worker.module["signal"].SIGINT](None, None)
            assert kwargs["events"]["exit_early"], (
                "Original record_loop only checks exit_early inside an episode"
            )

    monkeypatch.setattr(sys.modules["lekiwi_recording"], "record_loop", record_loop)
    worker.module["record"](worker.cfg, 5565, 5566)
    assert worker.lifecycle == ["save", "finalize"]


@pytest.mark.parametrize("dataset_root", ["existing", "omitted"])
def test_teleop_stops_without_creating_or_changing_a_dataset(worker, monkeypatch, dataset_root):
    root = Path(worker.cfg["dataset_root"])
    stopped_events = {}
    if dataset_root == "existing":
        root.mkdir()
        (root / "existing-episode.txt").write_text("keep recorded data")
    else:
        del worker.cfg["dataset_root"]

    def record_loop(**kwargs):
        assert "dataset" not in kwargs, "Pure teleop must not record frames"
        worker.handlers[worker.module["signal"].SIGINT](None, None)
        stopped_events.update(kwargs["events"])

    monkeypatch.setattr(sys.modules["lekiwi_recording"], "record_loop", record_loop)
    worker.module["teleop"](worker.cfg, 5565, 5566)

    assert stopped_events == dict(stop_recording=True, exit_early=True, rerecord_episode=False)
    assert worker.lifecycle == []
    if dataset_root == "existing":
        assert sorted(path.name for path in root.iterdir()) == ["existing-episode.txt"]
        assert (root / "existing-episode.txt").read_text() == "keep recorded data"
    else:
        assert not root.exists()


def test_next_saves_current_episode_before_reset_and_ends_reset_early(worker, monkeypatch):
    worker.cfg.update(episodes=2, reset_time_s=10.0)
    remaining, visits = install_recording_scenario(worker, monkeypatch, [
        ("record", "first", "next"),
        ("reset", None, "next"),
        ("record", "second", None),
    ])

    worker.module["record"](worker.cfg, 5565, 5566)

    assert not remaining
    assert visits == [
        ("record", (), ()),
        ("reset", (), (("first",),)),
        ("record", (), (("first",),)),
    ]
    assert worker.datasets[0].saved_episodes == [("first",), ("second",)]
    assert worker.datasets[0].finalized
    assert_recording_resources_closed(worker)


def test_rerecord_discards_final_episode_and_retries_same_saved_episode_index(worker, monkeypatch):
    worker.cfg["reset_time_s"] = 10.0
    remaining, visits = install_recording_scenario(worker, monkeypatch, [
        ("record", "discard-me", "rerecord"),
        ("reset", None, "next"),
        ("record", "replacement", None),
    ])

    worker.module["record"](worker.cfg, 5565, 5566)

    assert not remaining
    dataset = worker.datasets[0]
    assert dataset.saved_episodes == [("replacement",)]
    assert dataset.discarded_episodes == [("discard-me",)]
    assert visits == [
        ("record", (), ()),
        ("reset", (), ()),
        ("record", (), ()),
    ]
    assert worker.lifecycle == ["clear", "save", "finalize"]
    assert dataset.finalized
    assert_recording_resources_closed(worker)


def test_rerecord_during_reset_preserves_saved_episode_and_does_not_leak(worker, monkeypatch):
    worker.cfg.update(episodes=2, reset_time_s=10.0)
    remaining, _ = install_recording_scenario(worker, monkeypatch, [
        ("record", "first", None),
        ("reset", None, "rerecord"),
        ("record", "second", None),
    ])

    worker.module["record"](worker.cfg, 5565, 5566)

    assert not remaining
    dataset = worker.datasets[0]
    assert dataset.saved_episodes == [("first",), ("second",)]
    assert dataset.discarded_episodes == []
    assert dataset.finalized
    assert_recording_resources_closed(worker)


@pytest.mark.parametrize("control", ["quit", "sigint", "sigterm"])
def test_quit_saves_partial_episode_skips_reset_and_closes_resources(worker, monkeypatch, control):
    worker.cfg.update(episodes=3, reset_time_s=10.0)
    remaining, visits = install_recording_scenario(worker, monkeypatch, [
        ("record", "partial", control),
    ])

    worker.module["record"](worker.cfg, 5565, 5566)

    assert not remaining
    assert len(visits) == 1
    assert worker.datasets[0].saved_episodes == [("partial",)]
    assert worker.datasets[0].frames == []
    assert worker.datasets[0].finalized
    assert_recording_resources_closed(worker)


def test_record_loop_failure_finalizes_dataset_and_closes_resources(worker, monkeypatch):
    install_recording_scenario(worker, monkeypatch, [
        ("record", "interrupted", RuntimeError("camera disconnected")),
    ])

    with pytest.raises(RuntimeError, match="camera disconnected"):
        worker.module["record"](worker.cfg, 5565, 5566)

    assert worker.datasets[0].finalized
    assert_recording_resources_closed(worker)


@pytest.mark.parametrize("control", ["quit", "sigint", "sigterm"])
def test_stop_during_reset_preserves_already_saved_episode(worker, monkeypatch, control):
    worker.cfg.update(episodes=3, reset_time_s=10.0)
    remaining, visits = install_recording_scenario(worker, monkeypatch, [
        ("record", "keep-me", None),
        ("reset", None, control),
    ])

    worker.module["record"](worker.cfg, 5565, 5566)

    assert not remaining
    assert visits[-1] == ("reset", (), (("keep-me",),))
    assert worker.datasets[0].saved_episodes == [("keep-me",)]
    assert worker.datasets[0].frames == []
    assert worker.datasets[0].finalized
    assert_recording_resources_closed(worker)


def test_quit_during_rerecord_reset_discards_the_rejected_episode(worker, monkeypatch):
    worker.cfg.update(episodes=2, reset_time_s=10.0)
    remaining, _ = install_recording_scenario(worker, monkeypatch, [
        ("record", "discard-me", "rerecord"),
        ("reset", None, "quit"),
    ])

    worker.module["record"](worker.cfg, 5565, 5566)

    assert not remaining
    assert worker.datasets[0].saved_episodes == []
    assert worker.datasets[0].discarded_episodes == [("discard-me",)]
    assert worker.datasets[0].frames == []
    assert worker.datasets[0].finalized
    assert_recording_resources_closed(worker)


def test_empty_episode_does_not_consume_requested_saved_episode_count(worker, monkeypatch):
    worker.cfg.update(episodes=2, reset_time_s=10.0)
    remaining, _ = install_recording_scenario(worker, monkeypatch, [
        ("record", None, "next"),
        ("record", "first-nonempty", None),
        ("reset", None, None),
        ("record", "second-nonempty", None),
    ])

    worker.module["record"](worker.cfg, 5565, 5566)

    assert not remaining
    assert worker.datasets[0].saved_episodes == [("first-nonempty",), ("second-nonempty",)]
    assert worker.datasets[0].finalized
    assert_recording_resources_closed(worker)


def test_reset_failure_retains_already_saved_episode(worker, monkeypatch):
    worker.cfg.update(episodes=2, reset_time_s=10.0)
    install_recording_scenario(worker, monkeypatch, [
        ("record", "keep-me", None),
        ("reset", None, RuntimeError("reset feedback stopped")),
    ])

    with pytest.raises(RuntimeError, match="reset feedback stopped"):
        worker.module["record"](worker.cfg, 5565, 5566)

    assert worker.datasets[0].saved_episodes == [("keep-me",)]
    assert worker.lifecycle == ["save", "finalize"]
    assert_recording_resources_closed(worker)


def test_save_failure_does_not_reset_or_retry(worker, monkeypatch):
    worker.cfg.update(episodes=2, reset_time_s=10.0)
    _, visits = install_recording_scenario(worker, monkeypatch, [
        ("record", "pending", None),
        ("reset", None, None),
    ])

    def failed_save(dataset):
        worker.lifecycle.append("save failed")
        raise OSError("disk is full")

    monkeypatch.setattr(sys.modules["lerobot.datasets"].LeRobotDataset, "save_episode", failed_save)
    with pytest.raises(OSError, match="disk is full"):
        worker.module["record"](worker.cfg, 5565, 5566)

    assert visits == [("record", (), ())]
    assert worker.lifecycle == ["save failed", "finalize"]
    assert worker.datasets[0].saved_episodes == []
    assert_recording_resources_closed(worker)


@pytest.mark.parametrize("control", ["next", "rerecord", "quit", "sigint", "sigterm"])
def test_controls_during_save_do_not_invalidate_commit_or_contaminate_next_take(
    worker, monkeypatch, control,
):
    worker.cfg.update(episodes=2, reset_time_s=10.0)
    should_stop = control in ("quit", "sigint", "sigterm")
    _, visits = install_recording_scenario(worker, monkeypatch, [
        ("record", "first", None),
        ("reset", None, None),
        ("record", "second", None),
    ])
    dataset_type = sys.modules["lerobot.datasets"].LeRobotDataset
    save_episode = dataset_type.save_episode

    def save_with_control(dataset):
        if not dataset.saved_episodes:
            send_recording_control(worker, control)
        save_episode(dataset)

    monkeypatch.setattr(dataset_type, "save_episode", save_with_control)
    worker.module["record"](worker.cfg, 5565, 5566)

    if should_stop:
        assert visits == [("record", (), ())]
        assert worker.datasets[0].saved_episodes == [("first",)]
        assert worker.lifecycle == ["save", "finalize"]
    else:
        assert visits == [
            ("record", (), ()),
            ("reset", (), (("first",),)),
            ("record", (), (("first",),)),
        ]
        assert worker.datasets[0].saved_episodes == [("first",), ("second",)]
        assert worker.lifecycle == ["save", "save", "finalize"]
    assert_recording_resources_closed(worker)


def test_sigint_during_listener_startup_does_not_create_dataset(worker, monkeypatch):
    visits = []

    def init_keyboard_listener(*, reserved_keys):
        worker.handlers[worker.module["signal"].SIGINT](None, None)
        # The signal changed the old dictionary; returning a fresh dictionary
        # must not erase the stop request before dataset creation.
        return worker.listener, worker.keyboard_events

    monkeypatch.setattr(
        sys.modules["lerobot.utils.keyboard_input"], "init_keyboard_listener", init_keyboard_listener,
    )
    monkeypatch.setattr(
        sys.modules["lekiwi_recording"], "record_loop", lambda **kwargs: visits.append(kwargs),
    )

    worker.module["record"](worker.cfg, 5565, 5566)

    assert not Path(worker.cfg["dataset_root"]).exists()
    assert worker.datasets == []
    assert visits == []
    assert_recording_resources_closed(worker)


def test_dataset_creation_failure_closes_listener_and_connected_devices(worker, monkeypatch):
    def create(**kwargs):
        raise OSError("disk is full")

    monkeypatch.setattr(sys.modules["lerobot.datasets"].LeRobotDataset, "create", create)

    with pytest.raises(OSError, match="disk is full"):
        worker.module["record"](worker.cfg, 5565, 5566)

    assert worker.datasets == []
    assert worker.lifecycle == []
    assert_recording_resources_closed(worker)


class TestConfiguredCameras:
    @pytest.fixture(autouse=True)
    def camera_dependencies(self):
        # Import the real lightweight configs before worker substitutes the
        # hardware modules. This does not construct or connect a camera.
        from lerobot.cameras.opencv import OpenCVCameraConfig

        return OpenCVCameraConfig

    @pytest.mark.parametrize("wrist_camera", ["/dev/v4l/by-path/wrist", 0])
    def test_record_uses_only_wrist_and_preserves_video_for_index_zero(
        self, worker, monkeypatch, camera_dependencies, wrist_camera,
    ):
        worker.cfg.update(
            front_camera="", wrist_camera=wrist_camera,
            front_rotation=180, wrist_rotation=180, camera_warmup_s=20,
        )
        install_recording_scenario(worker, monkeypatch, [("record", "frame", None)])

        worker.module["record"](worker.cfg, 5565, 5566)

        cameras = worker.client_configs[0]["cameras"]
        assert set(cameras) == {"wrist"}
        camera = cameras["wrist"]
        assert isinstance(camera, camera_dependencies)
        expected_source = Path(wrist_camera) if isinstance(wrist_camera, str) else wrist_camera
        assert camera.index_or_path == expected_source
        assert (camera.width, camera.height, camera.fps, camera.fourcc) == (320, 240, 30, "YUYV")
        assert camera.warmup_s == 20
        assert worker.dataset_configs[0]["use_videos"] is True
        assert_recording_resources_closed(worker)
