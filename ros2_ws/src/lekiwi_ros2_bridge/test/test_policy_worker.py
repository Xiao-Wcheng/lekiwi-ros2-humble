"""Check policy wiring without downloading a model or opening a robot."""

from pathlib import Path
import runpy
import sys
import types

import pytest


RUNTIME = Path(__file__).parents[3] / "runtime"


@pytest.fixture
def policy_worker(tmp_path, monkeypatch):
    # Only configuration classes are real; all rollout and hardware boundaries
    # below are substitutes so these tests never load weights or connect devices.
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.configs.types import FeatureType, PolicyFeature

    monkeypatch.syspath_prepend(str(RUNTIME))
    module = runpy.run_path(str(RUNTIME / "task_runner.py"))
    calls = types.SimpleNamespace(clients=[], rollouts=[], builds=[], lifecycle=[], loaded=[])
    image_features = {
        "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 240, 320)),
    }
    policy_config = types.SimpleNamespace(
        type="act", image_features=image_features,
        input_features=image_features | {"observation.state": types.SimpleNamespace(shape=(6,))},
        output_features={"action": types.SimpleNamespace(shape=(6,))},
    )

    class PreTrainedConfig:
        @classmethod
        def from_pretrained(cls, path):
            calls.loaded.append(path)
            return policy_config

    def client_config(**kwargs):
        calls.clients.append(kwargs)
        return types.SimpleNamespace(**kwargs)

    def rollout_config(**kwargs):
        calls.rollouts.append(kwargs)
        return types.SimpleNamespace(**kwargs)

    def build_context(config, shutdown_event):
        context = types.SimpleNamespace(config=config, shutdown_event=shutdown_event)
        calls.builds.append(context)
        return context

    class Strategy:
        def __init__(self, config):
            self.config = config

        def setup(self, context):
            calls.lifecycle.append("setup")

        def run(self, context):
            calls.lifecycle.append("run")

        def teardown(self, context):
            calls.lifecycle.append("teardown")

    config = lambda **kwargs: types.SimpleNamespace(**kwargs)
    stubs = {
        "arm_policy": dict(run_policy_with_keyboard=lambda context, strategy, shutdown: (
            strategy.setup(context), strategy.run(context), strategy.teardown(context))),
        "lerobot.configs": dict(PreTrainedConfig=PreTrainedConfig),
        "lerobot.inference": dict(SyncInferenceConfig=config),
        "lerobot.robots.lekiwi": dict(LeKiwiClientConfig=client_config),
        "lerobot.rollout": dict(
            BaseStrategyConfig=config, RolloutConfig=rollout_config, build_rollout_context=build_context,
        ),
        "lerobot.rollout.strategies": dict(BaseStrategy=Strategy),
        "lerobot.utils.process": dict(ProcessSignalHandler=lambda **kwargs: config(shutdown_event=object())),
    }
    for full, attrs in stubs.items():
        for index in range(1, len(full.split("."))):
            name = ".".join(full.split(".")[:index])
            if name not in sys.modules:
                stub = types.ModuleType(name)
                stub.__path__ = []
                monkeypatch.setitem(sys.modules, name, stub)
        stub = types.ModuleType(full)
        stub.__path__ = []
        stub.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, full, stub)

    model = tmp_path / "pretrained_model"
    model.mkdir()
    cfg = dict(
        policy_path=str(model), policy_device="cpu", policy_duration_s=1,
        robot_id="lekiwi", fps=25, task="Move an object",
        front_camera="", wrist_camera="/dev/v4l/by-path/wrist",
        front_rotation=180, wrist_rotation=180, camera_warmup_s=20,
    )
    return types.SimpleNamespace(
        module=module, cfg=cfg, calls=calls, policy_config=policy_config,
        feature_type=FeatureType, feature_class=PolicyFeature, camera_class=OpenCVCameraConfig,
    )


def test_policy_passes_only_configured_wrist_camera_to_rollout(policy_worker):
    worker = policy_worker
    worker.module["policy"](worker.cfg, 5565, 5566)

    assert len(worker.calls.clients) == 1
    kwargs = worker.calls.clients[0]
    assert kwargs["arm_only"] is True
    assert "cameras" in kwargs, "Omitting cameras silently restores the upstream front+wrist defaults"
    assert set(kwargs["cameras"]) == {"wrist"}
    camera = kwargs["cameras"]["wrist"]
    assert isinstance(camera, worker.camera_class)
    assert (camera.width, camera.height, camera.fps, camera.fourcc) == (320, 240, 25, "YUYV")
    assert camera.index_or_path == Path(worker.cfg["wrist_camera"])
    assert camera.warmup_s == 20
    assert worker.calls.rollouts[0]["robot"].cameras is kwargs["cameras"]
    assert worker.calls.lifecycle == ["setup", "run", "teardown"]
    assert len(worker.calls.builds) == 1


@pytest.mark.parametrize("images", [
    {"observation.images.front": (3, 240, 320), "observation.images.wrist": (3, 240, 320)},
    {"observation.images.wrist": (3, 480, 640)},
])
def test_policy_rejects_incompatible_checkpoint_before_building_rollout(policy_worker, images):
    worker = policy_worker
    features = {
        key: worker.feature_class(type=worker.feature_type.VISUAL, shape=shape)
        for key, shape in images.items()
    }
    worker.policy_config.image_features = worker.policy_config.input_features = features

    with pytest.raises(ValueError):
        worker.module["policy"](worker.cfg, 5565, 5566)

    assert worker.calls.builds == [], "An incompatible camera checkpoint must fail before model/hardware startup"
    assert worker.calls.rollouts == []
    assert worker.calls.lifecycle == []
