"""Exercise saved ACT, both processors, and the on-wire shutdown boundary offline."""

import json
import os
from pathlib import Path
from threading import Event

import pytest


@pytest.fixture(scope="module")
def checkpoint():
    location = os.getenv("LEKIWI_POLICY_CHECKPOINT")
    if not location:
        pytest.skip("Set LEKIWI_POLICY_CHECKPOINT to a saved six-joint ACT checkpoint")
    return Path(location)


@pytest.mark.parametrize("stop_at", ["observation", "inference", "action_processor", "keyboard", "serialize"])
def test_shutdown_discards_a_pending_saved_act_target(run_saved_policy, stop_at):
    context, strategy, packets = run_saved_policy(stop_at)
    assert len(packets) == 1
    assert packets[0][0]
    assert packets[0][2] == {"x.vel": 0., "y.vel": 0., "theta.vel": 0.}
    assert context.policy.policy.count_queued_actions() == 0
    assert not strategy.pending_motion_at_teardown
    assert context.hardware.robot_wrapper.hardware_failure is None


def test_saved_act_dispatch_keeps_model_arm_only_and_keyboard_base_on_wire(run_saved_policy):
    context, _, packets = run_saved_policy("normal")
    assert context.policy.policy.config.input_features["observation.state"].shape == (6,)
    assert context.policy.policy.config.output_features["action"].shape == (6,)
    assert context.policy.policy.count_queued_actions() == 0
    assert len(packets) == 2
    assert packets[1][2] == {"x.vel": 0., "y.vel": 0., "theta.vel": 0.}
    shutdown, provider, action = packets[0]
    assert not shutdown
    assert provider
    assert set(action) == set(context.data.ordered_action_keys) | {"x.vel", "y.vel", "theta.vel"}
    assert len(action) == 9
    assert action["x.vel"] == pytest.approx(0.1)


def test_shutdown_during_saved_act_inference_stops_a_previously_moving_base(run_saved_policy):
    _, strategy, packets = run_saved_policy("moving_inference")
    assert not strategy.pending_motion_at_teardown
    assert len(packets) == 2
    assert not packets[0][0]
    assert len(packets[0][2]) == 9
    assert packets[0][2]["x.vel"] == pytest.approx(0.1)
    assert packets[1][0]
    assert packets[1][2] == {"x.vel": 0., "y.vel": 0., "theta.vel": 0.}



def test_keyboard_quit_discards_saved_act_target_then_homes_with_base_zero(run_saved_policy):
    context, _, packets = run_saved_policy("keyboard", home=True)
    assert context.hardware.robot_wrapper.hardware_failure is None
    assert len(packets) == 151
    assert packets[0][2] == {"x.vel": 0., "y.vel": 0., "theta.vel": 0.}
    homing_packets = packets[1:]
    assert all(shutdown and not provider for shutdown, provider, _ in homing_packets)
    assert all(action["x.vel"] == action["y.vel"] == action["theta.vel"] == 0 for _, _, action in homing_packets)
    assert packets[-1][2]["arm_shoulder_pan.pos"] == pytest.approx(1.0)


@pytest.fixture
def run_saved_policy(checkpoint, monkeypatch):
    import cv2
    import numpy as np
    import torch

    repo = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(repo / "ros2_ws/runtime"))
    from arm_policy import run_policy_with_keyboard
    from lekiwi_recording import ARM_DATASET_KEYS
    from lerobot.configs import PreTrainedConfig
    from lerobot.inference import SyncInferenceConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
    from lerobot.robots.lekiwi.freshness import stamp
    from lerobot.rollout import BaseStrategyConfig, RolloutConfig, build_rollout_context
    from lerobot.rollout.strategies import BaseStrategy
    from lerobot.rollout.strategies import core

    cfg = json.loads((repo / "ros2_ws/config/runtime.json").read_text())
    if not (repo / "ros2_ws/runtime/lekiwi_runtime_config.py").is_file():
        from start_host import camera_configs
    else:
        from lekiwi_runtime_config import make_camera_configs as camera_configs
    cameras = camera_configs(cfg)

    jpegs = []
    for camera in cameras.values():
        ok, jpeg = cv2.imencode(".jpg", np.zeros((camera.height, camera.width, 3), np.uint8))
        assert ok
        jpegs.append(jpeg.tobytes())

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)

    def run(stop_at, *, home=False):
        policy = PreTrainedConfig.from_pretrained(checkpoint)
        policy.pretrained_path = checkpoint
        policy.device = "cpu"
        shutdown = Event()
        now = 100.0
        packets = []
        calls = []
        observed = False

        class Wire:
            def __init__(self, client):
                self.client = client

            def send_string(self, value, **kwargs):
                packets.append((
                    shutdown.is_set(),
                    self.client._base_action_provider is not None,
                    json.loads(value)["action"],
                ))
                if stop_at == "normal":
                    shutdown.set()

            def close(self, linger=0):
                pass

        def connect(client):
            client.zmq_cmd_socket = Wire(client)
            client._is_connected = True

        def poll(client):
            nonlocal observed
            positions = dict.fromkeys(ARM_DATASET_KEYS, 2.0 if observed else 1.0)
            observed = True
            observation = {
                **positions, "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0,
                "_cams": list(cameras), "_lekiwi": stamp(),
            }
            return [json.dumps(observation).encode(), *jpegs]

        class Keyboard:
            is_connected = False

            def connect(self):
                self.is_connected = True

            def get_action(self):
                calls.append("keyboard")
                return {"w": None, "q": None} if stop_at == "keyboard" else {"w": None}

            def disconnect(self):
                self.is_connected = False

        original_select = ACTPolicy.select_action

        def select_action(policy, batch):
            nonlocal now
            calls.append("inference")
            action = original_select(policy, batch)
            if stop_at == "inference" or (stop_at == "moving_inference" and calls.count("inference") == 2):
                calls.append(stop_at)
                now += 0.6
                shutdown.set()
            return action

        original_dumps = json.dumps

        def dumps(value, *args, **kwargs):
            encoded = original_dumps(value, *args, **kwargs)
            if stop_at == "serialize" and isinstance(value, dict) and "action" in value:
                calls.append("serialize")
                shutdown.set()
            return encoded

        def advance(seconds):
            nonlocal now
            now += seconds


        def wrap_processor(processor, name):
            def process(value):
                result = processor(value)
                calls.append(name)
                if stop_at == name:
                    shutdown.set()
                return result
            return process

        class Strategy(BaseStrategy):
            def teardown(self, ctx):
                interpolator = self._require_interpolator()
                self.pending_motion_at_teardown = (
                    ctx.policy.policy.count_queued_actions() > 0
                    or not interpolator.needs_new_action()
                    or interpolator.emitted_policy_action
                )
                super().teardown(ctx)

        rollout = RolloutConfig(
            robot=LeKiwiClientConfig(remote_ip="unused", cameras=cameras, arm_only=True),
            policy=policy, strategy=BaseStrategyConfig(), inference=SyncInferenceConfig(),
            fps=10, device="cpu", duration=1, task="shutdown boundary",
            interpolation_multiplier=3, display_data=False, return_to_initial_position=home,
            status_interval_s=0,
        )
        with monkeypatch.context() as patch:
            patch.setattr(LeKiwiClient, "connect", connect)
            patch.setattr(LeKiwiClient, "_poll_and_get_latest_message", poll)
            patch.setattr(ACTPolicy, "select_action", select_action)
            patch.setattr(json, "dumps", dumps)
            patch.setattr("time.monotonic", lambda: now)
            patch.setattr("time.perf_counter", lambda: now)
            patch.setattr("lerobot.utils.cycle_timer.precise_sleep", advance)
            patch.setattr(core, "precise_sleep", lambda seconds: None)
            context = build_rollout_context(rollout, shutdown)
            for name in ("action_processor", "observation"):
                field = "robot_action_processor" if name == "action_processor" else "robot_observation_processor"
                setattr(context.processors, field, wrap_processor(getattr(context.processors, field), name))
            strategy = Strategy(rollout.strategy)
            run_policy_with_keyboard(context, strategy, shutdown, keyboard_factory=Keyboard)
        assert shutdown.is_set()
        if stop_at != "normal":
            assert stop_at in calls
        if stop_at == "observation":
            assert "inference" not in calls
        return context, strategy, packets

    yield run
    torch.set_num_threads(previous_threads)
