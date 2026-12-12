"""Runtime JSON controls the actual bridge defaults before ROS overrides."""
import ast
import json
import math
from pathlib import Path

import pytest


def defaults(config):
    source = ast.parse((Path(__file__).parents[1] / "lekiwi_ros2_bridge/bridge_node.py").read_text())
    helper = next((node for node in source.body if isinstance(node, ast.FunctionDef)
                   and node.name == "runtime_control_defaults"), None)
    assert helper is not None, "Bridge defaults must consume runtime control_hz and observation_timeout_s"
    namespace = dict(Path=Path, math=math, json=json)
    exec(compile(ast.Module(body=[helper], type_ignores=[]), "runtime_control_defaults", "exec"), namespace)
    return namespace["runtime_control_defaults"](config)


def test_runtime_rates_and_timeout_reach_bridge_defaults(tmp_path):
    config = tmp_path / "runtime.json"
    config.write_text(json.dumps({"control_hz": 90, "observation_timeout_s": .2}))
    assert defaults(config) == {"frequency": 90.0, "observation_timeout": .2}


def test_mock_profile_without_real_config_keeps_safe_defaults(tmp_path):
    assert defaults(tmp_path / "absent.json") == {"frequency": 60.0, "observation_timeout": .5}


@pytest.mark.parametrize("values", [{"control_hz": 0}, {"observation_timeout_s": -1},
                                    {"control_hz": True}, {"observation_timeout_s": "bad"}])
def test_invalid_configured_cadence_is_refused(tmp_path, values):
    config = tmp_path / "runtime.json"
    config.write_text(json.dumps(values))
    with pytest.raises(ValueError):
        defaults(config)


def test_real_start_host_builds_independent_host_config_before_any_device_io(tmp_path, monkeypatch):
    import runpy
    import sys
    from types import SimpleNamespace
    from lerobot.robots import lekiwi
    from lerobot.robots.lekiwi import lekiwi_host

    ros_ws = Path(__file__).parents[3]
    runtime = ros_ws / "runtime"
    monkeypatch.syspath_prepend(str(runtime))
    cfg = json.loads((ros_ws / "config/runtime.json").read_text())
    port = tmp_path / "fake-serial-path"
    port.touch()
    cfg.update(robot_port=str(port), control_hz=90, observation_hz=20)
    config = tmp_path / "runtime.json"
    config.write_text(json.dumps(cfg))
    captured = []
    monkeypatch.setattr(lekiwi, "LeKiwi", lambda config: SimpleNamespace(calibration={"ready": True}))
    monkeypatch.setattr(lekiwi_host, "main", captured.append)
    monkeypatch.setattr(sys, "argv", ["start_host.py", "--config", str(config)])
    module = runpy.run_path(str(runtime / "start_host.py"))
    module["main"]()
    assert len(captured) == 1
    assert captured[0].host.max_loop_freq_hz == 90
    assert captured[0].host.observation_hz == 20
    assert captured[0].allow_calibration_prompt is False
