"""Run actual bridge callbacks with in-memory transport; no ROS, network or devices."""

import ast
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from lekiwi_ros2_bridge.core import Controller, KEYS, parse_header
from lekiwi_ros2_bridge.freshness import source_time, stamp


def callbacks():
    source = ast.parse((Path(__file__).parents[1] / "lekiwi_ros2_bridge/bridge_node.py").read_text())
    bridge = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "BridgeNode")
    methods = [node for node in bridge.body if isinstance(node, ast.FunctionDef)
               and node.name in ("_tick", "_select", "_start_task")]
    namespace = dict(source_time=source_time, time=time, math=math, json=json, cv2=cv2, np=np, parse_header=parse_header,
                     Trigger=SimpleNamespace(Response=SimpleNamespace))
    exec(compile(ast.Module(body=methods, type_ignores=[]), "bridge_callbacks", "exec"), namespace)
    return namespace


def node_for_mode(mode, clock):
    controller = Controller()
    controller.observe(dict.fromkeys(KEYS, 10.0), 100.0)
    controller.select(mode, 100.0)
    controller.external(mode, dict.fromkeys(KEYS, 20.0), 100.0)
    queued = [("record" if mode == "follow" else mode, dict.fromkeys(KEYS, 30.0), time.monotonic(), time.monotonic() + .3)]
    observations, sent, stopped, started = [], [], [], []
    task = SimpleNamespace(mode=mode, log_path="fake.log", stop=lambda: stopped.append(mode),
                           start=started.append, finished=lambda: False)

    def drain():
        result = list(queued)
        queued.clear()
        return result

    transport = SimpleNamespace(
        receive_observation=lambda: observations.pop(0) if observations else None,
        external_commands=drain, send_action=lambda action, **kw: sent.append(action),
        flush_commands=queued.clear, relay_observation=lambda *args: None,
    )
    node = SimpleNamespace(
        controller=controller, tasks=task, transport=transport, expected_cameras=set(),
        image_pubs={}, allow_tasks=True, _publish_observation=lambda *args: None,
        get_logger=lambda: SimpleNamespace(warning=lambda *args, **kwargs: None),
    )
    methods = callbacks()
    node._select = lambda mode, response: methods["_select"](node, mode, response)
    return node, methods, queued, observations, sent, stopped, started


@pytest.mark.parametrize("mode", ["teleop", "record", "policy"])
@pytest.mark.parametrize("reconnected_same_tick", [False, True])
def test_stream_timeout_retires_task_and_old_commands_until_explicit_restart(monkeypatch, mode, reconnected_same_tick):
    clock = [101.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    node, methods, queued, observations, sent, stopped, started = node_for_mode(mode, clock)
    fresh = [json.dumps(dict.fromkeys(KEYS, 12.0) | {"_cams": [], "_lekiwi": stamp()}).encode()]
    if reconnected_same_tick:
        observations.append(fresh)
    methods["_tick"](node)
    assert node.controller.mode == "ros"
    assert stopped == [mode]
    assert not queued
    assert sent and all(action == {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0} for action in sent)

    # Even a retiring worker that keeps sending must not regain ownership on reconnect.
    clock[0] += 0.01
    observations.append(fresh)
    queued.append(("record" if mode == "follow" else mode, dict.fromkeys(KEYS, 40.0), time.monotonic(), time.monotonic() + .3))
    methods["_tick"](node)
    assert sent and all(action == {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0} for action in sent)
    assert not node.controller.armed
    assert not started

    response = methods["_start_task"](node, mode, SimpleNamespace())
    assert response.success and started == [mode]
    queued.append(("record" if mode == "follow" else mode, dict.fromkeys(KEYS, 50.0), time.monotonic(), time.monotonic() + .3))
    methods["_tick"](node)
    assert node.controller.mode == mode
    assert sent[-1]["arm_elbow_flex.pos"] == 50.0


def test_bridge_accepts_command_sampled_after_tick_entry_before_transport_returns(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    node, methods, queued, _, sent, _, _ = node_for_mode("record", clock)
    queued.clear()
    def receive():
        clock[0] = 100.01
        return None
    node.transport.receive_observation = receive
    node.transport.external_commands = lambda: [("record", dict.fromkeys(KEYS, 30.0), 100.005, 100.305)]
    methods["_tick"](node)
    assert node.controller.commanded_at == 100.005
    assert sent[-1]["arm_elbow_flex.pos"] == 30.0


@pytest.mark.parametrize("lifetime", [.3, .1])
def test_bridge_forwards_original_motion_source_time_in_actual_transport_packet(monkeypatch, lifetime):
    from lekiwi_ros2_bridge.transport import Transport
    from lekiwi_ros2_bridge.freshness import unpack_command

    clock = [100.0 + lifetime - .01]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    node, methods, queued, _, _, _, _ = node_for_mode("record", clock)
    queued.clear()
    action = dict.fromkeys(KEYS, 20.0) | {"x.vel": .2, "y.vel": 0.0, "theta.vel": 0.0}
    node.transport.external_commands = lambda: [("record", action, 100.0, 100.0 + lifetime)]
    wire = []
    actual_transport = object.__new__(Transport)
    actual_transport.command = SimpleNamespace(send_string=lambda body, flags: wire.append(json.loads(body)))
    node.transport.send_action = actual_transport.send_action
    methods["_tick"](node)
    assert wire[-1]["_lekiwi"]["sampled_at"] == 100.0
    assert wire[-1]["_lekiwi"]["expires_at"] == 100.0 + lifetime
    assert unpack_command(wire[-1], .5)[0]["x.vel"] == .2
    clock[0] = 100.0 + lifetime + .01
    with pytest.raises(ValueError):
        unpack_command(wire[-1], .5)
