"""Source leases apply to arm targets even when the keyboard base is stationary."""
import ast
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import zmq

from lekiwi_ros2_bridge.core import Controller, KEYS, POSITION_KEYS, VELOCITY_KEYS, parse_header
from lekiwi_ros2_bridge.freshness import source_time, unpack_command
from lekiwi_ros2_bridge.transport import Transport


MODES = ["record", "policy"]
if Path(__file__).parents[4].name == "lekiwi-ros2-humble":
    MODES.append("teleop")


def callbacks():
    source = ast.parse((Path(__file__).parents[1] / "lekiwi_ros2_bridge/bridge_node.py").read_text())
    bridge = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "BridgeNode")
    methods = [node for node in bridge.body if isinstance(node, ast.FunctionDef)
               and node.name in ("_tick", "_select")]
    namespace = dict(source_time=source_time, time=time, math=math, json=json, cv2=cv2, np=np,
                     parse_header=parse_header, Trigger=SimpleNamespace(Response=SimpleNamespace))
    exec(compile(ast.Module(body=methods, type_ignores=[]), "bridge_callbacks", "exec"), namespace)
    return namespace


def ready_node(mode, clock):
    controller = Controller()
    controller.observe(dict.fromkeys(KEYS, 0.0) | {"arm_gripper.pos": 50.0}, 100.0)
    controller.select(mode, 100.0)
    wire = []
    transport = object.__new__(Transport)
    transport.command = SimpleNamespace(send_string=lambda body, flags: wire.append(json.loads(body)))
    node = SimpleNamespace(
        controller=controller, tasks=None, transport=SimpleNamespace(
            receive_observation=lambda: None, external_commands=lambda: [],
            send_action=transport.send_action, flush_commands=lambda: None,
        ), get_logger=lambda: SimpleNamespace(warning=lambda *args, **kwargs: None),
    )
    methods = callbacks()
    node._select = lambda mode, response: methods["_select"](node, mode, response)
    return node, lambda: methods["_tick"](node), wire


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("lifetime", [.3, .1])
def test_stationary_base_arm_target_keeps_its_producer_deadline(monkeypatch, mode, lifetime):
    clock = [100.0 + lifetime - .01]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    node, tick, wire = ready_node(mode, clock)
    target = dict.fromkeys(POSITION_KEYS, 80.0) | dict.fromkeys(VELOCITY_KEYS, 0.0)
    assert node.controller.external(mode, target, clock[0], sampled_at=100.0, expires_at=100.0 + lifetime)
    tick()
    assert wire[-1]["action"]["arm_elbow_flex.pos"] == 80.0
    assert wire[-1]["_lekiwi"]["sampled_at"] == 100.0
    assert wire[-1]["_lekiwi"]["expires_at"] == 100.0 + lifetime
    clock[0] = 100.0 + lifetime + .01
    with pytest.raises(ValueError):
        unpack_command(wire[-1], .5)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("base_speed", [0.0, .2])
@pytest.mark.parametrize("lifetime", [.3, .1])
def test_paused_host_never_applies_expired_unseen_arm_target(monkeypatch, mode, base_speed, lifetime):
    from lerobot.robots.lekiwi.lekiwi_host import run_host_loop

    clock = [100.0 + lifetime - .01]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    node, tick, wire = ready_node(mode, clock)
    target = dict.fromkeys(POSITION_KEYS, 80.0) | dict.fromkeys(VELOCITY_KEYS, 0.0) | {"x.vel": base_speed}
    assert node.controller.external(mode, target, clock[0], sampled_at=100.0, expires_at=100.0 + lifetime)
    tick()
    clock[0] = 100.0 + lifetime + .05
    tick()
    # The resumed host sees the newest conflated packet, while its last
    # observation is still within .5 s. The old goal has never reached motors.
    pending, applied = [json.dumps(wire[-1])], []
    def receive(flags):
        if pending:
            return pending.pop()
        raise zmq.Again()
    clock[0] = 100.0 + lifetime + .1
    host = SimpleNamespace(
        zmq_cmd_socket=SimpleNamespace(recv_string=receive),
        zmq_observation_socket=SimpleNamespace(send_multipart=lambda *args, **kwargs: None),
        connection_time_s=.001, max_loop_freq_hz=60, watchdog_timeout_ms=500,
    )
    robot = SimpleNamespace(send_action=applied.append, stop_base=lambda: None,
                            get_observation=lambda **kwargs: node.controller.state.copy())
    run_host_loop(robot, host, SimpleNamespace(submit=lambda state: None, take=lambda: None))
    assert applied
    assert all(action.get("arm_elbow_flex.pos", 0.0) == 0.0 for action in applied)
    assert all(action["x.vel"] == 0.0 for action in applied)


def test_expiry_parks_at_observed_pose_until_fresh_external_target(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    node, tick, wire = ready_node("record", clock)
    target = dict.fromkeys(POSITION_KEYS, 80.0) | dict.fromkeys(VELOCITY_KEYS, 0.0)
    assert node.controller.external("record", target, 100.0)
    node.controller.observe(dict.fromkeys(KEYS, 12.0), 100.3)
    clock[0] = 100.31
    tick()
    assert wire[-1]["action"]["arm_elbow_flex.pos"] == 12.0
    node.controller.observe(dict.fromkeys(KEYS, 14.0), 100.32)
    clock[0] = 100.33
    tick()
    assert wire[-1]["action"]["arm_elbow_flex.pos"] == 12.0
    assert node.controller.external("record", target, 100.33)
    tick()
    assert wire[-1]["action"]["arm_elbow_flex.pos"] == 80.0


def test_explicit_ros_position_goal_remains_a_position_goal():
    controller = Controller()
    controller.observe(dict.fromkeys(KEYS, 0.0), 100.0)
    controller.arm(["elbow_flex"], [math.pi / 2], 100.0)
    assert controller.action(100.4)["arm_elbow_flex.pos"] == pytest.approx(90.0)
