"""Actual in-process ZeroMQ transport and bridge callbacks; no ROS or hardware."""
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import zmq

from lekiwi_ros2_bridge.core import Controller, KEYS
from lekiwi_ros2_bridge.transport import Transport
from lekiwi_ros2_bridge.freshness import command_packet, source_time, stamp, unpack_command


@pytest.mark.parametrize("meta", [None, {"version": 1, "clock": "other-computer", "sampled_at": 100.0}])
def test_incompatible_clock_or_legacy_observation_is_rejected(meta):
    with pytest.raises(ValueError):
        source_time({"_lekiwi": meta}, .5, 100.0)


@pytest.mark.parametrize("sampled_at", [99.49, 100.1, float("nan"), float("inf"), True])
def test_invalid_or_expired_source_timestamp_rejected(sampled_at):
    with pytest.raises(ValueError):
        source_time({"_lekiwi": stamp(sampled_at)}, .5, 100.0)


def test_relay_discards_queued_old_commands_and_accepts_fresh_action(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    context = zmq.Context()
    sender, receiver = context.socket(zmq.PUSH), context.socket(zmq.PULL)
    sender.bind("inproc://relay-age"); receiver.connect("inproc://relay-age")
    transport = object.__new__(Transport)
    transport.relays = {"record": (receiver, None)}
    try:
        sender.send_json(command_packet({"x.vel": .2}, 99.0))
        assert receiver.poll(1000)
        assert transport.external_commands() == []
        sender.send_json(command_packet({"x.vel": .1}, 100.0))
        assert receiver.poll(1000)
        assert transport.external_commands() == [("record", {"x.vel": .1}, 100.0, 100.3)]
    finally:
        sender.close(0); receiver.close(0); context.term()


def test_stale_observation_emits_only_base_stop_and_transport_retains_send_age(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    controller = Controller()
    controller.observe(dict.fromkeys(KEYS, 10.0), 100.0)
    controller.select("record", 100.0)
    controller.external("record", dict.fromkeys(KEYS, 20.0) | {"x.vel": .2}, 100.0)
    clock[0] = 101.0
    action = controller.action(101.0)
    assert action == {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
    context = zmq.Context()
    sender, receiver = context.socket(zmq.PUSH), context.socket(zmq.PULL)
    sender.bind("inproc://host-age"); receiver.connect("inproc://host-age")
    transport = object.__new__(Transport)
    transport.command = sender
    try:
        assert transport.send_action(action)
        assert receiver.poll(1000)
        packet = receiver.recv_json()
        assert unpack_command(packet, .5)[0] == action
        clock[0] = 102.0
        with pytest.raises(ValueError):
            unpack_command(packet, .5)
    finally:
        sender.close(0); receiver.close(0); context.term()


@pytest.mark.parametrize("lifetime", [.3, .1])
def test_relay_and_controller_do_not_renew_nearly_expired_command_lease(monkeypatch, lifetime):
    arrived_at = 100.0 + lifetime - .01
    clock = [arrived_at]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    context = zmq.Context()
    sender, receiver = context.socket(zmq.PUSH), context.socket(zmq.PULL)
    sender.bind("inproc://no-lease-renewal"); receiver.connect("inproc://no-lease-renewal")
    relay = object.__new__(Transport)
    relay.relays = {"record": (receiver, None)}
    action = dict.fromkeys(KEYS, 20.0) | {"x.vel": .2, "y.vel": 0.0, "theta.vel": 0.0}
    try:
        sender.send_json(command_packet(action, 100.0, max_age=lifetime))
        assert receiver.poll(1000)
        commands = relay.external_commands()
        assert len(commands) == 1
        assert len(commands[0]) == 4, "Relay must preserve original source time and deadline"
        name, payload, sampled_at, expires_at = commands[0]
        controller = Controller()
        controller.observe(dict.fromkeys(KEYS, 10.0), arrived_at)
        controller.select("record", arrived_at)
        assert controller.external(name, payload, arrived_at, sampled_at=sampled_at, expires_at=expires_at)
        assert controller.commanded_at == 100.0
        packet = command_packet(controller.action(arrived_at), controller.commanded_at, max_age=.3,
                                expires_at=controller.command_expires_at)
        assert unpack_command(packet, .5)[0]["x.vel"] == .2
        clock[0] = 100.0 + lifetime + .01
        with pytest.raises(ValueError):
            unpack_command(packet, .5)
        assert controller.action(clock[0])["x.vel"] == 0.0
    finally:
        sender.close(0); receiver.close(0); context.term()
