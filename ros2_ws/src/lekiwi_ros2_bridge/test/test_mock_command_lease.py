"""The actual synthetic-host loop rejects bad leases without ending the session."""
import json
from types import SimpleNamespace

import pytest

from lekiwi_ros2_bridge import mock_host
from lekiwi_ros2_bridge.core import POSITION_KEYS, VELOCITY_KEYS
from lekiwi_ros2_bridge.freshness import command_packet


def run_host(monkeypatch, scheduled, until=100.4):
    clock, output, handlers = [100.0], [], {}
    class Socket:
        def __init__(self, kind): self.kind = kind
        def setsockopt(self, *args): pass
        def bind(self, *args): pass
        def poll(self, *args): return bool(scheduled and scheduled[0][0] <= clock[0] + 1e-9)
        def recv_json(self):
            _, packet = scheduled.pop(0)
            if isinstance(packet, Exception): raise packet
            return packet
        def send_multipart(self, frames, *args): output.append((clock[0], json.loads(frames[0])))
        def close(self, *args): pass
    context = SimpleNamespace(socket=Socket, term=lambda: None)
    monkeypatch.setattr(mock_host.zmq, "Context", lambda: context)
    monkeypatch.setattr(mock_host.signal, "signal", lambda sig, callback: handlers.__setitem__(sig, callback))
    monkeypatch.setattr(mock_host.time, "monotonic", lambda: clock[0])
    def sleep(seconds):
        clock[0] += seconds
        if clock[0] >= until:
            handlers[mock_host.signal.SIGTERM]()
    monkeypatch.setattr(mock_host.time, "sleep", sleep)
    mock_host.main()
    return output


@pytest.mark.parametrize("bad", [
    {},
    command_packet({}, sampled_at=100.0),
    command_packet({"x.vel": "bad", "y.vel": 0.0, "theta.vel": 0.0}, sampled_at=100.0),
    command_packet({"x.vel": .2, "y.vel": 0.0, "theta.vel": 0.0, "arm_gripper.pos": 101.0}, sampled_at=100.0),
    command_packet({"x.vel": .2}, sampled_at=99.0),
    json.JSONDecodeError("bad JSON", "broken", 0),
])
def test_bad_packet_stops_base_and_next_fresh_command_still_works(monkeypatch, bad):
    moving = dict.fromkeys(POSITION_KEYS, 50.0) | dict.fromkeys(VELOCITY_KEYS, 0.0) | {"x.vel": .2}
    output = run_host(monkeypatch, [
        (100.0, command_packet(moving, sampled_at=100.0)),
        (100.04, bad),
        (100.1, command_packet(moving | {"x.vel": .1}, sampled_at=100.1)),
    ])
    assert output[0][1]["x.vel"] == .2
    assert next(state for at, state in output if at >= 100.04)["x.vel"] == 0.0
    assert next(state for at, state in output if at >= 100.1)["x.vel"] == .1


@pytest.mark.parametrize("lifetime", [.3, .1])
def test_mock_stops_at_source_deadline_without_renewing_on_receipt(monkeypatch, lifetime):
    moving = dict.fromkeys(POSITION_KEYS, 50.0) | dict.fromkeys(VELOCITY_KEYS, 0.0) | {"x.vel": .2}
    output = run_host(monkeypatch, [(100.05, command_packet(moving, sampled_at=100.0, max_age=lifetime))])
    assert any(state["x.vel"] == .2 for _, state in output)
    after_deadline = [state for at, state in output if at > 100.0 + lifetime + 1e-9]
    assert after_deadline and all(state["x.vel"] == 0.0 for state in after_deadline)
