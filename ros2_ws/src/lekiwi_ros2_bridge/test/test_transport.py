import json
import socket
import time
import zmq
from lekiwi_ros2_bridge.transport import Transport
from lekiwi_ros2_bridge.freshness import command_packet, unpack_command


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_multipart_latest_observation_command_and_selected_relay():
    ctx = zmq.Context()
    host_cmd, host_obs = ctx.socket(zmq.PULL), ctx.socket(zmq.PUSH)
    cp, op, rcp, rop, pcp, pop = [port() for _ in range(6)]
    host_cmd.bind(f"tcp://127.0.0.1:{cp}")
    host_obs.bind(f"tcp://127.0.0.1:{op}")
    t = Transport("127.0.0.1", cp, op, rcp, rop, pcp, pop)
    record_cmd, record_obs = ctx.socket(zmq.PUSH), ctx.socket(zmq.PULL)
    record_cmd.connect(f"tcp://127.0.0.1:{rcp}")
    record_obs.connect(f"tcp://127.0.0.1:{rop}")
    try:
        time.sleep(0.1)
        frames = [b'{"_cams":["front"]}', b"example-jpeg"]
        host_obs.send_multipart(frames)
        assert t.receive_observation(timeout_ms=500) == frames
        t.send_action({"x.vel": 0.1})
        assert host_cmd.poll(500)
        assert unpack_command(host_cmd.recv_json(), 0.5)[0] == {"x.vel": 0.1}
        record_cmd.send_json(command_packet({"x.vel": 0.2}))
        time.sleep(0.05)
        assert [(name, action) for name, action, sampled_at, expires_at in t.external_commands()] == [("record", {"x.vel": 0.2})]
        assert t.relay_observation("record", frames)
        assert record_obs.poll(500)
        assert record_obs.recv_multipart() == frames
        record_cmd.send_json(command_packet({"x.vel": 0.3}))
        time.sleep(0.03)
        t.flush_commands()
        assert t.external_commands() == []
    finally:
        t.close()
        for s in (host_cmd, host_obs, record_cmd, record_obs):
            s.close(0)
        ctx.term()
