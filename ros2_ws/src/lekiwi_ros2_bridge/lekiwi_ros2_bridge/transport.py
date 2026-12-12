"""Single-threaded ZeroMQ ownership: one host connection and two isolated relays."""

import json
import zmq
from .freshness import command_packet, unpack_command


class Transport:
    def __init__(
        self,
        host="127.0.0.1",
        command_port=5555,
        observation_port=5556,
        record_command_port=5565,
        record_observation_port=5566,
        policy_command_port=5575,
        policy_observation_port=5576,
        teleop_command_port=5585,
        teleop_observation_port=5586,
    ):
        ports = (
            command_port,
            observation_port,
            record_command_port,
            record_observation_port,
            policy_command_port,
            policy_observation_port,
            teleop_command_port,
            teleop_observation_port,
        )
        if any(not 1 <= p <= 65535 for p in ports) or len(set(ports)) != len(ports):
            raise ValueError("Eight distinct TCP ports in [1,65535] are required")
        self.context = zmq.Context()
        self.sockets = []
        try:
            self.command = self._socket(zmq.PUSH)
            self.command.setsockopt(zmq.CONFLATE, 1)
            self.command.setsockopt(zmq.IMMEDIATE, 1)
            self.command.connect(f"tcp://{host}:{command_port}")
            self.observation = self._socket(zmq.PULL)
            self.observation.setsockopt(zmq.RCVHWM, 2)
            self.observation.connect(f"tcp://{host}:{observation_port}")
            self.relays = {}
            for name, cp, op in [
                ("record", record_command_port, record_observation_port),
                ("teleop", teleop_command_port, teleop_observation_port),
                ("policy", policy_command_port, policy_observation_port),
            ]:
                command, observation = self._socket(zmq.PULL), self._socket(zmq.PUSH)
                command.setsockopt(zmq.CONFLATE, 1)
                observation.setsockopt(zmq.SNDHWM, 2)
                observation.setsockopt(zmq.IMMEDIATE, 1)
                command.bind(f"tcp://127.0.0.1:{cp}")
                observation.bind(f"tcp://127.0.0.1:{op}")
                self.relays[name] = (command, observation)
        except Exception:
            self.close()
            raise

    def _socket(self, kind):
        s = self.context.socket(kind)
        s.setsockopt(zmq.LINGER, 0)
        self.sockets.append(s)
        return s

    def receive_observation(self, timeout_ms=0):
        if not self.observation.poll(timeout_ms):
            return None
        latest = None
        # Bounded work even if a faulty sender floods the socket.
        for _ in range(16):
            try:
                latest = self.observation.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                break
        return latest

    def external_commands(self):
        result = []
        for name, (command, _) in self.relays.items():
            for _ in range(16):
                try:
                    data = command.recv(zmq.NOBLOCK)
                except zmq.Again:
                    break
                try:
                    packet = json.loads(data)
                    parsed, sampled_at = unpack_command(packet, 0.3)
                    result.append((name, parsed, sampled_at, packet["_lekiwi"]["expires_at"]))
                except (ValueError, UnicodeError):
                    pass
        return result

    def flush_commands(self):
        self.external_commands()

    def send_action(self, action, *, sampled_at=None, max_age=0.3, expires_at=None):
        try:
            self.command.send_string(json.dumps(command_packet(action, sampled_at, max_age, expires_at=expires_at), allow_nan=False), zmq.NOBLOCK)
            return True
        except zmq.Again:
            return False

    def relay_observation(self, source, frames):
        if source not in self.relays:
            return False
        try:
            self.relays[source][1].send_multipart(frames, zmq.NOBLOCK)
            return True
        except zmq.Again:
            return False

    def close(self):
        for s in self.sockets:
            s.close(0)
        self.context.term()
