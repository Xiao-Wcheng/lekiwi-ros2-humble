#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import logging
import math
import time
from dataclasses import dataclass, field
from threading import Event, Lock, Thread

import cv2
import draccus
import zmq

from .config_lekiwi import LeKiwiConfig, LeKiwiHostConfig
from .lekiwi import LeKiwi
from .freshness import stamp, source_time, unpack_command


@dataclass
class LeKiwiServerConfig:
    """Configuration for the LeKiwi host script."""

    robot: LeKiwiConfig = field(default_factory=LeKiwiConfig)
    host: LeKiwiHostConfig = field(default_factory=LeKiwiHostConfig)
    allow_calibration_prompt: bool = True


class LeKiwiHost:
    def __init__(self, config: LeKiwiHostConfig):
        self.zmq_context = zmq.Context()
        self.zmq_cmd_socket = self.zmq_context.socket(zmq.PULL)
        self.zmq_cmd_socket.setsockopt(zmq.CONFLATE, 1)
        self.zmq_cmd_socket.setsockopt(zmq.LINGER, 0)
        self.zmq_cmd_socket.bind(f"tcp://*:{config.port_zmq_cmd}")

        self.zmq_observation_socket = self.zmq_context.socket(zmq.PUSH)
        # CONFLATE does not support multipart messages; a 2-deep send queue keeps
        # near-latest-only semantics and sheds stale observations during stalls.
        self.zmq_observation_socket.setsockopt(zmq.SNDHWM, 2)
        self.zmq_observation_socket.setsockopt(zmq.LINGER, 0)
        self.zmq_observation_socket.bind(f"tcp://*:{config.port_zmq_observations}")

        self.connection_time_s = config.connection_time_s
        self.watchdog_timeout_ms = config.watchdog_timeout_ms
        self.max_loop_freq_hz = config.max_loop_freq_hz
        self.observation_hz = config.observation_hz

    def disconnect(self):
        self.zmq_observation_socket.close()
        self.zmq_cmd_socket.close()
        self.zmq_context.term()


class ObservationEncoder:
    """One pending snapshot and one result; never accesses motors or ZeroMQ.

    OpenCVCamera.read_latest() peeks a locked frame reference; the capture thread
    replaces that array rather than mutating it. Only this worker JPEG-encodes.
    """

    def __init__(self, cameras, frequency):
        if not math.isfinite(frequency) or frequency <= 0:
            raise ValueError("observation_hz must be finite and positive")
        self.cameras, self.interval = cameras, 1.0 / frequency
        self.lock, self.pending_event, self.stopped = Lock(), Event(), Event()
        self.pending = self.result = None
        self.thread = Thread(target=self._run, name="lekiwi-jpeg", daemon=True)
        self.thread.start()

    def submit(self, state):
        with self.lock:
            snapshot = dict(state)
            # The serial owner stamps before its read; submit must never renew it.
            sampled_at = source_time(snapshot, 0.5)
            self.pending = (sampled_at, snapshot)
            self.pending_event.set()

    def take(self):
        with self.lock:
            result, self.result = self.result, None
        if result is None or time.monotonic() - result[0] > 0.5:
            return None
        return result[1]

    def _run(self):
        next_frame, last_error = 0.0, float("-inf")
        while not self.stopped.is_set():
            if self.stopped.wait(max(0, next_frame - time.monotonic())):
                break
            if not self.pending_event.wait(0.1):
                continue
            if self.stopped.is_set():
                break
            with self.lock:
                snapshot, self.pending = self.pending, None
                self.pending_event.clear()
            if snapshot is None:
                continue
            next_frame = time.monotonic() + self.interval
            captured_at, state = snapshot
            try:
                frames = []
                for camera in self.cameras.values():
                    image, image_at = camera.read_latest_with_timestamp()
                    captured_at = min(captured_at, image_at)
                    ok, jpeg = cv2.imencode(
                        ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 90]
                    )
                    if not ok:
                        raise RuntimeError("JPEG encoding failed")
                    frames.append(bytes(jpeg))
                state["_lekiwi"] = stamp(captured_at)
                packet = [json.dumps({"_cams": list(self.cameras), **state}).encode()] + frames
                with self.lock:
                    self.result = (captured_at, packet)
            except Exception:
                # No camera frame is safer than fabricating an image. The bridge's
                # observation watchdog stops commands; serial gripper protection continues.
                if time.monotonic() - last_error >= 1.0:
                    logging.exception("Camera observation skipped")
                    last_error = time.monotonic()

    def close(self):
        self.stopped.set()
        self.pending_event.set()
        self.thread.join(timeout=2.0)
        if self.thread.is_alive():
            logging.warning("JPEG worker did not exit within 2 s")


def run_host_loop(robot, host, encoder):
    """The calling thread exclusively owns all motor calls and ZeroMQ sockets."""
    if not math.isfinite(host.max_loop_freq_hz) or host.max_loop_freq_hz <= 0:
        raise ValueError("max_loop_freq_hz must be finite and positive")
    interval = 1.0 / host.max_loop_freq_hz
    start = report_at = time.monotonic()
    timeout = host.watchdog_timeout_ms / 1000
    command_deadline = start + timeout
    arm_deadlines: dict[str, float] = {}
    watchdog_active = stop_unconfirmed = False
    next_stop_at = float("inf")
    stop_interval = 0.25
    cycles = overruns = observations = dropped = 0
    work_total = work_worst = 0.0
    while time.monotonic() - start < host.connection_time_s:
        loop_start = time.monotonic()
        try:
            try:
                message = host.zmq_cmd_socket.recv_string(zmq.NOBLOCK)
            except zmq.Again:
                message = None

            # A new base-only message cannot extend a retained arm goal.
            deadline = min(command_deadline, min(arm_deadlines.values(), default=float("inf")))
            if not watchdog_active and time.monotonic() > deadline:
                logging.warning("Command watchdog expired; stopping wheels and holding the arm")
                watchdog_active = stop_unconfirmed = True
                next_stop_at = 0.0

            # Drain messages during recovery. Only a later fresh command can
            # resume motion after both the wheel stop and arm hold are verified.
            if message is not None and not stop_unconfirmed:
                packet = json.loads(message)
                data, sampled_at = unpack_command(packet, timeout)
                if any(type(value) not in (int, float) or not math.isfinite(value) for value in data.values()):
                    raise ValueError("LeKiwi command values must be finite numbers")
                applied = robot.send_action(data)
                command_deadline = min(sampled_at + timeout, packet["_lekiwi"]["expires_at"])
                for key in applied or ():
                    if key.endswith(".pos"):
                        arm_deadlines[key] = command_deadline
                watchdog_active = False
        except Exception as exc:
            logging.error("Command rejected or motion write failed: %s", exc)
            if not stop_unconfirmed:
                next_stop_at = 0.0
            watchdog_active = stop_unconfirmed = True
        if watchdog_active and time.monotonic() >= next_stop_at:
            try:
                robot.stop_motion()
            except Exception:
                stop_unconfirmed = True
                logging.exception("Motion stop unconfirmed; suppressing commands and retrying")
            else:
                stop_unconfirmed = False
                arm_deadlines.clear()
            next_stop_at = time.monotonic() + stop_interval

        # A joint that failed to answer during stop may also prevent a complete
        # observation. Leave the last observation to expire and keep retrying.
        if not stop_unconfirmed:
            # Timestamp before the serial read: a slow read cannot mint fresh state.
            sampled_at = time.monotonic()
            state = robot.get_observation(include_cameras=False)
            state["_lekiwi"] = stamp(sampled_at)
            encoder.submit(state)
            frames = encoder.take()
            if frames is not None:
                observations += 1
                try:
                    host.zmq_observation_socket.send_multipart(frames, flags=zmq.NOBLOCK)
                except zmq.Again:
                    dropped += 1
        elapsed = time.monotonic() - loop_start
        cycles += 1
        work_total += elapsed
        work_worst = max(work_worst, elapsed)
        overruns += elapsed > interval
        time.sleep(max(interval - elapsed, 0))
        now = time.monotonic()
        if now - report_at >= 5.0:
            logging.info(
                "Host cadence: %.1f/%.1f Hz, work mean %.1f ms worst %.1f ms, "
                "%d/%d over budget; observations %d, dropped %d",
                cycles / (now - report_at), host.max_loop_freq_hz, work_total / cycles * 1000,
                work_worst * 1000, overruns, cycles, observations, dropped,
            )
            cycles = overruns = observations = dropped = 0
            work_total = work_worst = 0.0
            report_at = now


@draccus.wrap()
def main(cfg: LeKiwiServerConfig) -> None:
    logging.info("Configuring LeKiwi")
    robot = LeKiwi(cfg.robot)
    host = encoder = None
    try:
        logging.info("Connecting LeKiwi")
        robot.connect(allow_calibration_prompt=cfg.allow_calibration_prompt)
        host = LeKiwiHost(cfg.host)
        encoder = ObservationEncoder(robot.cameras, cfg.host.observation_hz)
        logging.info("Waiting for commands; serial target %.1f Hz, observations %.1f Hz",
                     host.max_loop_freq_hz, cfg.host.observation_hz)
        run_host_loop(robot, host, encoder)
        print("Cycle time reached.")
    except KeyboardInterrupt:
        print("Keyboard interrupt received. Exiting...")
    finally:
        logging.info("Shutting down LeKiwi Host.")
        # Motor shutdown precedes any wait for a slow JPEG worker. Only this
        # thread owns the bus, including when connect failed partway through.
        try:
            if robot.bus.is_connected:
                if encoder is None:
                    robot.stop_base()
                else:
                    robot.stop_motion()
        except Exception:
            logging.exception("Motion stop failed during shutdown; continuing resource cleanup")
            try:
                if robot.base_motors and getattr(robot, "_base_stop_failed", True):
                    robot.bus.disable_torque(robot.base_motors, num_retry=2)
            except Exception:
                logging.exception("Wheel torque release also failed during shutdown")
        finally:
            try:
                if encoder is not None:
                    encoder.close()
            finally:
                try:
                    robot.disconnect()
                finally:
                    if host is not None:
                        host.disconnect()
    logging.info("Finished LeKiwi cleanly")


if __name__ == "__main__":
    main()
