"""ROS graph adapter. Never imports LeRobot or opens a serial device."""

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64, String
from std_srvs.srv import SetBool, Trigger

from .core import Controller, JOINTS, POSITION_KEYS, parse_header
from .configuration import expected_cameras_from_config, validate_expected_cameras
from .freshness import source_time
from .transport import Transport
from .tasks import TaskManager


def runtime_control_defaults(config):
    """Read real-profile cadence before declaring parameters; ROS overrides still win."""
    path = Path(config).expanduser()
    cfg = json.loads(path.read_text()) if path.is_file() else {}
    result = {}
    for key, field, default in (("frequency", "control_hz", 60.0),
                                ("observation_timeout", "observation_timeout_s", 0.5)):
        value = cfg.get(field, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{field} must be finite and positive")
        result[key] = float(value)
    return result


class BridgeNode(Node):
    def __init__(self, **kwargs):
        super().__init__("lekiwi_bridge", **kwargs)
        # Resolve launch/CLI overrides before deriving dependent camera defaults.
        task_config = self.declare_parameter(
            "task_config", "/home/liushuo/Lekiwi/ros2_ws/config/runtime.json"
        ).value
        # Humble infers [] as BYTE_ARRAY. Permit empty/nonempty overrides only
        # for this parameter, then enforce its actual string-array contract.
        self.expected_cameras = validate_expected_cameras(
            self.declare_parameter(
                "expected_cameras",
                expected_cameras_from_config(task_config),
                descriptor=ParameterDescriptor(dynamic_typing=True),
            ).value
        )
        runtime_defaults = runtime_control_defaults(task_config)
        defaults = dict(
            host="127.0.0.1",
            command_port=5555,
            observation_port=5556,
            record_command_port=5565,
            record_observation_port=5566,
            policy_command_port=5575,
            policy_observation_port=5576,
            teleop_command_port=5585,
            teleop_observation_port=5586,
            frequency=runtime_defaults["frequency"],
            command_timeout=0.3,
            observation_timeout=runtime_defaults["observation_timeout"],
            max_linear=0.3,
            max_angular_deg=90.0,
            allow_tasks=False,
            task_python="/home/liushuo/miniconda3/envs/lerobot/bin/python",
            task_runner="/home/liushuo/Lekiwi/ros2_ws/runtime/task_runner.py",
            task_log_dir="/home/liushuo/Lekiwi/logs/tasks",
        )
        values = {"task_config": task_config}
        values.update({k: self.declare_parameter(k, v).value for k, v in defaults.items()})
        self.controller = Controller(
            **{
                k: values[k]
                for k in ("command_timeout", "observation_timeout", "max_linear", "max_angular_deg")
            }
        )
        if values["frequency"] <= 0 or not math.isfinite(values["frequency"]):
            raise ValueError("frequency must be finite and positive")
        self.transport = Transport(
            **{
                k: values[k]
                for k in (
                    "host",
                    "command_port",
                    "observation_port",
                    "record_command_port",
                    "record_observation_port",
                    "policy_command_port",
                    "policy_observation_port",
                    "teleop_command_port",
                    "teleop_observation_port",
                )
            }
        )
        self.tasks = TaskManager(
            values["task_python"],
            values["task_runner"],
            values["task_config"],
            values["task_log_dir"],
            (values["record_command_port"], values["record_observation_port"]),
            (values["teleop_command_port"], values["teleop_observation_port"]),
            (values["policy_command_port"], values["policy_observation_port"]),
        )
        self.task_config, self.allow_tasks = values["task_config"], values["allow_tasks"]
        self.joint_pub = self.create_publisher(JointState, "/joint_states", 10)
        self.gripper_pub = self.create_publisher(Float64, "/lekiwi/gripper/state", 10)
        self.velocity_pub = self.create_publisher(TwistStamped, "/lekiwi/base_velocity", 10)
        self.status_pub = self.create_publisher(String, "/lekiwi/status", 10)
        self.image_pubs = {
            name: self.create_publisher(Image, f"/camera/{name}/image_raw", qos_profile_sensor_data)
            for name in ("front", "wrist")
        }
        self.create_subscription(
            Twist,
            "/cmd_vel",
            lambda m: self._command(
                self.controller.twist, m.linear.x, m.linear.y, m.angular.z, time.monotonic()
            ),
            10,
        )
        self.create_subscription(
            JointState,
            "/arm/joint_commands",
            lambda m: self._command(self.controller.arm, m.name, m.position, time.monotonic()),
            10,
        )
        self.create_subscription(
            Float64,
            "/lekiwi/gripper/command",
            lambda m: self._command(self.controller.gripper, m.data, time.monotonic()),
            10,
        )
        self.create_service(SetBool, "/lekiwi/estop", self._estop)
        for mode, label in [("record", "recording"), ("teleop", "teleop"), ("policy", "policy")]:
            self.create_service(
                Trigger, "/lekiwi/start_" + label, lambda req, res, name=mode: self._start_task(name, res)
            )
            self.create_service(
                Trigger, "/lekiwi/stop_" + label, lambda req, res, name=mode: self._stop_task(name, res)
            )
        for mode in ("ros", "record", "teleop", "policy"):
            self.create_service(
                Trigger, "/lekiwi/use_" + mode, lambda req, res, name=mode: self._select(name, res)
            )
        self.timer = self.create_timer(1.0 / values["frequency"], self._tick)
        self.status_timer = self.create_timer(1.0, self._status)
        self.closed = False
        self.get_logger().info("Bridge ready; waiting for fresh host observations and explicit commands.")

    def _command(self, method, *args):
        try:
            method(*args)
        except ValueError as exc:
            self.get_logger().warning(str(exc), throttle_duration_sec=2.0)

    def _select(self, mode, response):
        try:
            if self.tasks is not None:
                self.tasks.stop()
            self.transport.flush_commands()
            self.controller.select(mode, time.monotonic())
            response.success, response.message = True, "Control mode: " + mode
        except ValueError as exc:
            response.success, response.message = False, str(exc)
        return response

    def _estop(self, request, response):
        if self.tasks is not None:
            self.tasks.stop()
        self.transport.flush_commands()
        self.controller.estop(request.data, time.monotonic())
        response.success = True
        response.message = (
            "Emergency stop latched" if request.data else "Released; ROS mode, waiting for new commands"
        )
        return response

    def _start_task(self, mode, response):
        try:
            if not self.allow_tasks:
                raise ValueError(
                    "Task execution is disabled; enable allow_tasks only after configuring real hardware/model"
                )
            now = time.monotonic()
            if (
                self.controller.stopped
                or now - self.controller.observed_at > self.controller.observation_timeout
            ):
                raise ValueError("Release emergency stop and establish a fresh host connection first")
            self.tasks.start(mode)
            self.transport.flush_commands()
            self.controller.select(mode, now)
            response.success, response.message = (
                True,
                "Task process started; monitor /lekiwi/status and " + str(self.tasks.log_path),
            )
        except ValueError as exc:
            response.success, response.message = False, str(exc)
        return response

    def _stop_task(self, mode, response):
        if self.controller.mode != mode:
            response.success, response.message = False, "Requested task is not the active control source"
            return response
        return self._select("ros", response)

    def _publish_observation(self, state, images):
        stamp = self.get_clock().now().to_msg()
        msg = JointState()
        msg.header.stamp = stamp
        msg.name = list(JOINTS)
        msg.position = [math.radians(state[key]) for key in POSITION_KEYS[:5]]
        self.joint_pub.publish(msg)
        grip = Float64()
        grip.data = state["arm_gripper.pos"]
        self.gripper_pub.publish(grip)
        velocity = TwistStamped()
        velocity.header.stamp = stamp
        velocity.header.frame_id = "base_link"
        velocity.twist.linear.x, velocity.twist.linear.y = state["x.vel"], state["y.vel"]
        velocity.twist.angular.z = math.radians(state["theta.vel"])
        self.velocity_pub.publish(velocity)
        for name, image in images.items():
            msg = Image()
            msg.header.stamp = stamp
            msg.header.frame_id = name + "_camera_optical_frame"
            msg.height, msg.width = image.shape[:2]
            # Upstream host JPEG-encodes RGB arrays with OpenCV; imdecode restores those RGB array values.
            # Match the official LeKiwiClient exactly; do not apply another channel swap.
            msg.encoding, msg.is_bigendian, msg.step = "rgb8", False, image.shape[1] * 3
            msg.data = image.tobytes()
            self.image_pubs[name].publish(msg)

    def _tick(self):
        now = time.monotonic()
        observation_to_publish = None
        # Retire task ownership before a reconnect packet or queued worker commands.
        if (self.controller.mode != "ros" and not self.controller.stopped
                and now - self.controller.observed_at > self.controller.observation_timeout):
            self.get_logger().warning("Host observation stream timed out; task stopped; restart explicitly")
            self._select("ros", Trigger.Response())
        frames = self.transport.receive_observation()
        if frames:
            try:
                if len(frames[0]) > 16384:
                    raise ValueError("Observation header too large")
                sampled_at = source_time(json.loads(frames[0]), self.controller.observation_timeout)
                state, names = parse_header(frames)
                if set(names) != self.expected_cameras:
                    raise ValueError("Host camera list differs from expected_cameras")
                jpegs = dict(zip(names, frames[1:]))
                if any(not jpeg or len(jpeg) > 8_000_000 for jpeg in jpegs.values()):
                    raise ValueError("Invalid JPEG size")
                self.controller.observe(state, sampled_at)
                observation_to_publish = state, jpegs
                self.transport.relay_observation(self.controller.mode, frames)
            except (ValueError, cv2.error) as exc:
                self.get_logger().warning("Rejected observation: " + str(exc), throttle_duration_sec=2.0)
        for source, command, sampled_at, expires_at in self.transport.external_commands():
            now = time.monotonic()
            self.controller.external(source, command, now, sampled_at=sampled_at, expires_at=expires_at)
        if self.tasks is not None:
            retired_mode = self.tasks.mode
            if self.tasks.finished() and self.controller.mode == retired_mode and not self.controller.stopped:
                self.transport.flush_commands()
                self.controller.select("ros", now)
        now = time.monotonic()
        action = self.controller.action(now)
        if action is not None:
            moving_base = any(action.get(key, 0.0) != 0.0 for key in ("x.vel", "y.vel", "theta.vel"))
            # Stationary-base arm targets still belong to the producer's lease.
            # A measured parking hold (commanded_at=-inf) may receive a new stamp.
            forwarding_target = self.controller.mode != "ros" and math.isfinite(self.controller.commanded_at)
            preserve_lease = moving_base or forwarding_target
            self.transport.send_action(
                action, sampled_at=self.controller.commanded_at if preserve_lease else None,
                max_age=self.controller.command_timeout,
                expires_at=self.controller.command_expires_at if preserve_lease else None,
            )
        # Send control before expensive raw image decoding/publication.
        if observation_to_publish is not None:
            state, jpegs = observation_to_publish
            images = {}
            for name, jpeg in jpegs.items():
                if not self.image_pubs[name].get_subscription_count():
                    continue
                try:
                    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if image is None or max(image.shape[:2]) > 4096:
                        raise ValueError("Invalid JPEG image")
                    images[name] = image
                except (ValueError, cv2.error) as exc:
                    self.get_logger().warning("Rejected raw image: " + str(exc), throttle_duration_sec=2.0)
            self._publish_observation(state, images)

    def _status(self):
        msg = String()
        age = time.monotonic() - self.controller.observed_at
        msg.data = json.dumps(
            dict(
                mode=self.controller.mode,
                estop=self.controller.stopped,
                host_age_s=round(age, 3) if math.isfinite(age) else None,
                host_connected=age <= self.controller.observation_timeout,
                task=self.tasks.status() if self.tasks else None,
            )
        )
        self.status_pub.publish(msg)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.timer.cancel()
        self.status_timer.cancel()
        if self.tasks is not None:
            self.tasks.stop()
        self.controller.estop(True, time.monotonic())
        action = self.controller.action(time.monotonic())
        if action is not None:
            self.transport.send_action(action)
        self.transport.close()
        if self.tasks is not None:
            self.tasks.close()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = BridgeNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
