"""Real ROS graph plus synthetic ZeroMQ host; no serial device is opened."""

import json
import math
import socket
import threading
import time
from queue import Queue

import pytest

rclpy = pytest.importorskip("rclpy", reason="Real ROS integration requires rclpy")

import cv2
import numpy as np
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64
from std_srvs.srv import SetBool
import zmq

from lekiwi_ros2_bridge.bridge_node import BridgeNode
from lekiwi_ros2_bridge.freshness import stamp, command_packet, unpack_command
from lekiwi_ros2_bridge.core import POSITION_KEYS


PORT_PARAMETERS = [
    "command_port",
    "observation_port",
    "record_command_port",
    "record_observation_port",
    "policy_command_port",
    "policy_observation_port",
    "teleop_command_port",
    "teleop_observation_port",
]


def free_ports():
    sockets = [socket.socket() for _ in PORT_PARAMETERS]
    try:
        for s in sockets:
            s.bind(("127.0.0.1", 0))
        return [s.getsockname()[1] for s in sockets]
    finally:
        for s in sockets:
            s.close()


@pytest.mark.parametrize("wrist_camera, expected_override, expected", [
    ("/dev/wrist", None, {"wrist"}),
    ("/dev/wrist", ["front", "wrist"], {"front", "wrist"}),
    ("/dev/wrist", [], set()),
    ("", ["wrist"], {"wrist"}),
    ("", None, set()),
])
def test_camera_parameters_follow_effective_task_config_and_explicit_override(
    tmp_path, wrist_camera, expected_override, expected,
):
    config_path = tmp_path / "wrist-only.json"
    config_path.write_text(json.dumps({"front_camera": "", "wrist_camera": wrist_camera}))
    parameters = [Parameter(n, value=v) for n, v in zip(PORT_PARAMETERS, free_ports())]
    parameters.append(Parameter("task_config", value=str(config_path)))
    if expected_override is not None:
        parameters.append(Parameter("expected_cameras", Parameter.Type.STRING_ARRAY, expected_override))
    rclpy.init()
    bridge = None
    try:
        bridge = BridgeNode(parameter_overrides=parameters)
        assert bridge.task_config == str(config_path)
        assert bridge.expected_cameras == expected
    finally:
        if bridge is not None:
            bridge.close()
            bridge.destroy_node()
        rclpy.shutdown()


def test_ros_commands_images_timeout_and_estop():
    ports = free_ports()
    stop = threading.Event()
    received = Queue()
    ready = threading.Event()

    def host():
        ctx = zmq.Context()
        command, obs = ctx.socket(zmq.PULL), ctx.socket(zmq.PUSH)
        command.bind(f"tcp://127.0.0.1:{ports[0]}")
        obs.bind(f"tcp://127.0.0.1:{ports[1]}")
        obs.setsockopt(zmq.SNDHWM, 2)
        state = dict(zip(POSITION_KEYS, [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]))
        state.update({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        rgb[:, :, 0] = 255
        jpeg = cv2.imencode(".jpg", rgb)[1].tobytes()
        ready.set()
        try:
            while not stop.is_set():
                while command.poll(0):
                    action, _ = unpack_command(command.recv_json(), .5)
                    received.put(action)
                    state.update(action)
                try:
                    obs.send_multipart(
                        [json.dumps(state | {"_cams": ["front", "wrist"], "_lekiwi": stamp()}).encode(), jpeg, jpeg], zmq.NOBLOCK
                    )
                except zmq.Again:
                    pass
                stop.wait(0.015)
        finally:
            command.close(0)
            obs.close(0)
            ctx.term()

    thread = threading.Thread(target=host)
    thread.start()
    assert ready.wait(2.0)
    rclpy.init()
    bridge = BridgeNode(
        parameter_overrides=[
            Parameter(n, value=v)
            for n, v in zip(
                PORT_PARAMETERS,
                ports,
            )
        ] + [Parameter("expected_cameras", value=["front", "wrist"])]
    )
    probe = Node("lekiwi_integration_probe")
    executor = SingleThreadedExecutor()
    executor.add_node(bridge)
    executor.add_node(probe)
    images, joints, gripper = [], [], []
    probe.create_subscription(Image, "/camera/front/image_raw", images.append, qos_profile_sensor_data)
    probe.create_subscription(JointState, "/joint_states", joints.append, 10)
    probe.create_subscription(Float64, "/lekiwi/gripper/state", gripper.append, 10)
    twist_pub = probe.create_publisher(Twist, "/cmd_vel", 10)
    arm_pub = probe.create_publisher(JointState, "/arm/joint_commands", 10)

    def until(predicate, timeout=4.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
            if predicate():
                return
        pytest.fail("Timed out waiting for ROS result")

    def latest():
        items = []
        while not received.empty():
            items.append(received.get())
        return items

    try:
        until(lambda: len(images) > 2 and joints and gripper)
        assert received.empty(), "Connecting must not send actuator commands"
        assert images[-1].encoding == "rgb8"
        assert images[-1].data[0] > 200 and images[-1].data[2] < 30
        assert joints[-1].position[0] == pytest.approx(math.radians(10.0))
        assert len(joints[-1].name) == 5 and gripper[-1].data == 60.0
        twist = Twist()
        twist.linear.x = 0.12
        twist.angular.z = math.pi / 2
        twist_pub.publish(twist)
        actions = []
        until(lambda: actions.extend(latest()) or any(a["x.vel"] == 0.12 for a in actions))
        assert next(a for a in actions if a["x.vel"] == 0.12)["theta.vel"] == pytest.approx(90.0)
        targets = JointState()
        targets.name = ["shoulder_pan"]
        targets.position = [math.pi / 2]
        arm_pub.publish(targets)
        until(lambda: joints[-1].position[0] == pytest.approx(math.pi / 2))
        until(lambda: bridge.controller.action(time.monotonic())["x.vel"] == 0.0)
        client = probe.create_client(SetBool, "/lekiwi/estop")
        assert client.wait_for_service(2.0)
        req = SetBool.Request()
        req.data = True
        future = client.call_async(req)
        until(future.done)
        assert future.result().success
        twist_pub.publish(twist)
        until(lambda: bridge.controller.stopped)
        assert bridge.controller.action(time.monotonic())["x.vel"] == 0.0
        # A retired recording process may finish encoding after ROS has regained control.
        # Its exit must not cancel the new ROS command.
        from unittest.mock import patch

        bridge.controller.estop(False, time.monotonic())
        bridge.controller.twist(0.1, 0.0, 0.0, time.monotonic())
        with (
            patch.object(bridge.tasks, "mode", "record"),
            patch.object(bridge.tasks, "finished", return_value=True),
        ):
            bridge._tick()
        assert bridge.controller.action(time.monotonic())["x.vel"] == 0.1
    finally:
        bridge.close()
        executor.remove_node(bridge)
        executor.remove_node(probe)
        bridge.destroy_node()
        probe.destroy_node()
        executor.shutdown()
        rclpy.shutdown()
        stop.set()
        thread.join(timeout=3.0)
