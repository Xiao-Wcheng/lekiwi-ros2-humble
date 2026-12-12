"""Startup safety exercised with simulated servo registers; no serial devices."""

from types import SimpleNamespace

import pytest

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus
from lerobot.robots.lekiwi import LeKiwi


ARM = ["arm_shoulder_pan", "arm_wrist_roll"]
WHEELS = ["base_left_wheel", "base_back_wheel", "base_right_wheel"]


class RegisterBank:
    is_connected = True

    def __init__(self, drop=0):
        self.position = dict.fromkeys(ARM, 2048)
        self.goals = dict.fromkeys(ARM, 100)
        self.velocities = dict.fromkeys(WHEELS, 1234)
        self.drop = drop
        self.events = []

    def disable_torque(self, motors=None, **kwargs):
        self.events.append(("torque_off", motors))

    def enable_torque(self):
        self.events.append(("torque_on", self.goals.copy(), self.velocities.copy()))

    def configure_motors(self):
        pass

    def set_operating_mode(self, *args):
        pass

    def sync_read(self, register, motors, **kwargs):
        assert kwargs.get("normalize", True) is False
        if register == "Max_Torque_Limit":
            return dict.fromkeys(motors, 1000)
        assert register == "Present_Position"
        return {motor: self.position[motor] for motor in motors}

    def read(self, register, motor, **kwargs):
        if register == "Phase":
            return 4
        assert kwargs.get("normalize") is False
        self.events.append(("read", register, motor))
        return (self.goals if register == "Goal_Position" else self.velocities)[motor]

    def write(self, register, motor, value, **kwargs):
        self.events.append(("write", register, motor, value))
        if register not in ("Goal_Position", "Goal_Velocity"):
            return
        assert kwargs.get("normalize") is False
        if register == "Goal_Position" and motor == ARM[0] and self.drop:
            self.drop -= 1
            return  # successful transport but servo retains stale goal
        (self.goals if register == "Goal_Position" else self.velocities)[motor] = value

    def sync_write(self, register, values, **kwargs):
        self.events.append(("broadcast", register))
        if register == "Goal_Position":
            # Broadcasts have no servo ack: one servo retains its old goal.
            self.goals.update({k: v for k, v in values.items() if k != ARM[0]})
        elif register == "Goal_Velocity":
            self.velocities.update(values)


def startup_robot(bank):
    robot = object.__new__(LeKiwi)
    robot.id = "synthetic"
    robot.bus = bank
    robot.arm_motors = ARM.copy()
    robot.base_motors = WHEELS.copy()
    robot.calibration = {}
    robot.cameras = {}
    robot.config = SimpleNamespace(gripper=None, disable_torque_on_disconnect=False)
    return robot


def test_startup_arm_goals_equal_raw_feedback_before_torque_enable():
    bank = RegisterBank(drop=1)
    startup_robot(bank).configure()
    torque = [event for event in bank.events if event[0] == "torque_on"]
    assert torque == [("torque_on", dict.fromkeys(ARM, 2048), dict.fromkeys(WHEELS, 0))]
    assert len([e for e in bank.events if e[:3] == ("write", "Goal_Position", ARM[0])]) == 2
    assert not any(e[:2] == ("broadcast", "Goal_Position") for e in bank.events)


def test_startup_failed_arm_hold_readback_never_enables_any_torque():
    bank = RegisterBank(drop=100)
    with pytest.raises(RuntimeError, match="Goal_Position.*arm_shoulder_pan"):
        startup_robot(bank).configure()
    assert not any(e[0] == "torque_on" for e in bank.events)
    assert len([e for e in bank.events if e[:3] == ("write", "Goal_Position", ARM[0])]) == 3


class Port:
    def __init__(self, offline=()):
        self.events = []
        self.offline = set(offline)
        self.velocities = {7: 1234, 8: 1234, 9: 1234}
        self.powered = {7: True, 8: True, 9: True}

    def write_register_with_error(self, motor_id, register, value, **kwargs):
        self.events.append(("write", motor_id, register, value))
        if motor_id in self.offline:
            raise OSError("simulated unavailable motor")
        assert register == "goal_velocity"
        self.velocities[motor_id] = value
        return 0

    def read_register_with_error(self, motor_id, register, **kwargs):
        self.events.append(("read", motor_id, register))
        if motor_id in self.offline:
            raise OSError("simulated unavailable motor")
        assert register == "goal_velocity"
        return self.velocities[motor_id], 0

    def set_torque(self, ids, enabled, **kwargs):
        self.events.append(("torque", tuple(ids), enabled))
        for motor_id in ids:
            if motor_id not in self.offline:
                self.powered[motor_id] = enabled
        return {motor_id: "offline" for motor_id in ids if motor_id in self.offline}

    def close(self):
        self.events.append(("closed",))


def real_bus_robot(offline_wheels=()):
    motors = {"arm_wrist_roll": Motor(5, "sts3215", MotorNormMode.DEGREES)}
    motors.update({name: Motor(i, "sts3215", MotorNormMode.RANGE_M100_100)
                   for i, name in enumerate(WHEELS, 7)})
    bus = SerialMotorsBus("/never-opened", motors)
    port = Port(offline_wheels)
    bus._open_bus = lambda: port

    def ping(motor_id):
        port.events.append(("ping", motor_id))
        return None if motor_id == 5 else bus._model_number("sts3215")

    bus.ping = ping
    robot = startup_robot(bus)
    robot.arm_motors = ["arm_wrist_roll"]
    return robot, port


def test_missing_arm_still_stops_all_wheels_before_handshake_closes_port():
    robot, port = real_bus_robot()
    with pytest.raises(RuntimeError, match="Missing motor IDs"):
        robot.connect(calibrate=False)
    assert port.velocities == {7: 0, 8: 0, 9: 0}
    assert port.events.index(("read", 9, "goal_velocity")) < port.events.index(("ping", 5))
    assert port.events[-1] == ("closed",)
    assert not robot.bus.is_connected


def test_one_offline_wheel_does_not_skip_other_stop_or_fallback_attempts():
    robot, port = real_bus_robot(offline_wheels=(7,))
    with pytest.raises(RuntimeError, match="Goal_Velocity.*base_left_wheel"):
        robot.connect(calibrate=False)
    assert port.velocities[8] == port.velocities[9] == 0
    assert not port.powered[8] and not port.powered[9]
    assert any(e[0] == "torque" for e in port.events)
    assert port.events[-1] == ("closed",)
    assert not robot.bus.is_connected


def test_no_camera_observation_skips_camera_read_but_returns_state():
    bank = RegisterBank()
    # Exercise the real driver path with state/velocity feedback only.
    def sync_read(register, motors, **kwargs):
        return dict.fromkeys(motors, 0.0)
    bank.sync_read = sync_read
    robot = startup_robot(bank)
    robot.gripper = None
    robot.config.num_read_retries = 0
    def forbidden():
        raise AssertionError("Camera read must not block serial control")
    robot.cameras = {"wrist": SimpleNamespace(is_connected=True, async_read=forbidden, read_latest=forbidden)}
    observation = robot.get_observation(include_cameras=False)
    assert observation["arm_shoulder_pan.pos"] == 0
    assert observation["x.vel"] == 0
    assert "wrist" not in observation


def test_zero_action_has_verified_stop_without_sending_arm_targets():
    bank = RegisterBank()
    robot = startup_robot(bank)
    robot.gripper = None
    robot.config.max_relative_target = None
    robot.send_action({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
    assert bank.velocities == dict.fromkeys(WHEELS, 0)
    assert ("read", "Goal_Velocity", WHEELS[-1]) in bank.events
    assert not any(e[:2] == ("broadcast", "Goal_Position") for e in bank.events)
    count = len(bank.events)
    robot.send_action({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
    assert len(bank.events) == count


def test_unconfirmed_stop_cannot_be_bypassed_by_nonzero_action():
    bank = RegisterBank()
    robot = startup_robot(bank)
    robot.gripper = None
    robot.config.max_relative_target = None
    write = bank.write
    def fail_left(register, motor, value, **kwargs):
        if register == "Goal_Velocity" and motor == WHEELS[0]:
            raise ConnectionError("wheel offline")
        return write(register, motor, value, **kwargs)
    bank.write = fail_left
    with pytest.raises(RuntimeError, match="Goal_Velocity"):
        robot.stop_base()
    bank.events.clear()
    with pytest.raises(RuntimeError, match="Goal_Velocity"):
        robot.send_action({"x.vel": 0.1, "y.vel": 0.0, "theta.vel": 0.0})
    assert not any(e[0] == "broadcast" for e in bank.events)


def test_camera_startup_failure_closes_previous_camera_and_motor_port():
    robot, port = real_bus_robot()
    # The normal handshake succeeds; only the second camera fails to open.
    robot.bus._handshake = lambda: None
    class Camera:
        def __init__(self, fail=False):
            self.fail = fail
            self.is_connected = False
            self.closed = False
        def connect(self):
            if self.fail:
                raise OSError("second camera unavailable")
            self.is_connected = True
        def disconnect(self):
            self.is_connected = False
            self.closed = True
    first, second = Camera(), Camera(fail=True)
    robot.cameras = {"front": first, "wrist": second}
    with pytest.raises(OSError, match="second camera"):
        robot.connect(calibrate=False)
    assert first.closed
    assert not second.is_connected
    assert not robot.bus.is_connected
    assert port.velocities == {7: 0, 8: 0, 9: 0}
    assert port.events[-1] == ("closed",)
