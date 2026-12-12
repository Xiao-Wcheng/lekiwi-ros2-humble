"""Exercise the host and the native motor bus through an in-memory register wire."""

import json
from types import SimpleNamespace

import pytest

from lerobot.motors import MotorCalibration
from lerobot.robots.lekiwi import LeKiwi, lekiwi_host
from lerobot.robots.lekiwi.config_lekiwi import LeKiwiConfig
from lerobot.robots.lekiwi.freshness import command_packet


class RegisterWire:
    def __init__(self, motors, now):
        self.now = now
        self.registers = {(motor.id, "present_position"): 2000 for motor in motors}
        self.events = []
        self.fail_read = set()
        self.fail_ack = set()
        self.ignore_write = set()
        self.partial_arm_write = False

    def write_register_with_error(self, motor, register, value, **kwargs):
        self.events.append((self.now(), "write", motor, register, value))
        if (motor, register) in self.fail_ack:
            raise OSError("Missing write acknowledgement")
        if (motor, register) not in self.ignore_write:
            self.registers[motor, register] = value
        return 0

    def read_register_with_error(self, motor, register, **kwargs):
        self.events.append((self.now(), "read", motor, register, None))
        if (motor, register) in self.fail_read:
            raise OSError("Missing register feedback")
        return self.registers.get((motor, register), 0), 0

    def sync_write_register(self, ids, register, values, **kwargs):
        for motor, value in zip(ids, values, strict=True):
            self.events.append((self.now(), "broadcast", motor, register, value))
            self.registers[motor, register] = value
            if self.partial_arm_write and register == "goal_position":
                self.partial_arm_write = False
                raise OSError("Broadcast interrupted after the first joint")

    def sync_read_register_with_error(self, ids, register, **kwargs):
        return [self.read_register_with_error(motor, register) for motor in ids]

    def writes(self, register, *, kind="write"):
        return [(when, motor, value) for when, mode, motor, name, value in self.events
                if mode == kind and name == register]


@pytest.fixture
def setup_watchdog(monkeypatch, tmp_path):
    clock = [100.0]
    monkeypatch.setattr(lekiwi_host.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(lekiwi_host.time, "sleep", lambda delay: clock.__setitem__(0, clock[0] + delay))

    def setup(**config):
        robot = LeKiwi(LeKiwiConfig(
            id="watchdog-test", calibration_dir=tmp_path, port="IN_MEMORY_ONLY",
            cameras={}, num_read_retries=0, **config,
        ))
        robot.calibration.update({
            name: MotorCalibration(motor.id, 0, 0, 1000, 3000)
            for name, motor in robot.bus.motors.items()
        })
        robot.bus.calibration.update(robot.calibration)
        wire = RegisterWire(robot.bus.motors.values(), lambda: clock[0])
        robot.bus._bus = wire
        # The host starts with a configured speed and verified wheel stop.
        robot.goal_speed = 0.0
        robot._base_stop_confirmed = True
        base = {"x.vel": 0.2, "y.vel": 0.0, "theta.vel": 0.0}
        arm = dict.fromkeys((name + ".pos" for name in robot.arm_motors), 80.0)
        return robot, wire, base, arm

    def run(robot, schedule, *, until, on_cycle=lambda elapsed: None):
        pending = iter(schedule)
        event = next(pending, None)

        def receive(flags):
            nonlocal event
            elapsed = clock[0] - 100.0
            on_cycle(elapsed)
            if event is not None and elapsed >= event[0]:
                data = event[1]
                event = next(pending, None)
                return data if isinstance(data, str) else json.dumps(command_packet(data))
            raise lekiwi_host.zmq.Again()

        host = SimpleNamespace(
            zmq_cmd_socket=SimpleNamespace(recv_string=receive), connection_time_s=until,
            max_loop_freq_hz=60, watchdog_timeout_ms=500,
        )
        observed = []
        encoder = SimpleNamespace(submit=observed.append, take=lambda: None)
        lekiwi_host.run_host_loop(robot, host, encoder)
        return observed

    return setup, run


@pytest.mark.parametrize("trigger", ["expiry", "invalid-packet", "nonfinite-target", "partial-broadcast"])
def test_host_retires_accepted_arm_and_base_goals_and_latches_the_hold(setup_watchdog, trigger):
    setup, run = setup_watchdog
    robot, wire, base, arm = setup()
    schedule = [(0, base | arm)]
    if trigger == "invalid-packet":
        schedule.append((0.12, "{"))
    if trigger == "nonfinite-target":
        schedule.append((0.12, base | arm | {"arm_wrist_roll.pos": float("nan")}))

    if trigger == "partial-broadcast":
        schedule.append((0.12, base | dict.fromkeys(arm, -80.0)))

    stop_at = 0.3 if trigger == "expiry" else 0.12

    def change_feedback(elapsed):
        if trigger == "partial-broadcast" and 0.12 <= elapsed < 0.14:
            wire.partial_arm_write = True
        if elapsed > stop_at:
            wire.registers[2, "present_position"] = 2050
        if elapsed >= 0.4:
            wire.registers[2, "present_position"] = 2075

    run(robot, schedule, until=0.92, on_cycle=change_feedback)

    broadcasts = wire.writes("goal_position", kind="broadcast")
    assert broadcasts[1] == (100.0, 2, 2910)
    assert len(broadcasts) == (7 if trigger == "partial-broadcast" else 6)
    holds = wire.writes("goal_position")
    assert [(motor, value) for _, motor, value in holds] == [
        (1, 2000), (2, 2050), (3, 2000), (4, 2000), (5, 2000), (6, 2000),
    ]
    assert 100.0 + stop_at <= holds[0][0] < 100.04 + stop_at
    assert wire.registers[2, "goal_position"] == 2050
    assert all(wire.registers[motor, "goal_velocity"] == 0 for motor in range(7, 10))
    assert not wire.writes("torque_enable")


@pytest.mark.parametrize(
    "failure, address", [
        ("fail_read", (2, "present_position")),
        ("fail_ack", (2, "goal_position")),
        ("ignore_write", (2, "goal_position")),
        ("fail_ack", (7, "goal_velocity")),
    ],
)
def test_host_blocks_commands_until_wheel_and_arm_stop_are_confirmed(
    setup_watchdog, caplog, failure, address,
):
    setup, run = setup_watchdog
    robot, wire, base, arm = setup()
    faults = getattr(wire, failure)
    next_arm = dict.fromkeys(arm, 45.0) | {"arm_gripper.pos": 60.0}

    def lose_feedback(elapsed):
        if 0.3 < elapsed < 0.52:
            faults.add(address)
        else:
            faults.discard(address)
        if elapsed > 0.42:
            wire.registers[1, "present_position"] = 2080
            wire.registers[2, "present_position"] = 2090

    states = run(
        robot, [(0, base | arm), (0.40, base | arm), (0.68, base | next_arm)],
        until=0.8, on_cycle=lose_feedback,
    )

    moving_arm = wire.writes("goal_position", kind="broadcast")
    assert len(moving_arm) == 12
    assert all(when >= 100.68 for when, *_ in moving_arm[6:])
    assert wire.registers[2, "goal_position"] == 2511
    holds = wire.writes("goal_position")
    assert [value for _, motor, value in holds if motor == 1] == [2000]
    assert [value for _, motor, value in holds if motor == 6] == [2000]
    expected = 2090 if address[0] == 2 else 2000
    assert [value for _, motor, value in holds if motor == 2][-1] == expected
    sampled_times = [state["_lekiwi"]["sampled_at"] for state in states]
    assert not any(100.33 < when < 100.54 for when in sampled_times)
    assert sampled_times[-1] > 100.68
    assert "unconfirmed" in caplog.text
    assert not wire.writes("torque_enable")


def test_base_only_commands_do_not_renew_or_replace_an_arm_hold(setup_watchdog):
    setup, run = setup_watchdog
    robot, wire, base, arm = setup()

    def change_feedback(elapsed):
        if elapsed > 0.4:
            wire.registers[2, "present_position"] = 2080

    run(robot, [(0, base | arm), (0.15, base), (0.29, base), (0.4, base), (0.6, base)],
        until=0.72, on_cycle=change_feedback)

    assert [(motor, value) for _, motor, value in wire.writes("goal_position")] == [
        (motor, 2000) for motor in range(1, 7)
    ]
    assert wire.registers[2, "goal_position"] == 2000
    assert any(when >= 100.6 for when, *_ in wire.writes("goal_velocity", kind="broadcast"))


def test_fresh_nine_field_control_has_no_extra_serial_confirmation(setup_watchdog):
    setup, run = setup_watchdog
    robot, wire, base, arm = setup()
    states = run(robot, [(0, base | arm), (0.05, base | arm), (0.1, base | arm)], until=0.15)

    assert len(wire.writes("goal_position", kind="broadcast")) == 3 * 6
    assert len(wire.writes("goal_velocity", kind="broadcast")) == 3 * 3
    assert len([event for event in wire.events if event[1] == "read"]) == len(states) * 9
    assert not [event for event in wire.events if event[1] == "write"]
    assert wire.registers[2, "goal_position"] == 2910
