"""Single-owner LeKiwi teleoperation with independent control and dataset rates."""

import math
import time

from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.cycle_timer import CycleTimer
from lerobot.utils.errors import DeviceNotConnectedError
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features

EPSILON = 1e-9


ARM_DATASET_KEYS = tuple(
    f"arm_{joint}.pos" for joint in
    ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
)


def validate_arm_dataset_features(features):
    """Record the SO101 arm only; mobile-base velocities stay outside ACT data."""
    for key in (ACTION, f"{OBS_STR}.state"):
        feature = features.get(key, {})
        if tuple(feature.get("shape", ())) != (6,) or tuple(feature.get("names") or ()) != ARM_DATASET_KEYS:
            raise ValueError(
                "Recording requires the six SO101 arm joints in observation.state and action; "
                "base velocities are excluded. Existing 9-dimensional datasets are not converted automatically."
            )


def arm_dataset_features(robot, camera_names):
    """Build a six-joint training schema without changing the physical robot."""
    try:
        action = {key: robot.action_features[key] for key in ARM_DATASET_KEYS}
        observation = {key: robot.observation_features[key] for key in ARM_DATASET_KEYS}
        observation.update({name: robot.observation_features[name] for name in camera_names})
    except KeyError as error:
        raise ValueError(f"Recording requires six arm joints and all configured camera features: missing {error}") from error
    features = hw_to_dataset_features(action, ACTION)
    features.update(hw_to_dataset_features(observation, OBS_STR))
    validate_arm_dataset_features(features)
    return features


def validate_record_rates(fps, control_hz):
    for name, rate in (("fps", fps), ("control_hz", control_hz)):
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if control_hz < fps:
        raise ValueError("follow_hz/control_hz must be at least dataset fps")


def _next_deadline(deadline, interval, now):
    # Keep the original phase without replaying old samples after a slow cycle.
    periods = math.floor(max(0.0, now - deadline) / interval + EPSILON) + 1
    return deadline + periods * interval


def _phase_exit_requested(events, *, reset_phase):
    # Consume N separately so clearing stale R cannot erase a concurrent N.
    next_requested = events.pop("next_requested", False)
    if not (events["exit_early"] or events["stop_recording"] or next_requested):
        return False
    if reset_phase:
        rerecord = events["rerecord_episode"]
        events.update(exit_early=False, rerecord_episode=False)
        if rerecord:
            print("R ignored during reset. Saved episodes are kept.", flush=True)
        return next_requested or events["stop_recording"] or not rerecord
    events["exit_early"] = False
    return True


def _wait_for_initial_observation(robot, events, process_observation, source_age_limit, *, phase, reset_phase):
    """Drain startup/save backlog before starting the phase, without moving the robot."""
    timeout_s = 5.0
    deadline = time.monotonic() + timeout_s
    controls = {
        "Reset": "N/Q and stop remain available",
        "Recording": "N/R/Q and stop remain available",
        "Teleop": "Ctrl+C remains available",
    }
    print(f"{phase} readiness: waiting up to {timeout_s:g}s for fresh complete feedback; "
          f"{controls[phase]}", flush=True)
    while True:
        if _phase_exit_requested(events, reset_phase=reset_phase):
            return None
        observation = source_at = None
        try:
            raw_observation = robot.get_observation()
        except DeviceNotConnectedError as error:
            # The connected client raises these while draining expired packets
            # or before its first complete packet. Setup/socket errors are not
            # readiness conditions and must still fail immediately.
            if not str(error).startswith("LeKiwi observation timeout:"):
                raise
        else:
            observation = process_observation(raw_observation)
            source_at = getattr(robot, "last_observation_at", None)
        if _phase_exit_requested(events, reset_phase=reset_phase):
            return None
        now = time.monotonic()
        remaining = deadline - now
        age = now - source_at if isinstance(source_at, (int, float)) else float("inf")
        if (remaining >= 0 and not isinstance(source_at, bool) and math.isfinite(age)
                and -1e-6 <= age <= source_age_limit + EPSILON):
            print(f"{phase} source ready; starting {phase.lower()} clock", flush=True)
            return observation
        if remaining <= 0:
            raise RuntimeError(
                f"{phase} readiness timed out after {timeout_s:g}s: no fresh complete observation. "
                "Check the host, configured cameras and observation stream."
            )
        time.sleep(min(0.005, remaining))


def record_loop(*, robot, events, fps, control_hz, teleop,
                teleop_action_processor, robot_action_processor, robot_observation_processor,
                control_time_s, dataset=None, single_task=None, display_data=False, reset_phase=False,
                require_fresh_observation=False):
    """Send direct leader targets at control_hz and sample observations/data at fps.

    Devices, ZeroMQ sockets, processors and dataset writer all have one caller.
    Short inter-packet caching is governed by the client's observation timeout.
    Workers set reset_phase for unrecorded reset motion with source readiness.
    Reset ignores R and uses a separate motion clock after readiness succeeds.
    Standalone teleop can request the same readiness check before its first command.
    Return False only when readiness was cancelled before the phase started.
    """
    validate_record_rates(fps, control_hz)
    if not math.isfinite(control_time_s) or control_time_s < 0:
        raise ValueError("control_time_s must be finite and non-negative")
    if dataset is not None:
        if dataset.fps != fps:
            raise ValueError("dataset fps differs from the requested sampling rate")
        validate_arm_dataset_features(dataset.features)
    if display_data:
        raise ValueError("Use the independent ROS camera viewer for this recording loop")
    if isinstance(teleop, list):
        if len(teleop) != 2:
            raise ValueError("Expected the SO101 leader and base keyboard")
        leader, keyboard = teleop
    elif not callable(getattr(teleop, "get_action", None)):
        raise ValueError("Expected a composite teleoperator or the SO101 leader and keyboard")
    timeout = float(robot.config.observation_timeout_s)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("observation_timeout_s must be finite and positive")

    sample_interval = 1.0 / fps
    # Even 1 FPS recording must notice a lost stream promptly.
    observation_interval = min(sample_interval, timeout / 2)
    # Keep startup and synchronous episode-save work outside the active take's
    # fixed-FPS time axis. A fresh complete source must be available each time.
    # Allow camera phase/transport latency and one control tick, without using
    # the motion client's longer inter-packet cache as a new training sample.
    source_age_limit = 2 * sample_interval + 1.0 / control_hz
    observation = None
    if dataset is not None:
        events["invalid_timing"] = False
    if control_time_s > 0 and (dataset is not None or reset_phase or require_fresh_observation):
        if dataset is not None or reset_phase:
            phase = "Reset" if reset_phase else "Recording"
            initial_age_limit = source_age_limit
        else:
            phase = "Teleop"
            initial_age_limit = timeout
        observation = _wait_for_initial_observation(
            robot, events, robot_observation_processor, initial_age_limit, phase=phase, reset_phase=reset_phase
        )
        if observation is None:
            return False
    timer = CycleTimer(control_hz, records_data=False, report=lambda line: print(line, flush=True))
    start = next_sample = next_observation = time.monotonic()
    commands = saved = 0
    failure = None
    last_saved_source = None
    waiting_for_source = False

    def reject_timing(now, reason=None):
        # Fixed-FPS v3 writers assign timestamp=index/fps. Skipping missed slots
        # would make the learned trajectory faster than the demonstration.
        events["invalid_timing"] = True
        error = RuntimeError(
            f"Recording {reason or 'cadence missed a sample'} at {fps:g} FPS after {now - start:.3f}s; "
            "the current episode was discarded. Reduce fps or fix the slow camera/control/encoding path "
            "before recording again. Earlier saved episodes are preserved."
        )
        try:
            dataset.clear_episode_buffer()
        except Exception as cleanup_error:
            error.add_note(f"Discarding the invalid episode also failed: {cleanup_error}")
        return error

    try:
        while time.monotonic() + EPSILON < start + control_time_s:
            if _phase_exit_requested(events, reset_phase=reset_phase):
                break
            timer.tick()
            now = time.monotonic()
            sample_due = now + EPSILON >= next_sample
            if dataset is not None and now + EPSILON >= next_sample + sample_interval:
                raise reject_timing(now)
            if sample_due or observation is None or now + EPSILON >= next_observation:
                # Reuse the just-validated packet for the first tick. Afterwards
                # all reads and active-take age/cadence checks retain their rate.
                if observation is None or commands:
                    with timer.section("observe"):
                        observation = robot_observation_processor(robot.get_observation())
                next_observation = _next_deadline(next_observation, observation_interval, now)
            observation_frame = None
            source_at = None
            if sample_due and dataset is not None:
                source_at = getattr(robot, "last_observation_at", None)
                age = time.monotonic() - source_at if isinstance(source_at, (int, float)) else float("inf")
                if (isinstance(source_at, bool) or not math.isfinite(age)
                        or age < -1e-6 or age > source_age_limit + EPSILON):
                    raise reject_timing(time.monotonic(), "source sample is missing or too old")
                if last_saved_source is not None and source_at < last_saved_source:
                    raise reject_timing(time.monotonic(), "source sample moved backwards")
                waiting_for_source = last_saved_source is not None and source_at == last_saved_source
                if not waiting_for_source:
                    observation_frame = build_dataset_frame(dataset.features, observation, prefix=OBS_STR)

            with timer.section("teleop"):
                if isinstance(teleop, list):
                    action = {f"arm_{key}": value for key, value in leader.get_action().items()}
                    action.update(robot._from_keyboard_to_base_action(keyboard.get_action()))
                else:
                    # The current official CompositeTeleoperator supplies the arm
                    # prefix and keyboard input; its configured processor maps base keys.
                    action = teleop.get_action()
                action_values = teleop_action_processor((action, observation))
                command = robot_action_processor((action_values, observation))
                if set(command) != set(robot.action_features) or not all(
                    not isinstance(value, bool) and math.isfinite(float(value)) for value in command.values()
                ):
                    raise ValueError("Recording requires a complete finite LeKiwi action")
                if not 0 <= float(command["arm_gripper.pos"]) <= 100:
                    raise ValueError("Gripper target must be in [0,100]")
            with timer.section("send"):
                robot.send_action(command)
            commands += 1
            if sample_due:
                if dataset is not None and observation_frame is not None:
                    if time.monotonic() + EPSILON >= next_sample + sample_interval:
                        raise reject_timing(time.monotonic())
                    with timer.section("record"):
                        action_frame = build_dataset_frame(dataset.features, action_values, prefix=ACTION)
                        dataset.add_frame(observation_frame | action_frame | {"task": single_task})
                    saved += 1
                    last_saved_source = source_at
                # A recorded take never skips or replays a slot. Its next frame
                # remains tied to the original fixed-FPS time axis.
                next_sample = start + saved * sample_interval if dataset is not None else _next_deadline(
                    next_sample, sample_interval, now
                )
            timer.wait()
    except BaseException as error:
        failure = error
        raise
    finally:
        if reset_phase:
            # A key can arrive during the last control cycle.
            events.update(exit_early=False, rerecord_episode=False, next_requested=False)
        # Q/Ctrl-C, an exception, or reaching the episode duration immediately
        # after a blocking call must not bypass the missed-sample check.
        elapsed_take = min(max(0.0, time.monotonic() - start), control_time_s)
        timing_error = None
        # An operator may end a healthy take while a new camera packet is still
        # inside the one-slot phase/jitter grace. That unwritten slot has not
        # contaminated the valid prefix. Invalidate only once its deadline is
        # actually missed; Q/N/R and exceptions cannot bypass that deadline.
        if (dataset is not None and not events["invalid_timing"]
                and elapsed_take + EPSILON >= (saved + 1) * sample_interval):
            reason = "source sample did not advance" if waiting_for_source else None
            timing_error = reject_timing(time.monotonic(), reason)
        timer.log_run_summary()
        elapsed = max(time.monotonic() - start, EPSILON)
        print(f"Recording cadence: {commands} commands ({commands / elapsed:.1f}/{control_hz:g} Hz), "
              f"{saved} frames ({saved / elapsed:.1f}/{fps:g} FPS); elapsed {elapsed:.2f}s", flush=True)
        if timing_error is not None:
            if failure is None:
                raise timing_error
            failure.add_note(str(timing_error))
    return True
