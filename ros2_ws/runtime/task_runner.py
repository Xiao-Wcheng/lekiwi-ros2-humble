"""Python3.12 worker for ROS-owned LeRobot recording or ACT rollout; no ROS imports."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import signal

from lekiwi_runtime_config import make_camera_configs, validate_policy_cameras


def record(cfg, command_port, observation_port):
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets import LeRobotDataset
    from lerobot.processor import KeyboardToBaseActionProcessorStep, make_default_processors
    from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
    from lekiwi_recording import arm_dataset_features, record_loop, validate_record_rates
    from lerobot.teleoperators.composite import CompositeTeleoperator
    from lerobot.teleoperators.keyboard import KeyboardTeleop, KeyboardTeleopConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
    from lerobot.utils.keyboard_input import init_keyboard_listener

    control_hz = cfg.get("follow_hz", cfg.get("control_hz", 60.0))
    validate_record_rates(cfg["fps"], control_hz)
    root = Path(cfg["dataset_root"]).expanduser()
    if not root.is_absolute():
        root = Path(__file__).resolve().parents[2] / root
    if root.exists():
        raise ValueError("Dataset already exists; choose a new dataset_root before starting another session")
    if cfg["task"].startswith("请修改"):
        raise ValueError("Set a meaningful task description in config/runtime.json before recording")
    cameras = make_camera_configs(cfg)
    use_videos = bool(cameras)
    robot = LeKiwiClient(LeKiwiClientConfig(
        remote_ip="127.0.0.1",
        id=cfg["robot_id"],
        port_zmq_cmd=command_port,
        port_zmq_observations=observation_port,
        cameras=cameras,
        polling_timeout_ms=0,
        observation_timeout_s=cfg.get("observation_timeout_s", 0.5),
    ))
    leader = SO101Leader(SO101LeaderConfig(port=cfg["leader_port"], id=cfg["leader_id"], use_degrees=True))
    if not leader.calibration:
        raise ValueError("SO101 calibration is missing. Calibrate the leader interactively before recording.")
    keyboard = KeyboardTeleop(KeyboardTeleopConfig())
    # The leader arm drives the 6 arm joints (prefix "arm_" so its `shoulder_pan.pos`
    # maps to the robot's `arm_shoulder_pan.pos`); the keyboard drives the base
    # (x/y/theta velocity, prefix ""). CompositeTeleoperator is a Teleoperator, so
    # record_loop() actually reads actions from it (a bare list was skipped).
    base_mapping = KeyboardToBaseActionProcessorStep()
    teleop = CompositeTeleoperator(
        devices=[(leader, "arm_"), (keyboard, "")],
        mapping=base_mapping,
    )
    events = dict(stop_recording=False, exit_early=False, rerecord_episode=False)
    stop_requested = False

    def stop(*_):
        nonlocal stop_requested
        stop_requested = True
        events["stop_recording"] = True
        events["exit_early"] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    processors = make_default_processors(teleop=teleop, robot=robot)
    dataset = None
    try:
        with ExitStack() as stack:
            for device in (robot, teleop):
                stack.callback(lambda d=device: d.disconnect() if d.is_connected else None)
                if device is teleop:
                    # calibrate=False: the leader is already calibrated and written to its
                    # motor EEPROM; a calibrate=True would restart the interactive homing flow.
                    device.connect(calibrate=False)
                    if not leader.is_calibrated:
                        raise ValueError(
                            "Leader hardware calibration does not match; calibrate before recording."
                        )
                else:
                    device.connect()
            listener, keyboard_events = init_keyboard_listener(
                reserved_keys=base_mapping.key_bindings.values()
            )
            if listener is not None:
                stack.callback(listener.stop)
            events = keyboard_events
            # A process stop may arrive while devices or the listener are starting.
            # Keep it latched when switching to the listener's shared event dictionary.
            if stop_requested:
                stop()
            if events["stop_recording"]:
                return
            features = arm_dataset_features(robot, cameras)
            dataset = LeRobotDataset.create(
                repo_id=cfg["dataset_repo_id"],
                root=root,
                fps=cfg["fps"],
                features=features,
                robot_type=robot.name,
                use_videos=use_videos,
                image_writer_threads=4,
                video_backend="pyav",
                rgb_encoder=RGBEncoderConfig(vcodec="h264"),
            )
            common = dict(
                robot=robot,
                events=events,
                fps=cfg["fps"],
                control_hz=control_hz,
                teleop=teleop,
                teleop_action_processor=processors[0],
                robot_action_processor=processors[1],
                robot_observation_processor=processors[2],
                single_task=cfg["task"],
                display_data=False,
            )
            print("Recording ready: leader + keyboard, local dataset:", root, flush=True)
            print("Controls: N/right = next, R/left = re-record, Q/Esc = finish", flush=True)
            recorded_episodes = 0
            while recorded_episodes < cfg["episodes"] and not events["stop_recording"]:
                print(
                    f"Recording episode {recorded_episodes + 1}/{cfg['episodes']}",
                    flush=True,
                )
                started = record_loop(**common, dataset=dataset, control_time_s=cfg["episode_time_s"])
                if started is False:
                    # Readiness cancellation must not enter motion/reset before
                    # a complete source exists. Retry the same episode number.
                    if events["rerecord_episode"]:
                        dataset.clear_episode_buffer()
                    events.update(exit_early=False, rerecord_episode=False, next_requested=False)
                    print("Take not started; no reset or episode save", flush=True)
                    continue
                if events["rerecord_episode"]:
                    dataset.clear_episode_buffer()
                    print("Discarded episode; retrying the same episode number", flush=True)
                elif dataset.has_pending_frames():
                    dataset.save_episode()
                    recorded_episodes += 1
                    print(f"Saved {recorded_episodes}/{cfg['episodes']} episodes", flush=True)
                else:
                    events.update(exit_early=False, rerecord_episode=False, next_requested=False)
                    print("No frames recorded; empty episode does not count", flush=True)
                    continue

                # N/R during the synchronous writer call belong to this phase.
                # Preserve the latched stop request before deciding to reset.
                events.update(exit_early=False, rerecord_episode=False, next_requested=False)
                if not events["stop_recording"] and recorded_episodes < cfg["episodes"]:
                    print("Reset scene without recording. N = ready, Q = finish", flush=True)
                    record_loop(**common, control_time_s=cfg["reset_time_s"], reset_phase=True)
                    events.update(exit_early=False, rerecord_episode=False, next_requested=False)
    finally:
        if dataset is not None:
            dataset.finalize()
            print("Dataset finalized locally:", root, flush=True)


def teleop(cfg, command_port, observation_port):
    """Pure real-time teleop: drive the follower from the leader arm + keyboard,
    with no dataset written and no dataset_root check. Runs until Ctrl+C."""
    from lerobot.processor import KeyboardToBaseActionProcessorStep, make_default_processors
    from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
    from lekiwi_recording import record_loop, validate_record_rates
    from lerobot.teleoperators.composite import CompositeTeleoperator
    from lerobot.teleoperators.keyboard import KeyboardTeleop, KeyboardTeleopConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    # No cameras: state-only teleop (matches the camera-disabled config).
    robot = LeKiwiClient(
        LeKiwiClientConfig(
            remote_ip="127.0.0.1",
            id=cfg["robot_id"],
            port_zmq_cmd=command_port,
            port_zmq_observations=observation_port,
            cameras={},
            polling_timeout_ms=0,
            observation_timeout_s=cfg.get("observation_timeout_s", 0.5),
        )
    )
    leader = SO101Leader(SO101LeaderConfig(port=cfg["leader_port"], id=cfg["leader_id"], use_degrees=True))
    if not leader.calibration:
        raise ValueError("SO101 calibration is missing. Calibrate the leader interactively before recording.")
    keyboard = KeyboardTeleop(KeyboardTeleopConfig())
    teleop = CompositeTeleoperator(
        devices=[(leader, "arm_"), (keyboard, "")],
        mapping=KeyboardToBaseActionProcessorStep(),
    )
    events = dict(stop_recording=False, exit_early=False, rerecord_episode=False)

    def stop(*_):
        events["stop_recording"] = True
        events["exit_early"] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    processors = make_default_processors(teleop=teleop, robot=robot)
    with ExitStack() as stack:
        for device in (robot, teleop):
            stack.callback(lambda d=device: d.disconnect() if d.is_connected else None)
            if device is teleop:
                device.connect(calibrate=False)
                if not leader.is_calibrated:
                    raise ValueError(
                        "Leader hardware calibration does not match; calibrate before recording."
                    )
            else:
                device.connect()
        print("Teleop: leader + keyboard (no recording). Ctrl+C to stop.", flush=True)
        # Run one open-ended loop; Ctrl+C sets exit_early and breaks out.
        record_loop(
            robot=robot,
            events=events,
            fps=cfg["fps"],
            control_hz=cfg.get("follow_hz", cfg.get("control_hz", 60.0)),
            teleop=teleop,
            teleop_action_processor=processors[0],
            robot_action_processor=processors[1],
            robot_observation_processor=processors[2],
            control_time_s=cfg.get("teleop_time_s", 3600.0),
            single_task=cfg["task"],
            display_data=False,
            require_fresh_observation=True,
        )
    print("Teleop stopped.", flush=True)


def policy(cfg, command_port, observation_port):
    from policy_validation import validate_policy_state_action
    from arm_policy import run_policy_with_keyboard
    from lerobot.configs import PreTrainedConfig
    from lerobot.inference import SyncInferenceConfig
    from lerobot.robots.lekiwi import LeKiwiClientConfig
    from lerobot.rollout import BaseStrategyConfig, RolloutConfig, build_rollout_context
    from lerobot.rollout.strategies import BaseStrategy
    from lerobot.utils.process import ProcessSignalHandler

    path = Path(cfg["policy_path"])
    if not path.is_dir():
        raise ValueError("policy_path must be a local pretrained_model directory")
    policy_config = PreTrainedConfig.from_pretrained(path)
    if policy_config.type != "act":
        raise ValueError("This runtime supports ACT deployment only")
    policy_config.pretrained_path = path
    policy_config.device = cfg["policy_device"]
    cameras = make_camera_configs(cfg)
    validate_policy_cameras(policy_config, cameras)
    validate_policy_state_action(policy_config)
    robot = LeKiwiClientConfig(
        remote_ip="127.0.0.1",
        arm_only=True,
        id=cfg["robot_id"],
        port_zmq_cmd=command_port,
        port_zmq_observations=observation_port,
        cameras=cameras,
        polling_timeout_ms=0,
        observation_timeout_s=cfg.get("observation_timeout_s", 0.5),
    )
    config = RolloutConfig(
        robot=robot,
        policy=policy_config,
        strategy=BaseStrategyConfig(),
        inference=SyncInferenceConfig(),
        fps=cfg["fps"],
        task=cfg["task"],
        duration=cfg["policy_duration_s"],
    )
    signals = ProcessSignalHandler(use_threads=True)
    context = build_rollout_context(config, signals.shutdown_event)
    strategy = BaseStrategy(config.strategy)
    run_policy_with_keyboard(context, strategy, signals.shutdown_event)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["record", "policy", "teleop"], required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--command-port", type=int, required=True)
    parser.add_argument("--observation-port", type=int, required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.mode == "record":
        record(cfg, args.command_port, args.observation_port)
    elif args.mode == "teleop":
        teleop(cfg, args.command_port, args.observation_port)
    else:
        policy(cfg, args.command_port, args.observation_port)


if __name__ == "__main__":
    main()
