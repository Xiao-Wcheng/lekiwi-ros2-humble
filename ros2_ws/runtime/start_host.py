"""Explicit real-hardware host entry point using the repository LeKiwi host."""

import argparse
import inspect
import json
from pathlib import Path

from lekiwi_runtime_config import make_camera_configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if not Path(cfg["robot_port"]).exists():
        raise SystemExit("Configure the actual robot_port in runtime.json; no device was opened.")
    from lerobot.robots.lekiwi import LeKiwi, LeKiwiConfig
    from lerobot.robots.lekiwi.config_lekiwi import LeKiwiHostConfig
    from lerobot.robots.lekiwi.lekiwi_host import LeKiwiServerConfig, main as run_host

    cameras = make_camera_configs(cfg)
    robot_config = LeKiwiConfig(
        port=cfg["robot_port"],
        id=cfg["robot_id"],
        cameras=cameras,
        use_degrees=True,
        max_relative_target=cfg["max_relative_target_degrees"],
    )
    if not LeKiwi(robot_config).calibration:
        raise SystemExit(
            "Robot calibration is missing. Calibrate interactively with lerobot-calibrate first."
        )
    host = LeKiwiHostConfig(connection_time_s=cfg["host_duration_s"],
                            max_loop_freq_hz=cfg.get("control_hz", 60.0),
                            observation_hz=cfg.get("observation_hz", cfg["fps"]))
    inspect.unwrap(run_host)(LeKiwiServerConfig(robot=robot_config, host=host, allow_calibration_prompt=False))


if __name__ == "__main__":
    main()
