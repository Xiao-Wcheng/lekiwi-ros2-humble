"""Owned recording/policy processes. ROS callbacks never block waiting for a child."""

import json
import os
from pathlib import Path
import signal
import subprocess
import time


class TaskManager:
    def __init__(
        self,
        python,
        runner,
        config,
        log_dir,
        record_ports=(5565, 5566),
        teleop_ports=(5585, 5586),
        policy_ports=(5575, 5576),
    ):
        # Capture invocation paths before the child changes to the ROS workspace.
        # abspath keeps a virtualenv interpreter symlink inside its environment.
        self.python = os.path.abspath(os.path.expanduser(python)) if python else python
        self.runner = os.path.abspath(os.path.expanduser(runner)) if runner else runner
        self.config = os.path.abspath(os.path.expanduser(config))
        self.log_dir = Path(os.path.abspath(os.path.expanduser(log_dir)))
        self.ports = {"record": record_ports, "teleop": teleop_ports, "policy": policy_ports}
        self.proc = None
        self.mode, self.stopping_at, self.log, self.log_path = None, None, None, None
        self.last_exit = None

    def start(self, mode):
        self.finished()
        if self.proc is not None:
            raise ValueError("A task is running or still stopping; wait for its exit before switching")
        if mode not in self.ports:
            raise ValueError("Expected record, teleop or policy")
        try:
            cfg = json.loads(Path(self.config).read_text())
            if mode in ("record", "teleop") and (
                not cfg.get("leader_port") or not Path(cfg["leader_port"]).exists()
            ):
                raise ValueError("Configure an existing SO101 leader_port before recording")
            if mode == "policy" and (not cfg.get("policy_path") or not Path(cfg["policy_path"]).is_dir()):
                raise ValueError(
                    "Configure an existing local pretrained_model directory before policy execution"
                )
            if not Path(self.python).is_file() or not Path(self.runner).is_file():
                raise ValueError("Python3.12 environment or task runner is missing")
        except (OSError, json.JSONDecodeError, TypeError) as exc:
            raise ValueError("Invalid task configuration: " + str(exc)) from exc
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / f"{mode}-{time.time_ns()}.log"
        self.log = self.log_path.open("w")
        cp, op = self.ports[mode]
        args = [
            self.python,
            "-u",
            self.runner,
            "--mode",
            mode,
            "--config",
            self.config,
            "--command-port",
            str(cp),
            "--observation-port",
            str(op),
        ]
        try:
            self.proc = subprocess.Popen(
                args,
                stdout=self.log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                cwd=str(Path(self.config).parent.parent),
            )
        except OSError as exc:
            self.log.close()
            self.log = None
            raise ValueError("Could not start task: " + str(exc)) from exc
        self.mode, self.stopping_at, self.last_exit = mode, None, None

    def stop(self):
        if self.proc is None or self.proc.poll() is not None or self.stopping_at is not None:
            return
        self.stopping_at = time.monotonic()
        try:
            os.killpg(self.proc.pid, signal.SIGINT)
        except ProcessLookupError:
            pass

    def finished(self):
        if self.proc is None:
            return False
        if self.proc.poll() is None and self.stopping_at is not None:
            age = time.monotonic() - self.stopping_at
            if age > 30.0:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL if age > 35.0 else signal.SIGTERM)
                except ProcessLookupError:
                    pass
        if self.proc.poll() is None:
            return False
        self.last_exit = self.proc.returncode
        self.proc.wait()
        self.proc, self.mode, self.stopping_at = None, None, None
        if self.log is not None:
            self.log.close()
            self.log = None
        return True

    def status(self):
        return dict(
            mode=self.mode,
            pid=self.proc.pid if self.proc is not None else None,
            stopping=self.stopping_at is not None,
            last_exit=self.last_exit,
            log=str(self.log_path) if self.log_path is not None else None,
        )

    def close(self):
        self.stop()
        deadline = time.monotonic() + 36.0
        while self.proc is not None and not self.finished() and time.monotonic() < deadline:
            time.sleep(0.02)
