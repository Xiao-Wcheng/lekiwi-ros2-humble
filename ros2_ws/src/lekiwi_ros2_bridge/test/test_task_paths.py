import json
from pathlib import Path
import sys
import time
import pytest

from lekiwi_ros2_bridge.tasks import TaskManager


@pytest.mark.parametrize("relative_runner", [False, True])
def test_relative_config_and_runner_survive_worker_cwd(tmp_path, monkeypatch, relative_runner):
    workspace = tmp_path / "robot project" / "ros2_ws"
    (workspace / "config").mkdir(parents=True)
    (workspace / "runtime").mkdir()
    checkpoint = workspace.parent / "checkpoint"
    checkpoint.mkdir()
    runner = workspace / "runtime" / "reader.py"
    runner.write_text(
        "import argparse,json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser();p.add_argument('--config');a,_=p.parse_known_args()\n"
        "c=json.loads(Path(a.config).read_text())\n"
        "print(json.dumps({'value':c['marker'],'cwd':str(Path.cwd()),'config':a.config}),flush=True)\n"
    )
    config = workspace / "config" / "runtime.json"
    config.write_text(json.dumps({"policy_path": str(checkpoint), "marker": 42}))
    monkeypatch.chdir(workspace.parent)
    manager = TaskManager(sys.executable, "ros2_ws/runtime/reader.py" if relative_runner else str(runner), "ros2_ws/config/runtime.json", "logs")
    try:
        manager.start("policy")
        deadline = time.monotonic() + 4
        while not manager.finished() and time.monotonic() < deadline:
            time.sleep(0.01)
        log = manager.log_path.read_text()
        assert manager.last_exit == 0, log
        result = json.loads(log)
        assert result == {"value": 42, "cwd": str(workspace), "config": str(config)}
        assert manager.log_path.parent == workspace.parent / "logs"
    finally:
        manager.close()
