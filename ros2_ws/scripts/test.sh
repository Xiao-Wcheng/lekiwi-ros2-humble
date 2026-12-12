#!/usr/bin/env bash
set -e
workspace_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "${LEKIWI_ROS_SETUP:-/opt/ros/humble/setup.bash}"
ros_python="${ROS_PYTHON:-/usr/bin/python3.10}"
cd "$workspace_dir"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-91}"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
export ROS_LOG_DIR="${ROS_LOG_DIR:-$workspace_dir/log/ros}"
test_dir="$workspace_dir/src/lekiwi_ros2_bridge/test"
root_dir="$(cd -- "$workspace_dir/.." && pwd)"
config="${RUNTIME_CONFIG:-$workspace_dir/config/runtime.json}"
task_python="${TASK_PYTHON:-${LEKIWI_TASK_PYTHON:-/home/liushuo/miniconda3/envs/lerobot/bin/python}}"
[[ -x "$task_python" ]] || { echo "LeRobot test Python is unavailable: $task_python" >&2; exit 1; }

# ROS Humble uses Python 3.10; the LeRobot runtime needs Python >=3.12.
# Keep the vendor and its ML dependencies out of the ROS interpreter.
ros_tests=(test_ros_integration.py test_launch_files.py test_transport.py)
ros_paths=()
runtime_ignores=()
for name in "${ros_tests[@]}"; do
  ros_paths+=("$test_dir/$name")
  runtime_ignores+=("--ignore=$test_dir/$name")
done
echo "Running ROS/Qt/transport tests with $ros_python"
PYTHONPATH="$workspace_dir/src/lekiwi_ros2_bridge:${PYTHONPATH:-}" \
  "$ros_python" -m pytest "${ros_paths[@]}" -q "$@"
# This project vendors additional upstream policy tests; run the local LeKiwi
# regressions here without requiring unrelated policy/GPU extras.
shopt -s nullglob
vendor_tests=("$root_dir/lerobot-lekiwi-act/tests"/test_lekiwi*.py)
echo "Running LeRobot and hardware-free runtime tests with $task_python"
PYTHONPATH="$root_dir/lerobot-lekiwi-act/src:$workspace_dir/src/lekiwi_ros2_bridge" \
  PYNPUT_BACKEND=dummy "$task_python" -m pytest "$test_dir" "${vendor_tests[@]}" \
  "${runtime_ignores[@]}" -q "$@"
