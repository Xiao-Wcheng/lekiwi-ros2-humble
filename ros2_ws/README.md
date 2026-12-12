# LeKiwi ROS2 Humble 封装

[失联保持、启动反馈和推理停止修复](../docs/remaining-runtime-fixes-2026-12-12.md)

[采集顺序与按键：先保存，再复位](../docs/record-save-reset-2026-12-12.md)

[录制就绪、调速与配置选择修复](../docs/record-readiness-fixes-2026-12-12.md)

[本轮六项审查修复](../docs/audit-fixes-2026-12-12.md)

本版采集和 ACT 的 `observation.state`、`action` 均为 6 维机械臂/夹爪位置，另保存当前配置的相机图像。底盘由键盘独立控制，三轴速度不进入数据或模型输入输出。旧 9 维数据与模型不自动转换，新采集请选择新的 `dataset_root` 并训练 6 维模型。

位置：`/home/liushuo/Lekiwi/ros2_ws`。原始源码保留在 `/home/liushuo/Lekiwi/lerobot-lekiwi-act`，本工作空间新增 ROS2 接口、Python3.12 任务入口和启动脚本，不改 ACT 算法。

LeRobot 源码已整体同步到官方 `main` 的固定版本 `7317d6a0d3891c3d338e7287a504b279045e3846`（版本号仍为 `0.7.1`），包含组合遥操作所需的新接口。安装、版本检查和验证范围见 [LeRobot 升级说明](UPGRADE_LEROBOT.md)。`config/tested-linux-environment.txt`、`config/lerobot-conda-validation.json` 和原 `verification/result-summary.json` 是升级前的历史记录，不能作为新版已通过真机或训练验证的凭据。

## 两个环境如何运行

| 环境 | 路径 | 用途 |
|---|---|---|
| ROS2 / Python3.10 | `/usr/bin/python3.10` | ROS2 节点、消息、图像和控制仲裁 |
| LeRobot / Python3.12（Conda：`lerobot`） | `/home/liushuo/miniconda3/envs/lerobot` | 官方主控、SO101 采集、ACT 训练和推理 |

ROS2 环境保留系统 numpy/OpenCV/rclpy 的二进制兼容性，只额外安装 pyzmq。LeRobot 使用名为 `lerobot` 的 Conda 环境及独立 PyTorch/CUDA 依赖，不替换系统 Python；原有 base、dora-rs 环境保持原样。

进入 LeRobot 环境：

```bash
conda activate lerobot
which python
```

解释器应为 `/home/liushuo/miniconda3/envs/lerobot/bin/python`（Python3.12 或以上）。退出使用 `conda deactivate`。如果当前非交互式 shell 没有加载 Conda，先执行 `source /home/liushuo/miniconda3/etc/profile.d/conda.sh`。ROS2 的 Python3.10 环境独立保留，启动脚本会分别使用正确的解释器。

运行链路：ROS2 节点连接官方主控 `5555/5556`；录制客户端走 `5565/5566`；ACT 客户端走 `5575/5576`；纯遥操作走 `5585/5586`。桥接层复制观测，使 ROS2 与当前 LeRobot 任务同时获得图像；控制来源一次只选一个。使用这套封装时不要再直接运行连接 `5555/5556` 的旧 examples 脚本，否则会绕过仲裁并争抢主控观测。

## 先运行模拟模式

```bash
bash /home/liushuo/Lekiwi/ros2_ws/scripts/start.sh
```

不加参数默认 mock。它只启动合成图像/状态主控，使用独立的 `5655/5656` 端口，不导入舵机驱动。任务启动服务默认禁用。模拟主控与桥接层显式使用模拟双摄配置，不读取真机单摄列表；这些图像是合成的，不需要连接前置相机。

另一个终端：

```bash
source /opt/ros/humble/setup.bash
source /home/liushuo/Lekiwi/ros2_ws/install/setup.bash
ros2 topic list
ros2 topic echo /joint_states
ros2 topic echo /lekiwi/status
```

测试底盘指令（模拟模式下不会产生真实动作）：

```bash
ros2 topic pub --rate 10 /cmd_vel geometry_msgs/msg/Twist \
  '{linear: {x: 0.1, y: 0.0}, angular: {z: 0.0}}'
```

停止发布后约 0.3 秒底盘目标归零。节点启动/主控重连时不会自动恢复旧指令。

## 接真实硬件

当前真实设备配置为 **仅腕部相机 `wrist`**：`front_camera` 为空，原来唯一的设备路径移到 `wrist_camera`，并沿用 180° 旋转。主控、采集和 ACT 部署共用同一份相机配置，数据特征名为 `observation.images.wrist`。已有 `front` 数据和模型保留，不会自动改名或混入新数据。

编辑 `config/runtime.json`：实际车体/主臂串口、摄像头路径和旋转方向、与标定时相同的 ID、数据目录、任务描述、模型目录。当前这些设备路径只是占位配置。先通过官方 `lerobot-setup-motors` 和 `lerobot-calibrate` 完成电机 ID 设置与机械标定；环境是 `conda activate lerobot`。主臂用 `so101_leader`，车体用 `lekiwi`。

```bash
bash /home/liushuo/Lekiwi/ros2_ws/scripts/start.sh real
```

这条命令会连接真实硬件。主控运行时长默认一小时，host 看门狗上限默认 0.5 秒，本封装控制包的有效期最长 0.3 秒，以更早期限为准；到期停车并保持机械臂当前实测姿态。夹爪保持原始 0～100 标定值；机械臂旋转关节统一使用角度配置，ROS2 侧转换为弧度。`max_relative_target_degrees` 默认 180 度，限制每次机械臂目标与当前位置的差值，不代替按实际安装设置关节范围。

## ROS2 接口

| 接口 | 类型 / 单位 |
|---|---|
| `/cmd_vel` | `geometry_msgs/Twist`，x/y 为 m/s，z 为 rad/s |
| `/arm/joint_commands` | `sensor_msgs/JointState`，指定 name/position，五个旋转关节使用 rad；不是轨迹执行 action |
| `/joint_states` | 五个旋转关节状态，rad；不把归一化夹爪伪装为旋转关节 |
| `/lekiwi/gripper/command`、`/lekiwi/gripper/state` | `std_msgs/Float64`，范围 0～100，与官方标定一致 |
| `/camera/front/image_raw`、`/camera/wrist/image_raw` | `sensor_msgs/Image`，rgb8，传感器 QoS |
| `/lekiwi/base_velocity` | `geometry_msgs/TwistStamped`，轮速换算的底盘速度，不是定位或里程计 |
| `/lekiwi/status` | JSON 字符串，连接状态、控制模式、急停、任务 PID/退出码和日志路径 |
| `/lekiwi/use_ros`、`use_record`、`use_policy` | `std_srvs/Trigger`，切换控制来源并清空旧指令；后两者仅切换来源，不自动启动任务 |
| `/lekiwi/start_recording`、`stop_recording` | `std_srvs/Trigger`，启动/停止受管理的采集进程 |
| `/lekiwi/start_policy`、`stop_policy` | `std_srvs/Trigger`，启动/停止受管理的 ACT 部署进程 |
| `/lekiwi/estop` | `std_srvs/SetBool`，true 锁定停止，false 释放并回到 ROS 模式，等待新指令 |

关节名称依次为 `shoulder_pan`、`shoulder_lift`、`elbow_flex`、`wrist_flex`、`wrist_roll`。名字和目标数量必须对应，可只更新其中几个。默认底盘合成平移速度上限 0.3m/s，旋转速度上限 90°/s。

急停：

```bash
ros2 service call /lekiwi/estop std_srvs/srv/SetBool '{data: true}'
```

急停锁定后会拒绝控制指令并请求停止受管理任务。释放急停不会自动恢复运动。服务只在桥接层生效；桥接控制指令失联而硬件 host 仍在运行时，看门狗会停车并撤销旧机械臂目标，使其保持新鲜实测姿态；目标写入/回读失败会报告并阻止继续运动。没有发布虚构的 `/odom`、地图、TF 或相机内参；这份封装不包含导航或 MoveIt。

## 采集与 ACT

配置好主臂、标定、有效任务描述和一个未使用的数据目录后：

```bash
ros2 service call /lekiwi/start_recording std_srvs/srv/Trigger '{}'
ros2 service call /lekiwi/stop_recording std_srvs/srv/Trigger '{}'
```

采集过程中可使用以下分段按键（只作用于 `/lekiwi/start_recording` 启动的采集任务）：

| 按键 | 作用 |
|---|---|
| `→` 或 `N` | 提前结束当前条，先保存再复位；复位期间再按可提前结束间隔、开始下一条 |
| `←` 或 `R` | 丢弃尚未保存的当前条，复位后重录；复位期间忽略 R，已经保存的条目保留 |
| `Esc` 或 `Q` | 结束整个采集会话，保存尚未被丢弃的有效数据并收尾退出 |

`W/S/A/D` 平移、`Z/X` 旋转、`+/-` 调速仍用于底盘控制，机械臂和夹爪由 SO101 示教臂控制。推荐使用 `N/R/Q`，方向键在远程桌面中可能被拦截。

默认上限为 **10 条**，每条最长 **30 秒**，条间 **10 秒**用于复位且不录制；达到条数上限会自动结束，可随时用 `Q` 提前退出。修改 `config/runtime.json` 的 `episodes`、`episode_time_s`、`reset_time_s` 可调整这些值。只有成功保存的条目计入上限，重录和空条目不计数。按键和进度提示写入服务返回的采集日志。

后台采集进程需要真机电脑可用的桌面键盘监听；无桌面或纯 SSH 后台环境无法捕获按键时，会继续按时长自动分段，仍可调用 `stop_recording` 服务结束。

采集进程使用 SO101 主臂控制机械臂、键盘控制底盘；需要本机可用的桌面键盘会话。通过纯 SSH 启动时，可能还需要按实际桌面会话配置 DISPLAY/XAUTHORITY。数据只保存到本地，不自动上传。中途停止会保存当前时序有效的部分 episode；漏采样造成时序无效的当前条会丢弃。停止请求立即切回 ROS/零速，后台进程可能还需时间编码和 finalize；等待状态显示任务退出，再开始新任务。

训练无需占用机器人或 ROS2：

```bash
bash /home/liushuo/Lekiwi/ros2_ws/scripts/train_act.sh
```

默认录制与训练均使用 `/home/liushuo/Lekiwi/data/lekiwi_wrist_demo`（数据集 ID 为 `local/lekiwi_wrist_demo`）。训练脚本直接读取 `config/runtime.json` 中的 `dataset_root` 与 `dataset_repo_id`，以后更换目录只需修改这份配置，也可用训练命令行参数覆盖。若启动真机时指定了另一份配置，训练时应设置 `LEKIWI_RUNTIME_CONFIG=/实际配置.json` 读取同一份文件。默认 ACT 视觉骨干首次训练可能下载 ImageNet 权重。恢复示例：

```bash
conda activate lerobot
lerobot-train --config_path=/home/liushuo/Lekiwi/outputs/lekiwi_wrist_act/checkpoints/last/pretrained_model/train_config.json --resume=true
```

把 `runtime.json` 中的 `policy_path` 填为实际 `pretrained_model` 目录，确认数据关节/图像与实机一致后：

```bash
ros2 service call /lekiwi/start_policy std_srvs/srv/Trigger '{}'
ros2 service call /lekiwi/stop_policy std_srvs/srv/Trigger '{}'
```

部署前会检查模型的图像名称和尺寸与当前 `wrist` 单摄配置一致，旧 `front` 模型或错误尺寸会给出明确错误。正常运行到 `policy_duration_s` 后，默认只让机械臂/夹爪回到部署开始时的姿态；回位报文中的三轴底盘速度补为 0，使底盘保持停止。ACT 只预测 6 项机械臂目标，底盘独立读取键盘命令；底层车体指令同时发送关节目标和底盘速度。这里没有底盘定位或回原点功能。`stop_policy`、切换控制源和急停会立即收回策略控制权，不继续执行后台回位。

任务服务返回“启动”表示子进程已创建；加载模型、设备连接和后续退出情况以 `/lekiwi/status` 及 `/home/liushuo/Lekiwi/logs/tasks/` 的日志为准。不会同时启动采集和 ACT；待旧任务退出后再启动新任务。

## 构建与验证

```bash
bash /home/liushuo/Lekiwi/ros2_ws/scripts/build.sh
bash /home/liushuo/Lekiwi/ros2_ws/scripts/test.sh
```

测试使用独立 ROS_DOMAIN_ID=91 和临时端口，不连接真实设备。消息时效检查使用 host 记录的源头采样时间，ROS 消息时间戳使用节点的 ROS 时钟；目前没有相机标定和传感器硬件时间同步，也不提供相机硬件曝光时间。

训练更新步数和 batch size 仍由 `scripts/train_act.sh` 的 `--steps` / `--batch_size` 控制，默认 100000 步、8；可在启动命令末尾追加参数覆盖，`episodes` 只控制采集条数。训练默认输出 `/home/liushuo/Lekiwi/outputs/lekiwi_wrist_act`，已有输出目录需换名或通过 checkpoint 配置恢复训练。

训练冒烟脚本使用 LeRobot 的 Python3.12+ 解释器，以 `-m lerobot.scripts.lerobot_train` 启动训练和断点恢复；不能使用 ROS 的 Python3.10 替代。其 CUDA 训练结果需要在实际训练电脑重新验证。

本次跨项目统一修复的行为、数据格式和配置兼容要求见 [统一修复说明](../docs/unified-repair-2026-12-12.md)。
