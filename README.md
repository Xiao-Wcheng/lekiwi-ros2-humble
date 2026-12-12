# lekiwi-ros2-humble

[失联保持、启动反馈和推理停止修复](docs/remaining-runtime-fixes-2026-12-12.md)

[采集顺序与按键：先保存，再复位](docs/record-save-reset-2026-12-12.md)

[录制就绪、调速与配置选择修复](docs/record-readiness-fixes-2026-12-12.md)

[本轮六项审查修复](docs/audit-fixes-2026-12-12.md)

[统一修复、遥操频率及 v3 数据/ACT 说明](docs/unified-repair-2026-12-12.md)

基于 ROS 2 Humble 和 LeRobot 的 LeKiwi 操作流程：SO101 主臂控制车体上的从臂与夹爪，键盘控制移动底盘，使用腕部相机采集数据，并训练、部署 ACT 策略。

当前真机配置为 **仅使用 `wrist` 相机**，图像为 320×240、旋转 180°，目标数据采样频率为 25 FPS，主臂跟随和 host 控制目标频率为 60 Hz。机械臂使用角度，夹爪使用 0～100 标定值；数据中的状态与动作均为 6 项机械臂/夹爪位置，底盘速度不进入数据或 ACT 输入输出。

完整流程：**环境检查 → 主从臂标定 → 启动主控与 ROS 桥接 → 遥操作检查 → 数据采集 → ACT 训练 → 策略推理**。

> 本文命令按实际测试电脑的路径编写：项目 `/home/liushuo/Lekiwi`，Conda `/home/liushuo/miniconda3`。同步最新代码后，在该 Linux 电脑执行。更换电脑或目录时，需要同时核对脚本、launch 文件和运行配置中的路径。

## 1. 项目结构与运行环境

```text
lekiwi-ros2-humble/
├── README.md                         # 完整操作流程
├── lerobot-lekiwi-act/                # 官方 LeRobot 固定版本源码
└── ros2_ws/
    ├── config/runtime.json           # 设备、采集、推理配置
    ├── runtime/                      # 主控和遥操作/采集/推理任务入口
    ├── scripts/                      # 构建、启动、训练、测试脚本
    ├── src/lekiwi_ros2_bridge/        # ROS 接口、任务管理、控制仲裁
    ├── README.md                     # ROS 接口与实现说明
    └── UPGRADE_LEROBOT.md             # LeRobot 安装及升级说明
```

| 环境 | 解释器 | 用途 |
|---|---|---|
| ROS 2 Humble | `/usr/bin/python3.10` | ROS 节点、消息、图像发布、控制仲裁 |
| Conda `lerobot` | `/home/liushuo/miniconda3/envs/lerobot/bin/python`，Python ≥3.12 | 硬件主控、主臂读取、采集、ACT 训练与推理 |

两套 Python 环境独立使用。建议用新的终端执行 ROS 命令；启动脚本会为主控和任务选择 Conda 解释器。

LeRobot 已固定到官方源码版本 `7317d6a0d3891c3d338e7287a504b279045e3846`，包版本号为 `0.7.1`。首次安装或更新这份源码后，先按 [LeRobot 升级与安装说明](ros2_ws/UPGRADE_LEROBOT.md)安装依赖，再进行下面的步骤。

### 1.1 检查 LeRobot 环境

在标定或训练终端执行：

```bash
source /home/liushuo/miniconda3/etc/profile.d/conda.sh
conda activate lerobot
cd /home/liushuo/Lekiwi

python --version
python -c "import lerobot; print(lerobot.__file__)"
```

确认 Python 为 3.12 或以上，导入路径指向：

```text
/home/liushuo/Lekiwi/lerobot-lekiwi-act/src/lerobot/
```

### 1.2 核对设备配置

主配置文件是 [ros2_ws/config/runtime.json](ros2_ws/config/runtime.json)。在真机电脑编辑：

```bash
nano /home/liushuo/Lekiwi/ros2_ws/config/runtime.json
```

| 配置项 | 当前值 | 含义 |
|---|---|---|
| `robot_port` | `/dev/ttyACM0` | 从臂与底盘电机控制板串口 |
| `robot_id` | `lekiwi` | 车体标定文件使用的名称 |
| `leader_port` | `/dev/ttyACM1` | SO101 主臂控制板串口 |
| `leader_id` | `so101_leader` | 主臂标定文件使用的名称 |
| `front_camera` | `""` | 禁用前置相机 |
| `wrist_camera` | `/dev/v4l/by-path/pci-0000:00:14.0-usb-0:4.3:1.0-video-index0` | 唯一的腕部相机设备 |
| `wrist_rotation` | `180` | 腕部图像旋转角度 |

串口和相机路径必须与实际设备对应。可以先查看串口：

```bash
ls -l /dev/ttyACM0 /dev/ttyACM1
```

若不能确定主从臂对应关系，再运行交互式端口查找命令：

```bash
lerobot-find-port
```

`lerobot-find-port` 会提示拔插对应设备，应在没有主控或任务占用串口时操作。

## 2. 主从臂标定

标定前停止占用对应串口的主控、遥操作和采集进程。在第 1.1 节的 Conda 环境中执行本节命令。标定时保持机械臂有支撑，程序会释放扭矩以便手动移动。

### 2.1 电机初始化：仅首次配置或更换电机时执行

已经能正常使用、ID 和波特率正确的整机，直接跳到 2.2 节。软件更新或每次启动前不需要重新设置电机 ID。

只有全新电机、更换/重用电机，或确认 ID、波特率不正确时，才执行：

```bash
python -m lerobot.scripts.lerobot_setup_motors \
  --robot.type=lekiwi \
  --robot.port=/dev/ttyACM0 \
  --robot.id=lekiwi \
  --robot.cameras='{}'
```

主臂初始化：

```bash
python -m lerobot.scripts.lerobot_setup_motors \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM1 \
  --teleop.id=so101_leader
```

按程序提示，每次只连接当前要设置的那一个电机，设置完成后再恢复正常串联；不能保持整条总线连接后一路按 Enter。程序会写入电机 ID 和 1 Mbps 波特率。

LeKiwi 从臂使用 ID 1～6，底盘左轮、后轮、右轮分别为 7、8、9。主臂使用 ID 1～6。这里的电机数字 ID 与 `robot_id`、`leader_id` 这两个标定文件名称不是同一概念。

### 2.2 标定从臂与车体

```bash
python -m lerobot.scripts.lerobot_calibrate \
  --robot.type=lekiwi \
  --robot.port=/dev/ttyACM0 \
  --robot.id=lekiwi \
  --robot.use_degrees=true \
  --robot.cameras='{}'
```

`--robot.cameras='{}'` 必须保留：机械标定不需要图像；省略后，官方默认相机配置会尝试打开前置与腕部两台相机。该选项只作用于这次标定，后续主控仍按 `runtime.json` 启用 `wrist`。

LeKiwi 会连接整条九电机总线，底盘三个轮电机仍应正常连接，但无需手动转动轮子标定。

### 2.3 标定 SO101 主臂

```bash
python -m lerobot.scripts.lerobot_calibrate \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM1 \
  --teleop.id=so101_leader \
  --teleop.use_degrees=true
```

### 2.4 标定时的交互步骤

1. 已有该 ID 的标定文件时，Enter 表示复用旧标定；需要重新标定则输入 `c` 再按 Enter。
2. 按提示将关节放到活动范围中间，然后按 Enter。
3. 出现范围记录表后，手动活动肩旋转、肩抬升、肘、腕俯仰和夹爪，覆盖实际可用范围；完成后按 Enter。
4. 等待打印 `Calibration saved to ...` 并正常退出。

当前实现自动处理腕部旋转关节的全编码器范围，不需要在范围扫描阶段强行转满一圈。底盘轮子也自动使用完整编码器范围。参与扫描的关节如果始终没有移动，会因最小值等于最大值而报错，需要重新标定。

标定 ID 必须与 `runtime.json` 一致，并使用相同 Linux 用户及缓存环境变量运行后续程序。未修改缓存环境变量时，文件默认位于：

```text
/home/liushuo/.cache/huggingface/lerobot/calibration/robots/lekiwi/lekiwi.json
/home/liushuo/.cache/huggingface/lerobot/calibration/teleoperators/so_leader/so101_leader.json
```

主臂的目录名在当前版本中是 `so_leader`。正常使用不需要反复标定；换电机、拆装关节或发现标定不准时再做。姿态操作可参考 [官方 SO101 标定说明](https://huggingface.co/docs/lerobot/main/so101#calibrate)。

## 3. 构建并启动真机

### 3.1 首次同步或更新代码后构建

```bash
bash /home/liushuo/Lekiwi/ros2_ws/scripts/build.sh
```

构建脚本使用 ROS 的系统 Python。仅修改 `runtime.json` 不需要重新构建。

### 3.2 终端 A：运行硬件主控与桥接

```bash
bash /home/liushuo/Lekiwi/ros2_ws/scripts/start.sh real
```

保持终端 A 运行。此命令连接真实硬件，主控与桥接输出显示在该终端。

需要选择另一份配置时，将配置路径作为第二个参数：

```bash
bash /home/liushuo/Lekiwi/ros2_ws/scripts/start.sh real /实际路径/runtime.json
```

### 3.3 终端 B：执行 ROS 服务与检查状态

在一个新的终端执行：

```bash
source /opt/ros/humble/setup.bash
export PATH="/usr/bin:$PATH"
source /home/liushuo/Lekiwi/ros2_ws/install/setup.bash

ros2 param get /lekiwi_bridge task_config
ros2 topic echo /lekiwi/status --once
```

确认实际配置路径正确，状态为 `host_connected: true`、`estop: false` 后，再启动任务。相机默认预热 20 秒，启动初期没有观测时先等待。

检查腕部图像发布频率：

```bash
ros2 topic hz /camera/wrist/image_raw
```

按 Ctrl+C 结束频率检查。桥接保留了 front 图像话题接口，但真机单摄配置不会发布 front 帧；不能只根据话题是否存在判断相机已启用。

下面所有 `ros2 ...` 命令均在加载过上述环境的终端 B 执行。服务返回“任务已启动”仅表示子进程已经创建，连接设备、创建数据集或加载模型是否成功，还要检查状态和任务日志。

## 4. 纯遥操作检查

启动：

```bash
ros2 service call /lekiwi/start_teleop std_srvs/srv/Trigger '{}'
```

任务日志出现 `Teleop ready` 后，SO101 主臂控制从臂和夹爪，键盘控制底盘。此模式不保存数据，也不检查数据目录是否存在。主控仍打开腕部相机并发布 ROS 图像。

### 4.1 底盘按键

| 按键 | 作用 |
|---|---|
| `w` / `s` | 前进 / 后退 |
| `a` / `d` | 向左 / 向右平移 |
| `z` / `x` | 向左 / 向右旋转 |
| `+` / `-` | 提高 / 降低一档速度 |

| 档位 | 单轴平移速度 | 旋转速度 |
|---|---:|---:|
| 初始低速档 | 0.1 m/s | 30°/s |
| 中速档 | 0.2 m/s | 60°/s |
| 高速档 | 0.3 m/s | 90°/s |

每次新任务从低速档开始。底盘使用英文小写，关闭 Caps Lock。`+` 指加号字符，没有 `=` 别名；按住调速键不会连续升档。桥接将合成平移速度限制在 0.3 m/s 以内。

连续底盘键盘控制需要可用的 X11 桌面键盘会话。纯 SSH、无桌面或 Wayland 环境可能无法捕获按住/松开事件，应先确认实际键盘后端可用。

### 4.2 结束遥操作

```bash
ros2 service call /lekiwi/stop_teleop std_srvs/srv/Trigger '{}'
```

等待状态中的 `task.pid` 变为 `null` 再启动采集。纯遥操作不能用采集的 N/R/Q 退出，应使用 `stop_teleop`；在终端 A 按 Ctrl+C 会关闭整套真机启动链路。

> `start_teleop`、`start_recording`、`start_policy` 已经启动任务并切换控制来源。不要在后面补调 `use_teleop`、`use_record`、`use_policy`，否则会停止刚启动的受管理任务。切换任务应先调用对应的 `stop_*`，等旧任务退出后再调用新的 `start_*`。

## 5. 数据采集

### 5.1 修改采集参数

编辑 [runtime.json](ros2_ws/config/runtime.json)，保留设备字段，按需修改：

| 参数 | 当前默认值 | 含义 |
|---|---|---|
| `episodes` | `10` | 本次会话最多保存多少条演示；重录、空条目不计数 |
| `episode_time_s` | `30.0` | 每条演示最长秒数，可用 N 提前结束 |
| `reset_time_s` | `10.0` | 条间人工复位时间，不录制，可用 N 提前结束 |
| `fps` | `25` | 相机和数据采样频率 |
| `follow_hz` | `60` | 主臂读取和目标发送频率，须不低于 `fps` |
| `control_hz` | `60` | host 串口控制频率 |
| `task` | `"实时遥操演示"` | 数据中的任务描述，应改成与实际演示一致的说明 |
| `dataset_repo_id` | `"local/lekiwi_wrist_demo"` | 数据集逻辑名称；本地采集不要求上传 Hub |
| `dataset_root` | `/home/liushuo/Lekiwi/data/lekiwi_wrist_demo` | 本地数据保存目录 |

例如改为 50 条、每条最长 45 秒、复位 15 秒，只需要将原配置中的这三个字段改为以下值；不要用片段覆盖整份 JSON：

```json
{
  "episodes": 50,
  "episode_time_s": 45.0,
  "reset_time_s": 15.0
}
```

复位阶段仍可通过主臂和键盘手动控制，需要人恢复机械臂姿态和场景；`reset_time_s` 不会自动让机械臂回位。正常录满最后一条后不再执行条间复位。

**当前入口不支持向已有目录追加数据。** 每次新采集会话都必须选择一个尚不存在的 `dataset_root`，即使已有目录是空目录也会报错。不要提前创建最终数据目录，程序会创建。

再次采集时，可以把这两项一起改成新的名称，其他字段保留：

```json
{
  "dataset_repo_id": "local/lekiwi_wrist_demo_v2",
  "dataset_root": "/home/liushuo/Lekiwi/data/lekiwi_wrist_demo_v2"
}
```

已有 front 数据不会自动改名为 wrist 数据，也不会混入新的单腕部相机目录。

### 5.2 启动采集

确认旧任务已退出后执行：

```bash
ros2 service call /lekiwi/start_recording std_srvs/srv/Trigger '{}'
```

日志出现 `Recording ready`、`Recording episode 1/...` 后开始采集，没有额外按键启动第一条的步骤。机械臂与底盘控制方式与纯遥操作相同。

### 5.3 分段、重录和结束按键

| 按键 | 作用 |
|---|---|
| `N` 或 `→` | 提前结束当前条，先保存再进入复位；复位时再按可提前结束间隔、开始下一条 |
| `R` 或 `←` | 丢弃尚未保存的当前条，复位后重录；复位期间忽略 R，已经保存的条目保留 |
| `Q` 或 `Esc` | 结束整个采集会话，保存未被丢弃的有效数据并收尾 |

N/R/Q 大小写都接受，只作用于采集任务。每条录制结束后先保存成功，再进入人工复位。复位期间不写数据，R 不撤销已保存条目；保存期间按 N/R 不影响下一条，Q 会在当前保存完成后退出。

后台任务需要可用的桌面键盘监听；纯 SSH 下不要假定按键一定有效。无法捕获分段按键时，程序仍会按时长自动分段，也可以用服务停止。

### 5.4 用服务停止并等待保存

```bash
ros2 service call /lekiwi/stop_recording std_srvs/srv/Trigger '{}'
```

停止请求会立即收回采集控制权、将底盘速度指令归零；后台还要保存数据、编码视频和 finalize。等待日志出现 `Dataset finalized locally`，且状态中 `task.pid` 为 `null` 后，再开始新任务或训练。

默认数据结构：

```text
/home/liushuo/Lekiwi/data/lekiwi_wrist_demo/
├── meta/       # 元数据、统计与任务信息
├── data/       # 状态与动作数据
└── videos/     # 腕部相机视频
```

`observation.state` 与 `action` 均为 6 维机械臂/夹爪位置，不含底盘速度。旧 9 维数据和模型保留，与本版 6 维部署入口不兼容；新采集需要新的 `dataset_root`，并使用新数据训练。

图像特征为 `observation.images.wrist`，形状为 `(3, 240, 320)`。当前宽高固定在 [相机配置辅助模块](ros2_ws/runtime/lekiwi_runtime_config.py)，`runtime.json` 没有可直接修改的宽高字段。

## 6. ACT 训练

训练不需要机器人或 ROS 持续运行。采集完成并确认保存结束后，可以停止真机启动链路，再使用训练终端。

### 6.1 默认训练命令

```bash
bash /home/liushuo/Lekiwi/ros2_ws/scripts/train_act.sh \
  --trackio.enable=false
```

脚本会激活 `lerobot` 环境，从 `runtime.json` 读取 `dataset_repo_id` 和 `dataset_root`，使用 ACT、CUDA 和 PyAV。默认 batch size 为 8，训练总步数为 100000，输出为：

```text
/home/liushuo/Lekiwi/outputs/lekiwi_wrist_act
```

`--trackio.enable=false` 关闭训练日志服务。脚本已有的 `--policy.push_to_hub=false` 只关闭模型发布，不等于关闭 Trackio 日志同步；需要保留本地 Trackio 仪表盘时，可改用 `--trackio.push_to_hub=false`。

若真机启动时选择了另一份运行配置，训练也读取同一份文件：

```bash
LEKIWI_RUNTIME_CONFIG=/实际路径/runtime.json \
  bash /home/liushuo/Lekiwi/ros2_ws/scripts/train_act.sh \
  --trackio.enable=false
```

默认 ResNet 视觉骨干首次训练可能需要下载 ImageNet 预训练权重。

### 6.2 自定义训练示例

新实验如果沿用已存在的输出目录会报错，应换一个新目录。例如训练 50000 步、每 5000 步保存一次：

```bash
bash /home/liushuo/Lekiwi/ros2_ws/scripts/train_act.sh \
  --steps=50000 \
  --batch_size=8 \
  --policy.optimizer_lr=1e-5 \
  --policy.optimizer_lr_backbone=1e-5 \
  --policy.optimizer_weight_decay=1e-4 \
  --policy.chunk_size=100 \
  --policy.n_action_steps=100 \
  --save_freq=5000 \
  --log_freq=100 \
  --num_workers=4 \
  --output_dir=/home/liushuo/Lekiwi/outputs/lekiwi_wrist_act_v2 \
  --job_name=lekiwi_wrist_act_v2 \
  --trackio.enable=false
```

命令末尾的参数会覆盖 [train_act.sh](ros2_ws/scripts/train_act.sh) 中对应的默认值；也可以直接编辑脚本修改常用默认值。

### 6.3 训练参数与含义

| 参数 | 当前默认值 | 含义 |
|---|---|---|
| `--steps` | `100000` | 小批次训练循环总次数；默认梯度累积为 1 时等于优化器更新次数 |
| `--batch_size` | `8` | 每个数据并行进程每步使用的样本数，增大会增加显存需求 |
| `--policy.optimizer_lr` | `1e-5` | ACT 非视觉骨干参数的学习率 |
| `--policy.optimizer_lr_backbone` | `1e-5` | ResNet 视觉骨干的学习率 |
| `--policy.optimizer_weight_decay` | `1e-4` | AdamW 权重衰减，用于正则化 |
| `--policy.chunk_size` | `100` | 一次预测多少步动作 |
| `--policy.n_action_steps` | `100` | 推理时连续执行多少步后重新预测，必须不大于 `chunk_size` |
| `--save_freq` | `20000` | 每多少训练步保存 checkpoint，最后一步也会保存；≤0 时只在最后保存 |
| `--log_freq` | `200` | 每多少训练步输出指标；≤0 时关闭周期指标 |
| `--num_workers` | `4` | 数据加载子进程数，不是 GPU 数量 |
| `--seed` | `1000` | 模型初始化、数据顺序等随机种子 |
| `--accelerator.gradient_accumulation.steps` | `1` | 累积多少个小批次后更新一次权重 |
| `--dataset.eval_split` | `0.0` | 按演示条目留出的验证数据比例，0 表示不留出 |
| `--eval_steps` | `0` | 每多少步计算验证 loss，0 表示关闭 |
| `--env_eval_freq` | 脚本设为 `0` | 仿真环境评估频率；本项目默认关闭 |
| `--output_dir` | `/home/liushuo/Lekiwi/outputs/lekiwi_wrist_act` | 本次训练输出目录 |
| `--job_name` | `lekiwi_wrist_act` | 本次训练任务名称 |

学习率应使用 `--policy.optimizer_lr` 等 ACT 参数。当前新训练默认启用 policy preset，直接修改顶层 `--optimizer.lr` 可能被预设覆盖。ACT 默认没有学习率调度器。

25 FPS 下，`chunk_size=100` 表示预测约 4 秒的动作。如果 `n_action_steps=25`，则预测 100 步，只执行前 25 步，然后重新预测。缩短执行步数会增加模型推理频率。

训练没有 `--dataset.fps` 参数，时间步来自数据集元数据。修改 `runtime.json` 不会改变旧数据的 FPS，也不会自动重采样旧数据；同一模型的采集与推理应保持相同 FPS。

### 6.4 steps 与 epoch 的区别

`episodes` 控制采集条数，`steps` 控制训练次数，`epoch` 表示大约遍历训练集多少遍。

单卡近似换算：

```text
epoch ≈ steps × batch_size ÷ 训练集帧数
```

例如恰好采集 10 条、每条 30 秒、25 FPS，约 7500 帧；100000 步、batch size 8 约为：

```text
100000 × 8 ÷ 7500 ≈ 106.7 epoch
```

实际按训练日志中的训练集帧数计算，提前结束、丢弃演示或留出验证集都会影响帧数。`chunk_size` 不乘进这个公式。

本版 `steps` 统计小批次循环次数。梯度累积为 K 时，优化器更新次数约为 `steps / K`，epoch 公式不再乘 K。数据并行时，公式中再乘不同数据分片的进程数；有效更新 batch 为 `batch_size × 数据并行进程数 × K`。

### 6.5 可选的离线验证

默认训练不计算验证集 loss。需要时，同时设置 `--dataset.eval_split` 和 `--eval_steps`。以下示例使用一个新的训练输出目录：

```bash
bash /home/liushuo/Lekiwi/ros2_ws/scripts/train_act.sh \
  --dataset.eval_split=0.1 \
  --eval_steps=1000 \
  --output_dir=/home/liushuo/Lekiwi/outputs/lekiwi_wrist_act_eval \
  --job_name=lekiwi_wrist_act_eval \
  --trackio.enable=false
```

这表示按任务留出约 10% 的演示条目，每 1000 步计算验证 loss。验证按 episode 划分，不随机拆散同一条演示的帧；10 条同一任务会留出 1 条。验证 loss 不等于真机任务成功率。

### 6.6 Checkpoint 与断点续训

例如每 5000 步保存时：

```text
/home/liushuo/Lekiwi/outputs/lekiwi_wrist_act/
└── checkpoints/
    ├── 005000/
    │   ├── pretrained_model/
    │   │   ├── model.safetensors
    │   │   ├── config.json
    │   │   └── train_config.json
    │   └── training_state/
    └── last -> 最新数字目录
```

`pretrained_model` 用于部署；完整断点恢复还依赖同级的 `training_state`。

从默认训练目录恢复，直接使用训练入口，避免脚本默认参数覆盖 checkpoint 配置：

```bash
source /home/liushuo/miniconda3/etc/profile.d/conda.sh
conda activate lerobot
cd /home/liushuo/Lekiwi

lerobot-train \
  --config_path=/home/liushuo/Lekiwi/outputs/lekiwi_wrist_act/checkpoints/last/pretrained_model/train_config.json \
  --resume=true \
  --trackio.enable=false
```

若原计划为 100000 步，想延长到 150000 步，则执行：

```bash
lerobot-train \
  --config_path=/home/liushuo/Lekiwi/outputs/lekiwi_wrist_act/checkpoints/last/pretrained_model/train_config.json \
  --resume=true \
  --steps=150000 \
  --trackio.enable=false
```

150000 是累计目标：已完成 100000 步时，只再训练 50000 步。若训练输出使用 `lekiwi_wrist_act_v2`，恢复路径也要对应修改。

完整 resume 会恢复优化器状态；不要把 `--policy.path` 权重加载当作完整续训，也不要假定在 resume 时追加新的学习率参数就能覆盖恢复后的优化器学习率。

## 7. ACT 策略推理

### 7.1 填写模型路径

编辑 `runtime.json`，保留其他字段，将对应三项改为实际值：

```json
{
  "policy_path": "/home/liushuo/Lekiwi/outputs/lekiwi_wrist_act/checkpoints/last/pretrained_model",
  "policy_device": "cuda",
  "policy_duration_s": 60
}
```

| 参数 | 含义 |
|---|---|
| `policy_path` | 实际存在的本地 `pretrained_model` 目录，不能只填训练输出根目录或单个权重文件 |
| `policy_device` | 推理设备，当前使用 `cuda`；改为 `cpu` 时需确认能达到所需频率 |
| `policy_duration_s` | 策略控制循环秒数，不含模型加载、连接和回位时间；≤0 时不设循环时限 |

仓库初始 `policy_path` 为空，训练后必须填写。如果使用了 `lekiwi_wrist_act_v2` 输出目录，这里也要指向那个目录。

当前入口只支持 ACT，部署前会校验图像名称和尺寸。模型应使用 `observation.images.wrist`、`(3,240,320)` 的图像特征，并保持关节、夹爪标定及 FPS 与采集一致。旧 front 模型不能只通过修改路径直接用于 wrist 配置。

### 7.2 启动推理

如果训练期间关闭了主控，先按第 3 节在终端 A 重新启动 `start.sh real`，并在终端 B 加载 ROS 环境。确认连接正常、旧任务已退出后：

```bash
ros2 service call /lekiwi/start_policy std_srvs/srv/Trigger '{}'
```

查看状态和推理日志确认模型成功运行。提前结束推理：

```bash
ros2 service call /lekiwi/stop_policy std_srvs/srv/Trigger '{}'
```

### 7.3 回位与底盘零速度的含义

采集和 ACT 执行时，底盘由键盘独立控制；底盘速度不保存到训练数据，也不由模型预测。松键、停止任务或回位时底盘零速。

策略正常达到运行时长后，默认尝试让机械臂和夹爪回到本次部署连接时记录的初始姿态。模型只输出 6 项关节目标，执行时与独立的键盘底盘命令合成完整车体指令；机械臂回位期间底盘停止。

该过程不要求底盘回到出发地点，项目没有提供底盘定位或位置回原点功能。正常回位仍依赖有效观测和硬件通信，不能只根据程序结束判断机械臂物理到位。

`stop_policy`、切换控制来源或急停会立即收回策略控制权，不继续后台自动回位。采集条间的人工复位也与这里的策略结束回位不同。

## 8. 状态、日志与停止操作

### 8.1 状态检查

```bash
ros2 topic echo /lekiwi/status --once
```

持续查看时去掉 `--once`。常用字段：

| 字段 | 含义 |
|---|---|
| `host_connected` | 是否有新鲜主控观测 |
| `mode` | 当前控制来源，通常为 ros、teleop、record 或 policy |
| `estop` | 软件急停是否锁定 |
| `task.pid` | 后台任务进程；退出后为 `null` |
| `task.stopping` | 是否正在停止和收尾 |
| `task.last_exit` | 已结束任务的退出码，通常 0 为正常结束 |
| `task.log` | 当前或最近任务日志的绝对路径 |

`mode=ros` 不一定表示后台已退出，应同时确认 `task.pid=null`。任务启动服务成功也不代表硬件或模型已就绪；失败原因通常在日志中。

### 8.2 查看任务日志

服务回复和 `task.log` 会给出准确日志路径，可以复制该路径给 `tail`。也可以选择最新采集日志：

```bash
task_log=$(ls -t /home/liushuo/Lekiwi/logs/tasks/record-*.log | head -n 1)
tail -n 100 -f "$task_log"
```

纯遥操作将 `record-*.log` 改为 `teleop-*.log`，策略推理改为 `policy-*.log`。按 Ctrl+C 只退出日志查看，不会停止任务。主控与桥接日志在终端 A。

采集日志包含 `Recording ready`、保存计数和 `Dataset finalized locally`。策略 INFO 级文字不保证显示，不能仅凭缺少某条提示判断模型启动失败，应结合状态、退出码和错误日志。

### 8.3 软件急停与释放

急停：

```bash
ros2 service call /lekiwi/estop std_srvs/srv/SetBool '{data: true}'
```

确认可以恢复后，释放急停：

```bash
ros2 service call /lekiwi/estop std_srvs/srv/SetBool '{data: false}'
```

释放后回到 ROS 模式，等待新指令，不会自动恢复旧任务。此服务是桥接层的软件控制仲裁；关闭整个主控会断连，不能视为机械臂继续保持原姿态。

退出整套系统时，先停止当前任务并等待收尾，再在终端 A 按 Ctrl+C。

## 9. 参数修改后如何生效

| 修改内容 | 生效方式 |
|---|---|
| `episodes`、`episode_time_s`、`reset_time_s`、`task`、数据名称和目录 | 停止旧任务、等退出，下次 `start_recording` 重新读取 |
| `leader_port`、`leader_id` | 下次遥操作/采集任务读取，不需要重启主控 |
| `policy_path`、`policy_device`、`policy_duration_s` | 停止旧推理，下次 `start_policy` 重新读取 |
| `robot_port`、`robot_id`、相机路径/启用列表/旋转/预热、`fps`、`host_duration_s`、`max_relative_target_degrees` | 停止任务并重启终端 A 的真机启动链路 |
| 整份运行配置的路径 | 用 `start.sh real /实际路径/runtime.json` 重新启动；训练同步设置 `LEKIWI_RUNTIME_CONFIG` |
| 训练步数、batch、学习率、输出目录等 | 在新训练命令末尾追加参数，或修改训练脚本默认值；完整续训优先读取 checkpoint 配置 |

运行中的任务不会实时重读 JSON。不要用 `ros2 param set ... task_config ...` 代替重新启动，当前主控和任务管理器没有相应的配置热切换逻辑。

其他常用运行参数：

| 参数 | 当前默认值 | 含义 |
|---|---:|---|
| `camera_warmup_s` | `20` | 主控相机启动后的预热时间 |
| `host_duration_s` | `3600` | 主控运行秒数；到时整套启动链路会退出，应覆盖预计采集/推理时长 |
| `max_relative_target_degrees` | `10.0` | 每次机械臂目标与当前位置的最大角度差，不是总关节活动范围 |

## 10. 模拟、测试与参考

不接硬件时可以运行模拟模式：

```bash
bash /home/liushuo/Lekiwi/ros2_ws/scripts/start.sh mock
```

模拟使用合成双摄图像，与真机 wrist 单摄配置独立，不要求连接前置相机，默认禁用任务启动服务。

运行项目测试：

```bash
bash /home/liushuo/Lekiwi/ros2_ws/scripts/test.sh
```

验证记录（2026-12-10）：修复后的代码通过了 140 项项目测试，以及合成腕部视频保存/回读和官方回位报文经过桥接的无硬件检查；本地缺少真实 ROS 环境并受套接字沙箱限制，相关 ROS/传输集成检查未完成。这些结果不代表 Linux 真机采集、CUDA 训练或真实 ACT 部署已验证成功，需在实际设备完成检查。

使用本项目时，通过这里的启动脚本和 ROS 任务服务操作。直接运行官方 `examples/lekiwi` 示例会使用另一套默认参数和连接方式，可能绕过本项目仲裁并争抢观测端口。

更多说明：

- [ROS 接口与桥接说明](ros2_ws/README.md)
- [运行配置字段说明](ros2_ws/config/runtime.json.填写说明.md)
- [LeRobot 安装、固定版本与升级说明](ros2_ws/UPGRADE_LEROBOT.md)
- [官方 LeKiwi 文档](https://huggingface.co/docs/lerobot/main/en/lekiwi)
