# 统一修复与遥操目标（2026-12-12）

操作目标：SO101 主臂直接控制从臂关节和夹爪；W/S、A/D、Z/X 键盘独立控制底盘，松键零速。采集官方 LeRobotDataset v3.0 数据用于 ACT：**只保存 6 维机械臂状态、6 维机械臂目标动作和已配置的相机图像，不保存任何底盘速度。** ACT 只学习机械臂，推理时底盘继续由键盘控制；键盘后端不可用时发送底盘零速。数据中的夹爪是 0～100，其余旋转关节用度；ROS 接口的旋转关节用弧度。

本项目配置：单 wrist 相机 YUYV，320×240 / 180°，25 FPS；front 保持关闭。设备路径和数据目录保留原机器配置。

## 跟随与采集频率

直接发送主臂读数，从第一条有效目标开始跟随，不增加启动追赶、插值或等待两臂到位。`control_hz=60` 控制 host 串口循环，`follow_hz=60` 控制采集/遥操循环；相机和数据保存使用项目原有的 `fps`，`observation_hz` 控制观测发送频率。60 Hz 是目标调度频率，16.7 ms 是循环周期，不等于端到端物理延迟；实际需查看日志并在真机测量。

原来的两个项目将 `max_relative_target_degrees` 从 10 改为 180，减少每次目标钳位导致的追赶；LSX 保持原来的 180。此字段限制目标与实测角度的相对差值，不替代舵机标定范围。没有改动舵机 EEPROM 标定。

## 本次修复

1. **旧移动指令**：指令必须携带来源时间并通过时效检查；host 恢复运行后拒绝队列中过期的指令。桥接观测超时时收回任务控制权、发送底盘零速，恢复观测后需要重新启动任务。
2. **上电旧关节目标**：开启力矩前，将机械臂实际位置逐电机写入目标寄存器并回读确认；写入或回读失败不进入开启力矩步骤。这一步用于防止舵机上电奔向上次目标，没有缓慢追赶动作。
3. **缺失机械臂电机时的停车**：打开串口后先尝试逐轮零速确认，再进行所有电机的握手检查。个别电机异常不能跳过其他轮子的停车尝试；启动失败清理已连接的相机和串口，必要时尝试关闭轮子力矩。
4. **旧观测伪装新鲜**：按源头采样时间判断完整状态/图像数据的新鲜度；排队的数据在刚收到时也可能已经过期，不能刷新有效时间。`observation_timeout_s=0.5` 是完整观测有效期。
5. **低帧率数据时间压缩**：保持官方固定 FPS 的 v3 写入方式。采样遗漏整帧时间槽时清空当前条并报错结束，要求检查负载或降低 FPS 后重采；已保存的其他条保留。Q、Ctrl+C 或异常退出不能把该条当作有效片段抢救保存。N/R/Q 和正常复位逻辑继续保留。
6. **相对配置路径**：在子进程切换工作目录前固定配置、运行脚本和日志路径，保留虚拟环境解释器路径。项目目录含空格、相对 `--config` 都可正确启动。

host、ROS bridge 和任务客户端使用同一台 Linux 电脑的单调时钟与启动标识验证消息。**整套进程需全部停止后重新启动，不能混跑修改前的 host、bridge 或客户端。** 这套封装的客户端地址为 `127.0.0.1`；跨电脑传输或原始旧版协议会被拒绝，不能直接把地址改为另一台电脑 IP。官方直连 SO101 遥操依然是另一种可用接法，但不要让它和本项目主控同时占用同一串口。

## 数据与 ACT

采集仍调用所附官方 LeRobot 的 v3 writer，结束时执行 `finalize()`。数据集包括 `meta/info.json`（`codebase_version: v3.0`）、`meta/tasks.parquet`、`meta/episodes/`、`data/` 和每台已配置相机的 `videos/`。只配置 wrist 时不生成 front 特征；双相机项目保留 front 和 wrist。

训练特征固定如下：

| 特征 | 内容 |
|---|---|
| `observation.state` | 6 项从臂实际位置 |
| `action` | 6 项主臂目标位置 |
| `observation.images.<相机名>` | 当前配置中的相机图像 |

两个 6 维向量顺序均为 `arm_shoulder_pan.pos`、`arm_shoulder_lift.pos`、`arm_elbow_flex.pos`、`arm_wrist_flex.pos`、`arm_wrist_roll.pos`、`arm_gripper.pos`。`x.vel`、`y.vel`、`theta.vel` 只用于运行时键盘底盘控制，不进入模型输入或输出。底层完整车体指令仍包含 6 项关节目标和 3 项底盘速度，以便同时控制机械臂与底盘。

旧 9 维数据和旧 9 维模型与本版 6 维部署入口不兼容。本次不转换、不覆盖它们。开始新采集前，将 `dataset_root` 改成尚不存在的新目录，并配套修改 `dataset_repo_id`；训练使用新的输出目录，推理使用这套新数据生成的 6 维模型。相机名称、图像尺寸、关节顺序和标定也必须一致。

采集目录/数据集 ID 在 `ros2_ws/config/runtime.json` 的 `dataset_root`、`dataset_repo_id` 中设置。相对 `dataset_root` 以项目根目录为基准；训练脚本读取同一配置。已存在的数据目录需要换新路径，本次没有迁移或覆盖已有数据。`episodes` 为条数，`episode_time_s` 为每条最长时间，`reset_time_s` 为不写入数据的人工复位时间。修改 FPS 后应新建数据集，训练读取的是数据集自身的 FPS。

从项目根目录启动训练：

```bash
bash ros2_ws/scripts/train_act.sh --trackio.enable=false
```

例如另开一个输出目录，训练 50000 次更新：

```bash
bash ros2_ws/scripts/train_act.sh --steps=50000 --batch_size=8 \
  --policy.chunk_size=100 --policy.n_action_steps=100 \
  --output_dir="$PWD/outputs/act_50000" --trackio.enable=false
```

- `--steps`：训练更新次数，默认 100000，不是 epoch。
- `--batch_size`：每批样本数，默认 8，显存不足可减小。
- `--policy.chunk_size`：每次预测的动作长度，单位为数据集时间步；默认 100。
- `--policy.n_action_steps`：每次预测后执行的步数，不能大于 chunk_size。
- `--policy.optimizer_lr`：ACT 主优化器学习率；默认 1e-5。
- `--save_freq`：checkpoint 保存间隔；默认 20000 步。

命令末尾参数覆盖脚本默认值。完整标定、启动服务和采集命令见 [操作说明](../ros2_ws/README.md)。训练机需要项目对应的 LeRobot Python ≥3.12 环境及 training/dataset 依赖；ROS Humble 的 Python3.10 与其分开。

当前官方格式依据：[LeRobotDataset v3.0](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)；官方直接遥操依据：[LeKiwi](https://huggingface.co/docs/lerobot/main/en/lekiwi)。本次保持所附 LeRobot 版本，没有重新下载整个上游 main。

## 本地验证范围

本次使用合成相机和虚拟时钟，实际调用所附 v3 writer 写入、`finalize()` 后读取 H.264 图像和 6 维状态/动作，再完成 ACT 的 CPU 前向、反向及一次优化器更新。正常 1 秒演示发送 60 次完整车体指令，其中键盘底盘速度为非零，保存本项目配置的 25 帧且数据向量保持 6 维。模拟每次控制阻塞 100 ms 时，当前条被清空并报错，未保存失真的演示。这些检查不包含真实机器人、ROS 真机链路或 GPU 训练，不证明模型已学会实际任务。

详细测试范围与限制见 [验证记录](verification-unified-2026-12-12.md)。
