# ManiWays Inference

ManiWays 保留原有三相机观测、A028-K4 推理接口和零动作 mock 模型实现，并将机器人控制从 Jetson 分离到 Panda2018。

## 分布式拓扑

| 设备 | 地址 | 职责 |
| --- | --- | --- |
| RTX 3090 | 192.168.50.57 | VLA HTTP 推理服务，端口 8000 |
| Jetson | 192.168.50.72 / 192.168.8.103 | 三路 ZED、观测管理、VLA 客户端、动作调度 |
| Panda2018 | 192.168.8.101 / 172.16.0.5 | 机器人 HTTP 服务、libfranka、轨迹生成、安全监控 |
| Franka Control Box | 172.16.0.50 | 通过 FCI 与 Panda2018 连接 |

Jetson 通过 192.168.8 网段访问 Panda2018 的端口 9000。Panda2018 经独立 172.16.0 网段访问 Franka Control Box。不要把 Robot Server 地址与 Control Box 的 FCI 地址混用。

```text
RTX 3090 :8000 <-- JSON/images -- Jetson -- JSON/actions --> Panda2018 :9000
                                                            |
                                                            | libfranka / FCI
                                                            v
                                                Franka Control Box 172.16.0.50
```

所有 HTTP 服务仅用于可信隔离网络。服务没有认证或加密，应在防火墙中只允许对应设备访问端口 8000 和 9000。

## 目录职责

- `server/`：RTX 3090 上的 VLA 推理服务和现有预处理、模型实现。
- `jetson/`：相机采集、观测、推理客户端、动作缓冲和 Panda2018 HTTP 客户端。
- `robot/`：Panda2018 HTTP 机器人服务以及迁移后的全部 Franka C++ 文件。
- `dashboard/`：Jetson 侧 FastAPI 操作员控制台；默认只读，复用现有 RobotClient、验证和确认流程。
- `config/`：三端共享的网络、相机、模型和机器人配置。

## Jetson Web 控制台

`dashboard/` 提供机器人状态、七关节位置、单关节位移目标预览、验证结果和 JSONL 审计记录。控制台默认不会发送 `/action`；物理执行必须同时满足 Panda2018 `hardware --enable-motion`、控制台 `--enable-motion` 和操作员准确输入 `EXECUTE`。控制台复用现有 Panda2018 安全接口并在确认后重新读取状态、重新验证；也会拒绝并发、过期和未验证计划。

安全只读启动：

```bash
python3 -m dashboard --host 0.0.0.0 --port 8080
```

Jetson 部署、防火墙、SSH 转发、显式运动启用和 mock 集成测试详见 [`dashboard/README.md`](dashboard/README.md)。HTTP 服务没有认证，加密或公网暴露前必须实施访问控制。

## 配置

`config/network.yaml` 保存完整拓扑。三台设备都应使用仓库根目录的配置副本，实际地址偏离默认值时同步修改：

- `server_ip`: RTX 3090，默认 192.168.50.57
- `jetson_ip`: 192.168.50.72
- `robot_server_ip`: Panda2018，默认 192.168.8.101
- `robot_ip`: Franka Control Box，默认 172.16.0.50

`config/robot.yaml` 明确区分：

- `model_action_interval_s: 0.05`：A028-K4 动作语义间隔，仅用于校验模型元数据，不传给控制器。
- `trajectory_duration_s: 0.5`：Panda2018 实际执行一个关节增量所用的最短安全时长。

这避免把模型的 20 Hz 间隔误当作可以被 libfranka 执行的 0.05 秒五次多项式轨迹。Jetson 每轮仍只消费模型 horizon 的第一步并重新规划，因此有效控制频率由采集、推理、网络和轨迹时长共同决定。不得为匹配 20 Hz 而绕过 C++ 的 0.5 到 10 秒轨迹时长限制。

`hardware_min` 和 `hardware_max` 必须按现场机型和风险评估显式填写。默认 `null` 会阻止 read-only/hardware 控制器启动。不要直接使用模拟关节范围。

## 安装

公共 Python 环境只增加标准库 HTTP 客户端/服务端，不需要 FastAPI、Flask 等额外服务依赖：

```bash
conda env create -f environment.yml
conda activate maniways
python -c "import cv2, numpy, yaml; print(cv2.__version__)"
```

真实相机仅在 Jetson 额外安装与 JetPack 匹配的 ZED SDK 和 `pyzed`。合成相机模式不需要 ZED SDK。

## Panda2018 C++ 构建

Panda2018 端使用 CMake 3.16+ 和 C++17。默认只构建不依赖 libfranka 的模拟控制器：

```bash
cmake -S . -B build -DWITH_FRANKA=OFF
cmake --build build --target franka_controller -j4
```

真实机读取/控制使用现有 libfranka，不修改 ROS 或 libfranka 安装：

```bash
cmake -S . -B build \
  -DWITH_FRANKA=ON \
  -DFRANKA_DIR=/opt/ros/noetic/lib/x86_64-linux-gnu/cmake/Franka
cmake --build build --target franka_controller read_robot -j4
```

若 `FrankaConfig.cmake` 位置与上述路径一致，`-DFRANKA_DIR` 可省略。不要使用 Jetson 的旧 C++ 控制器路径；Franka 源码已全部位于 `robot/`。

## 安全模式

Panda2018 机器人服务支持：

- `mock`（默认）：纯 Python 模拟，允许模拟状态更新；不连接 Franka。
- `read-only`：连接 libfranka，只回答状态；不执行控制动作。需要构建 `WITH_FRANKA=ON`。
- `dry-run`：仅执行与 C++ 一致的有限值、关节范围、增量、时长和状态检查；不连接硬件、不改变状态。
- `hardware`：连接 libfranka，但必须同时传入 `--enable-motion`。启动配置仍需有效的 hardware limits。

C++ 继续保留以下检查：

- 每个关节增量不超过 `max_delta_rad`，且配置不得超过 0.02 rad；
- 起始和目标位置都在配置关节范围内；
- 轨迹时长在 0.5 到 10 秒内；
- 硬件起始观测与命令位置偏差不超过 0.005 rad；
- 实时过程中的实际位置与期望位置偏差不超过 0.02 rad。

服务器还在网络动作执行前检查 `expected_q`，偏差超过 `expected_state_tolerance_rad` 时拒绝动作。Jetson 使用本机 `time.monotonic()` 只测量 HTTP 请求往返时间，不比较 Jetson 与 Panda2018 的 wall-clock。Panda2018 使用服务端 `time.monotonic()` 对状态快照和一次性验证命令执行 `max_age_s` 过期检查，因此跨设备时钟偏移不影响状态有效性。当前未实现环境碰撞检测、完整动力学验证或独立看门狗。网络断开、进程退出和软件 dry-run 不能替代急停。

## 机器人 HTTP API（9000）

- `GET /state`：返回实测 `q`、期望 `q_d`、最后指令 `q_command`、服务器模式、时间戳和运动使能状态。
- `GET /status` 或 `/health`：返回控制器状态、已执行动作数和运行时间。
- `POST /validate`：检查 `action`、`duration_s`、`expected_q` 和 `state_id`，不运动。目标关节始终从指定快照计算，并返回权威 `target_q`。
- `POST /action`（兼容 `/move`）：执行或模拟动作。必须携带 `expected_q`、`state_id` 和 `/validate` 返回的一次性 `command_id`；`read-only`/`dry-run` 只返回校验结果。

动作 JSON 示例：

```json
{
  "action": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  "duration_s": 0.5,
  "expected_q": [0.0, 0.0, 0.0, -1.5, 0.0, 1.5, 0.0]
}
```

`POST /validate` 还必须包含由 `GET /state` 返回的 `state_id`，例如：

```json
{
  "action": [0.001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  "duration_s": 0.5,
  "expected_q": [0.0, 0.0, 0.0, -1.5, 0.0, 1.5, 0.0],
  "state_id": "42"
}
```

## 无物理运动测试

在任一开发电脑仓库根目录执行：

```bash
cmake -S . -B build -DWITH_FRANKA=OFF
cmake --build build --target franka_controller -j4
python3 -m unittest discover -s tests -v
```

测试使用随机本地端口，启动 mock 推理服务和 mock Panda2018 服务，经过相机合成、观测、8000 推理协议、动作校验和 9000 机器人协议。没有任何真实运动。RTX 检查点未挂载时，仅依赖完整检查点的契约测试会跳过。

## 各设备启动

### 1. RTX 3090（192.168.50.57）

```bash
cd ManiWays_Inference
conda activate maniways
python3 -m server.inference_server
```

RTX 的 `config/model.yaml` 当前启用 A028-K4 RDT。若需零动作集成测试，可显式切换为 mock；RDT 模式不会回退到标准 RDT。

### ManiWays A028-K4 runtime

仓库内的 `maniways_rdt.runtime:create_runtime` 是该检查点的专用实现。它完整实例化 `posterior`、`prior` 和 `style_projection`，并对 safetensors 执行 `strict=True` 加载；两份检查点都包含 400 个总权重键，其中 76 个 body-style 自定义键。标准 `RDTRunner` 不能替代此 runtime。

RTX 上已安装的公共 RDT 骨干源码位于 `/home/tiers/RoboticsDiffusionTransformer`，并在 `config/model.yaml` 中配置为：

```yaml
implementation:
  module: maniways_rdt.runtime
  factory: create_runtime
  source_path: /home/tiers/RoboticsDiffusionTransformer
```

加载验证（必须在 `maniways` Conda 环境执行）：

```bash
python -m unittest tests.test_pipeline.Pipeline.test_rdt_loads_verified_runtime -v
```

真实推理接口 `predict_normalized(...)` 返回有限值数组，形状固定为 `(64, 8)`。检查点缺失、400 键严格匹配失败、76 个自定义键数量错误或输出形状错误都会拒绝启动。Dashboard 选择 RDT 后，RTX 服务只需重启，不需要修改为官方 RDT 模块。

### 2. Panda2018（192.168.8.101 / 172.16.0.5）

先启动最安全的 mock 端到端联调：

```bash
cd ManiWays_Inference
conda activate maniways
python3 -m robot.robot_server --mode mock
```

只读硬件状态（不运动）：

```bash
cmake -S . -B build -DWITH_FRANKA=ON \
  -DFRANKA_DIR=/opt/ros/noetic/lib/x86_64-linux-gnu/cmake/Franka
cmake --build build -j4
python3 -m robot.robot_server --mode read-only
```

不连接机器人、仅测试网络动作与安全限制：

```bash
python3 -m robot.robot_server --mode dry-run
```

物理运动必须经过独立风险评估后显式启动，且 Jetson 必须传入 `--motion`：

```bash
python3 -m robot.robot_server --mode hardware --enable-motion
```

只有完成网络、FCI、实时内核、急停、负载、碰撞参数、限位、动作方向和低速验证后才能使用该命令。

### 3. Jetson（192.168.50.72 / 192.168.8.103）

合成相机连接真实网络服务，机器人仍为 mock：

```bash
cd ManiWays_Inference
conda activate maniways
python3 -m jetson.vla_client --steps 3
```
camera detect
```python
python3 - <<'PY'
import pyzed.sl as sl
for cam in sl.Camera.get_device_list():
    print(cam.serial_number, cam.camera_state, cam.camera_model)
PY
```

启用三路真实 ZED：

```bash
python3 -m jetson.vla_client --cameras --steps 5
```

先验证动作但不运动：

```bash
python3 -m jetson.vla_client --cameras --dry-run --steps 1
```

仅在 Panda2018 已处于 hardware/`--enable-motion` 后，物理执行需二次显式确认：

```bash
python3 -m jetson.vla_client --cameras --hardware --motion --steps 1
```

即使 Panda2018 是 hardware 模式，Jetson 未传 `--motion` 时也只调用 `/validate`。

单机完整 mock 测试可分别启动三个进程，或使用 `--local` 连接本机端口 8000 和 9000：

```bash
# 终端 1
python3 -m server.inference_server
# 终端 2
python3 -m robot.robot_server --mode mock
# 终端 3
python3 -m jetson.vla_client --local --steps 3
```

## VLA 协议与模型

Jetson 继续向 `POST /infer` 发送 `id`、`instruction`、7 关节 `q`、三视角 Base64 JPEG、`camera_metadata`、`task_id` 和两帧 `image_history`（相隔一个控制周期；任务首帧的历史为 `null`）。`--instruction` 默认取 `config/model.yaml` 的 `instruction`，启动时与推理服务 `GET /status` 核对。服务返回 1 到 64 个 `joint_delta_rad` 动作以及 `horizon`、`action_interval_s`、`joint_order` 和模型模式。Jetson 校验请求 ID、动作维度、有限值、单关节增量、观察时效和模型动作间隔。

A028-K4 的语言、视觉、归一化和检查点约束仍由 `server/vla_model.py` 与 `server/preprocessing.py` 实现；本次重构没有替换模型实现。`config/model.yaml` 默认的 mock 模式不加载 GPU 权重，`rdt` 模式只接受已验证的 ManiWays 专用 runtime。

### 闭环时间线

- 控制器通过 `GET /trajectory/closed-loop-status` 报告已接收/已执行的步数与窗口、剩余时长和已完成的窗口 ID。
- 剩余时长不大于 `max(closed_loop_prefetch_steps × 周期, 1.25 × 实测延迟)` 且机器人已经开始执行时，才采集下一次观测。
- 预测以绝对目标保存。交接时丢弃已过期的步，其余目标值不变，再换算为相对队尾的增量。
- 观测超过 `closed_loop_max_observation_age_s`、回复与请求不符、队列已满或控制器已停止时，不再下发新窗口。
- 人工确认后会开始新任务，重新取观测并重新推理；确认前的预测只作预览。
- 轨迹从 `q_d` 起算并检查整条插值曲线。`q_d` 在校验后变化超过 1e-5 rad 时必须重新校验。
- 闭环尚不支持夹爪：带夹爪列的窗口会被 robot server 拒绝。

`robot/` 的控制器协议已变化，更新后必须在 Panda2018 重新编译 `franka_controller`。

## 独立单关节运动测试

`robot.motion_test` 只使用 Panda2018 Robot Server，不启动相机，不访问 RTX 3090，也不会调用 VLA。它先读取实际关节状态，再生成只移动一个关节的增量命令。

先在 Panda2018 启动所需模式。默认联调用 mock，真实机只读检查使用 read-only：

```bash
# Panda2018：无硬件模拟
python3 -m robot.robot_server --mode mock

# Panda2018：读取真实状态，不运动（需先构建 WITH_FRANKA=ON）
python3 -m robot.robot_server --mode read-only
```

在 Jetson、Panda2018 或运维电脑上运行 dry-run。未传 `--execute` 时只调用 `/state` 和 `/validate`，不会调用 `/action`：

```bash
python3 -m robot.motion_test --joint 1 --displacement 0.001
```

输出包含真实的当前七个关节、单关节增量、轨迹时长和建议目标。程序检查服务器模式、控制器状态、运动许可、状态时间戳与请求耗时、有限值、增量上限、关节范围和 0.5 至 10 秒轨迹约束。可显式指定时长：

```bash
python3 -m robot.motion_test --joint 2 --displacement -0.002 --duration 0.5
```

连接 Jetson 默认地址以外的服务时使用：

```bash
python3 -m robot.motion_test --host 192.168.8.101 --port 9000 --joint 1 --displacement 0.001
```

### 真实运动确认

只有现场风险评估完成后，Panda2018 才可启动硬件模式：

```bash
python3 -m robot.robot_server --mode hardware --enable-motion
```

测试客户端必须显式添加 `--execute`：

```bash
python3 -m robot.motion_test --joint 1 --displacement 0.001 --duration 0.5 --execute
```

程序会再次读取状态，并检查服务器必须为 hardware、Panda2018 必须返回 `motion_enabled: true`。客户端不再对两个不同机器人采样的 target 使用固定误差比较；验证请求携带同一次 `/state` 的 `q` 和 `state_id`，Robot Server 从该缓存快照计算权威目标。操作员确认后，脚本立即再次获取状态快照，检查新鲜度、模式和运动许可，按新快照重新验证，再发送 `/action`。操作员必须在终端准确输入 `EXECUTE`；输入为空、其他文本、EOF 或取消均不会发送 `/action`。服务端仍通过 `expected_q` 拒绝观测与命令之间变化过大的状态，并保留原有 C++ 关节范围、增量、轨迹、位置偏差及 libfranka 实时控制检查。

运动结束后脚本再次读取实际状态，逐关节打印执行前、目标和执行后位置，并要求最大位置误差不超过 `expected_state_tolerance_rad`。`mock` 和 `dry-run` 服务器也不能自动产生真实运动；自动化测试只运行默认 dry-run 路径。

## RTX 到 Panda2018 单动作测试

`jetson.action_test` 只执行一轮 RTX mock VLA 请求，不打开真实相机。Jetson 先读取 Panda2018 的真实关节状态，使用合成三视角图像生成观察，向 RTX 端口 8000 请求一个动作，显示并安全校验该动作。默认只 dry-run，绝不会自动运动。

### 1. RTX 3090

确保 `config/model.yaml` 使用 `mode: mock`，启动：

```bash
python3 -m server.inference_server
```

程序会拒绝非 `mock` 模型响应，防止本测试意外使用真实模型输出。

### 2. Panda2018

网络端口联调可以先启动 mock：

```bash
python3 -m robot.robot_server --mode mock
```

真实只读检查使用：

```bash
python3 -m robot.robot_server --mode read-only
```

只有完成现场安全评估后才启动运动许可：

```bash
python3 -m robot.robot_server --mode hardware --enable-motion
```

### 3. Jetson dry-run

直接连接 Panda2018：

```bash
python3 -m jetson.action_test \
  --vla-host 192.168.50.57 \
  --robot-host 192.168.8.101 \
  --robot-port 9000
```

通过 SSH 端口转发时，在 Jetson 另一个终端保持转发运行：

```bash
ssh -N -L 9000:127.0.0.1:9000 yubwei@192.168.8.101
```

然后只连接本机转发端口：

```bash
python3 -m jetson.action_test \
  --vla-host 192.168.50.57 \
  --robot-host 127.0.0.1 \
  --robot-port 9000
```

dry-run 会请求并打印 RTX mock 动作、真实观测位置、授权目标和轨迹时长，但只调用 `/validate`。

### 4. 显式单动作执行

必须同时满足 Panda2018 的 `hardware --enable-motion`、客户端 `--execute` 和终端准确确认 `EXECUTE`：

```bash
python3 -m jetson.action_test \
  --vla-host 192.168.50.57 \
  --robot-host 127.0.0.1 \
  --robot-port 9000 \
  --duration 0.5 \
  --execute
```

脚本在操作员确认后重新读取状态、模式和运动权限，再使用新状态的 `state_id` 执行验证。`/action` 提交包含 `expected_q`、`state_id` 和一次性 `command_id`。服务端拒绝过期快照、状态漂移超过安全容差、动作篡改及重复命令。成功后程序读取实际七关节位置并报告每轴实际位移；只执行收到的一个动作。
