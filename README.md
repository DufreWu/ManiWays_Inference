# ManiWays Inference

当前模型为 A033 Real R5 checkpoint-12000，使用 EMA 和 FP32。保留 A028-K4 和零动作 mock 接口。分阶段验收见 [PLAN.md](PLAN.md)。

## AirGoal 开发者 B 离线联调

在仓库根目录执行以下命令。模拟入口固定使用本机 C++ sim、可控时钟、三路合成 RGB、Mock 策略和三个 A 接口替身，不读取部署地址或连接 Franka。控制器行协议已经更新，需重新编译。

```bash
cmake -S . -B build -DWITH_FRANKA=OFF
cmake --build build -j4
./build/trajectory_queue_test
python3 -m jetson.mock_realtime
python3 -m jetson.mock_realtime --close
python3 -m jetson.realtime_log build/*.jsonl
python3 -m unittest discover -s tests -p test_realtime.py -v
```

两次运行分别生成独立的 `build/<id>.jsonl`。以 `task_id → run_id → request_id → window_id → event_id` 关联记录。第 26 步冻结进度，第 30 步收到预测。普通路径保留已承诺的六步，再提交 N7–N38。闭爪路径在第 32 步边界只执行一次闭爪，收到匹配结果和新阶段许可后创建新 run，使用两组三路图和原 z。模拟在停止确认后返回 `UNVERIFIED`。分位数来自可控时间轴，不能用于配置真机。

### 连续交接与只读回放

以下三条命令依次运行本地长链模拟、连接现场相机及只读服务采样、离线复核采样文件。第二条需要已运行的 A033 probe 和 Panda 状态服务，输出文件须使用新路径。已有日志时可单独运行第三条。

```bash
python3 -m jetson.mock_realtime --windows 40
python3 -m jetson.check_sync --realtime --low-latency --live-probe --shadow --rtx 40 --trace-jsonl build/shadow-new.jsonl
python3 -m jetson.shadow build/shadow-new.jsonl
```

长链模拟的最后一次续接主动拒绝，预期记录一次 fallback 和 fallback_complete。回执将 executed_ns 与 stop_executed_ns 分开。仅在有效许可和已提交停止段等条件满足时，调度器可在续接超时或被拒后监测备用段完成。反馈异常、许可失效或故障仍走独立停止。

Shadow 对每次观测独立模拟首窗，记录静止条件和未经 QP 拟合的 Mock 曲线检查结果，始终禁止执行。shadow_ms 从选定观测起计至本地检查结束，不包括等待观测。此测试不能验证真实交接、碰撞或制动。

### 与 A 对接

- 公共协议见 `realtime.py`。相机顺序为 front、wrist、left。时间统一为 Panda 单调时钟整数纳秒。策略 50 ms，关节位置单位 rad，夹爪总宽和单指位置单位 m。用 `state_id` 核对同一快照，状态时间与可用时间分别记录。
- Panda 由本地装配代码在 `create_server` 之前调用 `robot.action_buffer.ActionBuffer(backend, guard, task_id, log)`。每个实例绑定一次任务，HTTP 无法创建 guard 或解除停止锁定。未装配时 `/realtime/*` 默认关闭。装配后旧运动入口不能向同一队列追加。现有同步对照和旧客户端仍独立保留。
- Jetson 调用 `jetson.vla_client.run_realtime(robot, cameras, task, observation, manager, url, log)`。robot 为 RobotClient，url 为 RTX 的完整 /infer 地址。task 包含与 Panda 一致的新 task_id、goal_xyz_m、calib_id 和训练指令。两端 log 分别使用 `with Journal(path) as log`，来自 `jetson.realtime_log`，使用不同的新文件。真实部署还需 A 的三个模块显式声明 hardware_ready、现场配置与人工确认。联调入口不会自动启动真机。
- A 的 build 返回实测 q、gripper_position_m、state_id、frame_ids、instruction、camera_order、images、image_history、camera_metadata 和 diagnostics。图像使用三路 384×384 RGB 的无损 PNG Base64。diagnostics 记录选帧时间与 age_ns。首帧由 task["first"] 标识。旧模型兼容路径独立。指定参考风格时由上游提供已编码的 style_z、reference_id、style_source（reference 或 reuse）。
- update 返回 TaskDecision，阶段或许可改变必须增大 phase_version。plan_grip 返回 GripPlan，last_row 表示最后允许的手臂行，事件行号从 1 开始。每次只承诺至首个夹爪屏障。guard.prepare 返回 GuardResult，曲线从 plan.boundary 开始，每段 Segment.end 包含 q、dq 和 ddq。首次起步须静止，续接须继承已承诺末端的 q、dq、ddq。运动尾端必须附带已检查且最终静止的 stop_curve。过期、错版、未对齐、夹爪越界和未通过检查的结果均不会用于下一次提交。
- 模拟配置为 32 步窗口、6 步预取。实际窗口、提前量和超时从 config/robot.yaml 读取。现场需先验证时钟、反馈频率、连续段对齐、全链路耗时、制动与失联保护。真机开关默认关闭。

## 标准 RDT-1B 只读对照

保持 Panda2018 的 read-only 服务。RTX 使用独立端口 8001，A033 保留 8000。标准权重默认位于 `/home/tiers/models/rdt/standard-rdt-1b`，需要 config.json 和 model.safetensors 或 pytorch_model.bin。可用 --checkpoint 指向其他本地权重目录。选择显存足够的 GPU，默认使用 cuda:1。

RTX 上运行

```bash
python3 -m server.standard_inference_server --port 8001 --device cuda:1
```

Jetson 上运行

```bash
python3 -m jetson.check_sync --realtime --low-latency --standard-rdt --rtx 3
```

标准模型没有任务 Style z。对照适配器使用 A033 的归一化统计、固定指令嵌入、三路图像几何与两帧历史。只用于测量推理链路和查看 H64×8 输出，不提交轨迹。两次独立运行的实时画面可能不同。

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

- `model_action_interval_s: 0.05`：闭环各目标点的时间间隔。
- `trajectory_duration_s: 0.5`：Panda2018 实际执行一个关节增量所用的最短安全时长。

旧单步路径只取第一步，保留 0.5 到 10 秒时长限制。闭环队列使用独立的窗口校验与连续五次插值，默认拒绝无法按 20 Hz 执行的轨迹。

`hardware_min` 和 `hardware_max` 必须按现场机型和风险评估显式填写。仓库已有数值，仍须现场核对。若置为 `null` 会阻止 read-only/hardware 控制器启动。不要直接使用模拟关节范围。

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

服务器还在网络动作执行前检查 `expected_q`，偏差超过 `expected_state_tolerance_rad` 时拒绝动作。Jetson 使用本机 `time.monotonic()` 只测量 HTTP 请求往返时间，不比较 Jetson 与 Panda2018 的 wall-clock。Panda2018 使用服务端 `time.monotonic()` 对状态快照和一次性验证命令执行 `max_age_s` 过期检查，因此跨设备时钟偏移不影响状态有效性。队列增加静态球体碰撞检查与软件心跳。未验证完整动力学、动态障碍物或独立硬件看门狗。网络断开、进程退出和软件 dry-run 不能替代急停。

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

RTX 的 `config/model.yaml` 当前启用 PickCube，使用 `pickcube` 下的精度和权重设置。若需零动作集成测试，可显式切换为 mock；RDT 模式不会回退到标准 RDT。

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

Jetson 继续向 `POST /infer` 发送 `id`、`instruction`、7 关节 `q`、三视角 Base64 图像（实机 PickCube 使用无损 PNG，兼容 JPEG）、`camera_metadata`、`task_id` 和两帧 `image_history`（相隔一个控制周期；任务首帧的历史为 `null`）。`--instruction` 默认取 `config/model.yaml` 的 `instruction`，启动时与推理服务 `GET /status` 核对。PickCube 服务返回 64 个 `joint_delta_rad_plus_gripper` 动作以及 `horizon`、`action_interval_s`、`joint_order` 和模型模式。Jetson 校验请求 ID、动作维度、有限值、单关节增量、观察时效和模型动作间隔。

A028-K4 的语言、视觉、归一化和检查点约束仍由 `server/vla_model.py` 与 `server/preprocessing.py` 实现；本次重构没有替换模型实现。显式 mock 模式不加载 GPU 权重，`rdt` 模式只接受已验证的 ManiWays 专用 runtime。

### 闭环时间线

- 控制器通过 `GET /trajectory/closed-loop-status` 报告已接收/已执行的步数与窗口、剩余时长和已完成的窗口 ID。
- 剩余时长不大于 `max(closed_loop_prefetch_steps × 周期, 1.25 × 实测延迟)` 且机器人已经开始执行时，才选取下一次同步观测。采集线程持续运行。
- 预测以绝对目标保存。交接时丢弃已过期的步，其余目标值不变，再换算为相对队尾的增量。
- 观测超过 `closed_loop_max_observation_age_s`、回复与请求不符、队列已满或控制器已停止时，不再下发新窗口。
- 人工确认后会开始新任务，重新取观测并重新推理；确认前的预测只作预览。
- 轨迹从 `q_d` 起算并检查整条插值曲线。`q_d` 在校验后变化超过 1e-5 rad 时必须重新校验。
- 夹爪第八维的开合变化在对应段结束时触发。相同目标去重，重叠指令、抓取失败或抓取丢失会中断执行。夹爪小幅越界截断仅限旧 dry-run 预览，闭环仍严格拒绝越界。
- 旧同步窗口的端点速度和加速度为零。窗口之间可连续交接，不保证以非零速度穿越边界。队列按任务隔离，每个服务实例只运行一个闭环任务，完成或停止后重启服务再进行下一次任务。

`robot/` 的控制器协议已变化，更新后必须在 Panda2018 重新编译 `franka_controller`。

### 无物理运动验收

三端同步仓库根目录文件，包括 `pickcube_views.py`。Panda2018 的 C++ 状态协议已从 21 个值扩充到 46 个值。更新时先停止原服务，重新构建，避免使用旧二进制。可在开发机根目录按下列方式复现模拟、dry-run 和两窗口 H64×8 测试。测试自动使用回环 HTTP、合成图像和替身策略。

```bash
cmake -S . -B build -DWITH_FRANKA=OFF
cmake --build build -j4
./build/trajectory_queue_test
python3 -m unittest discover -s tests -p test_pipeline.py -k timed_h64 -v
python3 -m unittest discover -s tests -v
```

实机只读验证要求 Panda2018 已用 `WITH_FRANKA=ON` 构建并运行 `--mode read-only`。Jetson 可运行 `python3 -m jetson.vla_client --cameras --dry-run --steps 2`。单次 `/trajectory/validate` 通过只证明该接口的检查通过。闭环在提交前还需通过拟合、jerk、停止包络和场景检查。离线降速结果不会自动下发。

### 反馈、监控和现场参数

- Jetson 独立采集图像和状态并保存 12 组三路图像、64 份状态。使用本机单调时间估计曝光时刻与状态采样时刻，按每个相机时间戳和网络往返延迟检查偏差。默认同步容差 35 ms。首帧由策略填充背景，后续历史目标间隔 50 ms，容差最多 25 ms。同步依赖相机时间戳对应本机系统时间，须实测偏差。
- `/state` 增加 `dq`、列主序 `O_T_EE`、夹爪宽度与抓取标志、反馈年龄、碰撞和停止状态。模拟末端位姿为 null。Dashboard 在 Jetson 同一工作目录读取任务摘要。无独立目标证据时只显示抓取和完成情况，不能判定搬运成功。绿球投影和 RTC 仅预留接口。
- `fit_max_error_rad` 默认为 0。正值启用带关节范围和偏差约束的二次拟合，保持起点、终点和原时序，实际拟合目标随回执返回。速度、加速度和 jerk 由拟合后的检查器裁决，违反限制即拒绝。位置和 jerk 检查曲线极值，速度、加速度和碰撞按 1 ms 网格检查。
- 真机队列默认关闭。现场须核定 `hardware_jerk_rad_s3` 和 `collision_scene`，不得使用模拟参数。场景字段 `mdh` 为七行改进 DH 参数 [a, alpha, d, offset]，单位 m、rad。`link_spheres` 为 [连杆编号 1–7, x, y, z, 半径]，使用各自局部坐标。`obstacle_spheres` 为基座系 [x, y, z, 半径]。覆盖范围须包含工具、负载和现场障碍。自碰撞检查排除相邻连杆。正值 `stop_margin_rad` 为七轴制动余量，`stop_margin_m` 为每个球的膨胀余量，需覆盖延迟、跟踪误差、采样间隙和最坏制动位移。静态包络不提供真实制动动力学证明。
- 除原服务和客户端授权、相机与人工确认外，真机队列要求 `closed_loop_enabled`、模型窗口和闭环权限。定时夹爪独立要求服务端 `--enable-timed-gripper`。控制线程检查任务心跳，超过 500 ms 会中断。Dashboard 查询不会续期。授权控制台可请求 `POST /trajectory/stop`，锁存后拒绝续接。停止确认指软件处理完成，无法替代现场急停、实测静止或独立保护。旧同步动作不支持本接口抢占。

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

### A033 实时 H64 联调接口

以 `realtime.py` 中的类型为准。RTX、Jetson 和 Panda 控制服务应同步更新，尤其要保证交接结构包含同一版停止余量字段。

| 边界 | 数据约定 |
|---|---|
| RTX → Jetson | 实时请求指定 `requested_action_semantics=joint_position_rad_plus_gripper_intent`。响应的 `type` 与 `action_semantics` 必须一致。兼容老服务显式标注的 `joint_delta_rad_plus_gripper`，仅该格式从观测实测 q 逐行累加。 |
| B → A Task Manager | `plan_grip(block, decision, committed_events) → GripPlan`。完整 `block.q_abs` 为 64×7，单位 rad。`block.grip_intent` 为 64 个原始有限浮点数。−1、0、+1 是闭合、保持、张开的训练标签。超出标签范围的值保留并单独统计。原始值不能直接驱动夹爪。 |
| A → B Scheduler | 返回 `last_row` 和按行排序的 `Grip(event_id, row, kind)`。行号从 1 开始。第 i 行手臂目标在 i×50 ms 到期，夹爪在 (i−1)×50 ms 生效。B 核对阶段许可、去重并在事件处截断。 |
| B → A TrajectoryGuard | `prepare(plan, boundary, feedback, scene, decision) → GuardResult`。plan.targets 是选中窗口的绝对目标，prefix 是尚未执行的批准曲线，boundary 提供交接 q/dq/ddq。feedback 为控制端最新实测快照。handoff_ns、deadline_ns 为 Panda 单调时钟纳秒，首段 handoff_ns 为 0。stop_reserve_ns 是控制端预留时间，已计入续接截止时刻。 |
| A → B Action Buffer | `ACCEPT` 时交付相同数量的 50 ms Segment 和一致的事件，B 校验后原样提交，不重拟合、不改时长。`REJECT`、`BRAKE`、`FAULT` 均不得提交。运动窗口与备用停止段原子提交。及时续接只替换未启动的备用段，制动开始后拒绝续接。 |

`python3 -m unittest discover -s tests -p test_realtime.py` 可在已构建 C++ 模拟器的环境中联调。离线诊断使用 `python3 -m jetson.analyze_a033 build/test-02.jsonl`。统计中的 `above_legacy_delta` 是历史阈值对照。现有真机保护和现场验证要求仍然生效。

### A033 三步离线拟合

```bash
python3 -m jetson.fit_three build/test-03.jsonl
```

可追加 `--out build/three-new.jsonl` 写入新文件。每条记录独立解码完整 H64，手臂取 50、100、150 ms 的绝对目标，夹爪保留 0、50、100 ms 的原始意图。以 q_d 为起点，假设首尾静止，stationary 单独报告观测是否符合静止判据。configured 使用仓库配置，experiment 使用仅离线生效的 `--tolerance`（默认 0.005 rad）。现有 fit_knots 固定起点和终点，只平滑中间两个目标。按原时长检查位置、1 kHz 速度和加速度、模拟 jerk。没有碰撞验证和执行入口。

在首尾静止且各关节加速度绝对值不超过 a 时，速度绝对值至多为 a × min(t,T−t)。积分得到单关节位移上界 aT²/4。endpoint_over_bound 表示固定终点在这一假设下不可达的记录数，独立于采用的插值方式。

### A033 离线参考风格对照

在有示范文件的机器上从仓库根目录打包。可省略 --audit，仅跑示范组。输出文件使用新路径。

```bash
python3 -m server.style_compare pack style_ref/airgoal_001_p01AB_p02A/dataset build/style-input.npz --audit build/a033-check
```

在配置了 A033@12000 EMA FP32 的 RTX 仓库中使用同一份脚本和数据包。

```bash
python3 -m server.style_compare run build/style-input.npz build/style-result.json
```

完整实测 Q 经冻结的 Posterior 产生均值 z。每条示范分别取第 0、1 和首次闭爪前 32 个周期的观测，历史用 t−1、t，首帧缺失历史由原策略处理。每条轨迹分别用 prior_seed=0 和三个固定参考 z，action_seed=0，每个对照组检查原始输入与扩散噪声摘要一致。保存的真机图像仅用于离线对照，没有对应专家动作。arm_mae_rad 为相对输入示范的全 64×7 平均绝对误差，切换参考时仍以原示范为基准。first_rad 是第一步相对实测 q 的最大绝对位移。参考均值使用完整示范，含未来信息，不能据此估计自主任务成功率。
