# A033 实时闭环交付说明

开发者 B → 开发者 A　·　ManiWays_Inference　·　2026-12-24

代码基线 `0b05521`　协议 `realtime.VERSION = 1`　模型 A033 Real R5 @12000 EMA FP32

## 本次交付到哪一步

B 已用 Mock 跑通异步推理、连续交接、夹爪事件和备用停止，并用真实相机及 RTX 完成只读推理。A 现在可以独立接入三个接口。正式算法、跨机部署和真机连续运动仍待联合验收。本交付不授权运动。

## 请 A 优先交付什么

1. **观测处理**　在 Jetson 实现 ObservationProcessor.build。交付一组带目标投影及遮挡处理的双帧观测、对应实测状态和训练端对照结果。
2. **任务管理**　在 Jetson 实现 TaskManager.update 和 plan_grip。交付接近、停稳闭爪、抓取成功后恢复、抓取失败或掉落的决策样例。
3. **轨迹与安全**　在 Panda 控制服务实现 TrajectoryGuard.prepare。优先交付静止起步、运动交接附备用停止段、拒绝及原因三类样例，再接入正式 QP、几何和停止路径检查。

请随实现提供模块路径、构造参数、依赖版本、配置样例、单测命令和未验证项。首次联调保持 hardware_ready=False。B 负责替换 Mock、串联调度、复核回执并复跑故障测试。

## 代码从哪里接入

- 共享类型和窗口选取见 `realtime.py`。以当前代码字段为准，三机部署前核对版本及字段，协议号相同也需检查新增字段。
- Jetson 的 `jetson/scheduler.py` 将观测模块传给 observation，将任务管理模块传给 manager。缓冲区和异步推理分别见 `jetson/buffers.py`、`jetson/rdt_async.py`。
- Panda 的 `robot/action_buffer.py` 通过 ActionBuffer 的 guard 参数调用 A。B 复核后提交原曲线，控制队列见 `robot/trajectory_queue.hpp`。
- 可运行接线示例见 `jetson/mock_realtime.py` 的 Simulation 和 MockModules。示例用一个对象模拟三个接口，正式实现可分开提供。

## 职责边界

A 决定观测语义、任务许可、夹爪意图、成功判据和安全曲线。B 管采集、时间映射、任务级固定 z、版本检查、队列、事件去重、执行回执和独立停止。保留现有三机部署，不引入 RTC，不修改权重。

---

# 观测、任务许可与夹爪事件

## 统一时间和身份

实时协议使用 Panda 单调时钟的整数纳秒。状态采样时间与可用时间分开，控制进度 executed_ns 是时长。Context 绑定 task_id、run_id、request_id、t_obs、state_id、queue_version、phase_version、executed_ns 和 accepted_steps。闭爪后重新起步可换 run_id，同一任务保持同一个 z。

## 观测接口　Jetson

`build(t_obs, images, states, task) → dict`

- 用 states.at(t_obs) 获取与调度快照一致的反馈。返回 state_id、实测 q 和 gripper_position_m。q 为 J1–J7 的 rad 值，夹爪状态为实测总开口 width_m / 2，单位 m。不要用 q_d 替代实测 q。
- 用 images.read(t_obs−STEP, t_obs) 读取候选历史。STEP 为 50,000,000 ns。训练视图 external、wrist、external_top 依次对应 front、wrist、left。按训练流程处理 RGB、绿球投影与遮挡，避免重复投影。
- 返回训练指令 instruction、camera_order、images、image_history、frame_ids，现场还需 camera_metadata。建议在 diagnostics 记录帧时间、同步误差和处理耗时。编码示例见 jetson/rtx_probe.py。
- task["first"] 为真时返回 [None, current]，其余返回 [previous, current]。images 必须等于 current。续跑重新取得两帧，不能再填 None。缺帧、时间不可信或状态不一致时显式拒绝。

## 任务管理接口　Jetson

`update(feedback, events, goal, time) → TaskDecision`

feedback 是 jetson.buffers.Feedback 对象，含 q、dq、q_d、O_T_EE、width_m、is_grasped、snapshot 等。goal 为 goal_xyz_m。返回 phase、phase_version、allow_motion、allowed_grip，必要时填写 stop_reason 与 outcome。阶段或许可改变须递增版本。仅有停止确认不能判定抓取成功。

`plan_grip(prediction, decision, committed_events) → GripPlan`

prediction 为完整 Block。q_abs 是 64×7 绝对角度，grip_intent 为 64 个有限原始值。−1、0、+1 表示闭合、保持、张开。A 决定离散规则和许可，B 检查事件身份和实测反馈。不得将原始浮点数直接发送给夹爪。

## 时序例子

第 i 行从 1 计数，手臂在 i×50 ms 到达，夹爪在 (i−1)×50 ms 生效。若第 7 行闭爪且已许可，返回 GripPlan(6, (Grip("close-1", 7, "close"),))。手臂在第 6 行末端停稳，300 ms 处执行一次闭爪。重复事件沿用同一 ID。等待匹配的夹爪回执及实测抓取状态，再更新阶段许可。

---

# 轨迹交接与控制端复核

`prepare(plan, boundary, feedback, scene, decision) → GuardResult`

这里的 feedback 是 Panda 控制端新采样的字典，按 feedback["q"] 等字段读取。scene 来自 collision_scene。decision 是当前任务许可。B 在控制器锁外调用拟合与检查，提交前重新核对版本、时限和边界。

## A 收到的交接计划

- plan.targets 只含选中窗口的绝对关节目标，可能少于 64 行。first_row 为原 H64 的起始行。B 已按控制进度跳过已承诺的部分，并在首个夹爪屏障截断。不要再次跳步、叠加增量或重算时间。
- prefix 是已批准、尚未执行完的前缀。首次起步检查实测 q 与 q_d、静止条件。运动交接继承边界 q、dq、ddq，单位依次为 rad、rad/s、rad/s²，禁止覆盖前缀。
- handoff_ns 为交接时刻，首窗取 0。deadline_ns 已计入 stop_reserve_ns，当前续接预留 50 ms。不要重复扣减。B 另设提交超时 100 ms，夹爪等待超时 3 s。

## A 返回的批准曲线

`GuardResult("ACCEPT", curve=segments, events=plan.events, stop=suffix)`

- curve 和 stop 均为 Segment 元组，每段 50 ms，Segment.end 是 Boundary(q, dq, ddq)。curve 与 targets 数量相同。A 检查最终插值曲线、关节限制、碰撞和完整停止路径。B 使用相同边界构造五次曲线，以 1 kHz 采样复核速度与加速度，并检查位置极值和 jerk。
- 运动尾端必须附连续、最终静止的备用停止段，最多 64 段。静止尾端返回空元组。夹爪屏障处必须停稳，不能附备用段。B 将主曲线和备用段原子提交，及时续接可替换未启动的备用段，制动开始后拒绝续接。
- 无法批准时返回 REJECT 并填写 reason。有效许可下若已有经检查的备用段，B 可监测其完成。BRAKE 或 FAULT 触发独立停止。三者均不提交新曲线，不能用空 ACCEPT 代替失败。

## 联调前需共同确认的配置

- fit_max_error_rad=0.0 会拒绝非零拟合偏差。旧 0.01 rad 不直接筛原始 H64，真机仍检查批准节点及停止段的相邻位移。速度与加速度配置均为 0.9，控制复核分别取 0.882 rad/s 和 0.882 rad/s²。
- 当前现场路径任一夹爪意图超出 [−1, 1] 都会拒绝整块。需共同验证阈值、越界处置和事件许可。hardware_jerk_rad_s3 与 collision_scene 均未配置，closed_loop_enabled=false。保留这些门禁，现场参数由双方验收。

---

# 复现步骤与联合验收

## 从仓库根目录运行纯模拟

以下命令使用本地模拟控制器和合成输入。无需相机、权重或 Franka。先用原 Mock 建立基线，再在集成测试中逐个替换 A 的实现。

```bash
cmake -S . -B build -DWITH_FRANKA=OFF
cmake --build build -j4
./build/trajectory_queue_test
python3 -m unittest discover -s tests -p test_realtime.py
python3 -m jetson.mock_realtime
python3 -m jetson.mock_realtime --close
python3 -m jetson.mock_realtime --windows 40
```

每次模拟打印独立的 JSONL 路径。将实际路径传给 python3 -m jetson.realtime_log。核对 task_id、run_id、request_id、window_id 和 event_id。40 窗口用例应有 40 次 accepted、39 次续接、一次 fallback 和一次 fallback_complete。最终 CONFIRMED 是软件停止确认，任务结果保持 UNVERIFIED。

## 已有证据及局限

- 既有 40 次现场只读 Shadow 均收到 H64×8，同一任务 z 固定。预热后含编码推理 p95 为 726.8 ms。未经正式 QP 的 Mock 首窗全部触发速度限制。此结果不能代表 A 的正式 Guard。
- RTX 离线风格对照共 40 次。9 个示范观测点用对应示范的 Posterior 均值时，H64 关节 MAE 均值由 0.42965 降至 0.05216 rad。使用完整示范含未来信息，不能估计自主成功率。40 组均有夹爪越界值。
- 三步固定终点实验中，从静止起步并在 150 ms 内停稳，按 0.9 rad/s² 计算，单关节位移上界为 0.0050625 rad。40 组的最小所需最大位移为 0.037177 rad。请把连续交接与三步强制停止分开验收。
- build/ 和 style_ref/ 不随 Git 分发。B 可另提供 style-summary.csv、style-z.json、style-result.json、test-03.jsonl 及演示样本。原始数据与现场图像不包含在本文中。

## 双方验收顺序

1. A 提交三类接口样例。B 验证 History 2、状态身份、任务级 z、越权或重复事件拒绝、夹爪等待及恢复。
2. A/B 联合回放。覆盖静止起步、非零速度续接、停止后缀、过期回执、错误版本、推理超时和反馈失效。验收要求是无重复提交、无擅自改时、停止状态可追溯。
3. 统一三机代码及配置后，以正式模块跑只读 Shadow 和 Dry-run。双方记录拒绝原因、曲线偏差、时延和停止余量。完成现场独立安全验收和明确授权后，再安排受控运动测试。
