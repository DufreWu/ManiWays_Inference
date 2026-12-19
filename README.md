# VLA-Franka

Jetson 采集三路图像和七关节位置，将观测及语言指令发给 RTX 3090 主机。服务端返回动作序列，Jetson 每轮只执行第一步，收到 C++ 控制器确认后重新观测。网络请求在控制回调之外完成。

**当前为联调框架。** 默认使用合成图像、模拟关节和零动作模型，无需 GPU 或机器人。尚未接入训练权重，未在 Jetson、真实相机或 Franka 上验证。

## 网络与配置

两端各放一份仓库，以下命令都在仓库根目录执行。按现场地址修改两端 YAML。

| 文件 | 默认值 | 用途 |
| --- | --- | --- |
| config/network.yaml | Jetson 192.168.1.20，3090 主机 192.168.1.30，TCP 8000 | 客户端访问 server_ip，服务端监听 bind |
| config/robot.yaml | Jetson 有线口 172.16.0.1，Franka 172.16.0.2 | 独立网线直连，libfranka 使用 robot_ip |
| config/camera.yaml | front、left、wrist 的 ZED 序列号 | 按实际相机序列号填写，三个序列号必须不同且非零 |

jetson_ip 和 jetson_fci_ip 仅记录地址。请在系统里分别配置局域网和直连口，示例两网段均用 /24，直连口不设默认网关。服务默认监听全部接口，HTTP 没有加密和认证，仅用于可信隔离网络，防火墙只允许 Jetson 访问该端口。单机测试可把 bind 改成 127.0.0.1。

## 安装和模拟

Jetson 和 RTX 3090 主机分别安装适合各自 CPU 架构的 Conda。在两端的仓库根目录各创建一次环境，单机测试只需创建一次。

```bash
conda env create -f environment.yml
conda activate maniways
python -c "import cv2, numpy, yaml; print(cv2.__version__)"
```

每次打开新终端，先执行 `conda activate maniways`。更新已有环境时执行 `conda env update -n maniways -f environment.yml`。

两端共用 Python 3.10 和 conda-forge 的 OpenCV、NumPy、PyYAML，无需另装 requirements.txt。Jetson 启用真实相机时另需安装与 JetPack 匹配的 ZED SDK 和 `pyzed` Python API；模拟模式不需要。模型依赖和 libfranka 需按下文单独配置。

在 Jetson 或单机测试电脑上准备 CMake 3.16+ 和 C++17 编译器，构建并测试。

```bash
cmake -S . -B build -DWITH_FRANKA=OFF
cmake --build build -j4
python3 -m unittest discover -s tests -v
```

在 3090 主机或单机测试的第一个终端启动服务。

```bash
python3 -m server.inference_server
```

在另一个终端按场景选择一条命令。默认只运行一轮，--local 仅覆盖服务器地址。

```bash
# 单机模拟
python3 -m jetson.vla_client --local --steps 3
# Jetson 通过局域网连接 3090，模拟相机与机器人
python3 -m jetson.vla_client --steps 3
# Jetson 使用真实相机，机器人仍为模拟
python3 -m jetson.vla_client --cameras --steps 5 --instruction "拿起红色方块"
```

成功时服务端显示 POST /infer 200，客户端每轮打印 sim、请求 ID、关节位置和七个零增量。模拟器直接更新轨迹终点，不模拟动力学或真实耗时。

## 接入 VLA

在 server/vla_model.py 的 VLAModel 初始化函数中加载权重并选择 GPU，按所选模型另装推理依赖。predict(images, q, instruction, camera_metadata) 接收三路 RGB uint8 HWC 数组字典、按 J1 到 J7 排列的弧度列表、指令字符串和逐路相机元数据。模型专用缩放、裁剪和归一化可放入 server/preprocessing.py。输出需反归一化并转为 Python 二维列表。笛卡尔动作和夹爪指令需要另行适配。

POST /infer 使用 JSON。请求含 id、instruction、q、images 和 camera_metadata，图像按 front、left、wrist 键传输 Base64 JPEG，整个请求上限 12 MiB。响应示例为

```json
{"id":"与请求相同","type":"joint_delta_rad","actions":[[0,0,0,0,0,0,0]]}
```

每次可返回 1 至 32 步。客户端检查所有动作的维度、有限值和单关节增量，丢弃未执行的后续步骤。默认从采集开始到取出动作最多 0.5 秒，HTTP 套接字超时 2 秒。超时、相机失败或校验失败时客户端退出，不重放旧动作。三路依次 grab 再解码，无硬件同步，计时不包含相机内部缓存。若频繁过期，先在模拟模式检查采集、网络和推理耗时。

## Franka 真机接口（待验证）

Jetson 需安装与机器人系统兼容的 libfranka 和开发文件，按 [Franka 官方文档](https://frankarobotics.github.io/docs/) 检查 FCI、实时内核、权限和通信性能。先完成现场风险评估，确认急停、负载、碰撞保护和工作空间。按具体机型及现场限制填写 robot.yaml 中 hardware_min 和 hardware_max 两组七关节弧度值，默认留空禁止启动。不要直接套用模拟范围。

```bash
cmake -S . -B build -DWITH_FRANKA=ON
cmake --build build -j4
# 仅在确认仍使用零动作占位模型时用于读取状态，换模型后同一命令可能驱动机器人
python3 -m jetson.vla_client --hardware --cameras --steps 1
```

零增量跳过运动控制。非零动作从控制器期望位置 q_d 开始五次多项式插值。step_s 允许 0.5 至 10 秒，max_delta_rad 上限 0.02。C++ 检查关节范围和跟踪偏差，未实现环境碰撞检测、独立看门狗或完整动力学约束验证。已下发的动作不依赖网络继续执行，断网或退出客户端不能作为急停。真机运动前需独立验证控制回调、动作方向、相机时序和保护机制。

## ZED 真实相机

在 Jetson 上先安装与硬件和 JetPack 版本匹配的 ZED SDK，再安装其 Python API（通常为 `pyzed`）。运行
`ZED_Explorer -a` 或 `ZED_Diagnostic -c` 确认 SDK 能识别三台相机及各自序列号，避免 USB 带宽不足。
`pyzed.sl` 由相机代码按需导入，因此 `--cameras` 关闭时仍可运行无 ZED SDK 的模拟模式。

在 `config/camera.yaml` 中填写：

- `serial_numbers`：front、left、wrist 三台相机的序列号；
- `resolution`：ZED SDK 分辨率枚举名，例如 `VGA`、`HD720`、`HD1080`；
- `fps`：三台相机共同帧率；
- `depth_mode: NONE`：仅采集 RGB 时关闭深度计算以降低负载。

每轮代码先对三台相机调用 `grab()`，再读取各自左目 `VIEW.LEFT` 图像。发给模型前图像统一转换为 RGB，随后才编码为 JPEG。
请求额外包含 `camera_metadata`，每个视角分别记录 `serial_number`、ZED SDK 提供的 `timestamp_ns`，以及左右目内参、畸变参数和双目变换矩阵。三路 timestamp 来自各自相机时钟；当前不是硬件触发同步，分析跨相机时序时需检查其时钟来源和偏差。

## Language Embedding

A028-K4 的训练配置使用 `google/t5-v1_1-xxl`：预计算特征维度为 4096，模型最大语言条件长度为 1024，训练时启用 `precomp_lang_embed: true`。`data_contract/language.pt` 包含版本、模型名、指令、`(21, 4096)` 的 `bfloat16` embeddings，以及 `(1, 4096)` 的空指令 embeddings；该文件没有显式保存 attention mask，因此预计算模式按有效序列长度重建全 `True` 的 mask。

训练指令为：`Pick up the cube, move it to the green airborne target, and hold it still.`。

`config/model.yaml` 支持两种模式：

- `language.mode: precomputed`：默认，与训练配置一致；只接受 `language.pt` 中的指令，不加载 T5 模型。
- `language.mode: online`：从本地 `google/t5-v1_1-xxl` tokenizer/encoder 实时编码，最大输入长度 1024，输出与 tokenizer mask 同步传入模型。

模型统一保存在 `/home/tiers/models/rdt/encoders/t5-v1_1-xxl`，始终使用 `local_files_only: true`，推理不会隐式访问 Hugging Face。两种模式均校验特征维度 4096、最大序列长度 1024、attention mask 和 `bfloat16` dtype；校验失败会中止启动或明确返回推理错误。

已在 GPU 1 上离线验证训练指令：tokenizer 输出 `(1, 21)`、有效 mask 长度 21；T5 Encoder 输出 `(1, 21, 4096)`、`torch.bfloat16`。在线特征与 `language.pt` 的均值绝对误差约 `0.00162`、最大绝对误差约 `0.03125`，属于 GPU/BF16 数值路径差异；默认仍优先使用与训练完全一致的预计算特征。
