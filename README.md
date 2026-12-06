# 手术器械识别与抓取系统

基于 **UR5 + Robotiq** 的 PyBullet 仿真主链路，以及 **AgileX PiPER + RealSense D435** 的真机迁移工具链。面向手术刀（scalpel）、止血钳（hemostat）、组织镊（forceps）、手术剪（scissors，暂为 staged）四类器械，覆盖“RGB-D 感知 → 抓取参数推理 → 逆运动学 → 闭合/抬升 → 验收”的完整闭环。

项目用于验证手术器械抓取中的感知、规划、控制与安全约束，同时保留仿真到真机的迁移路径、标定工具和实验记录。

---

## 1. 项目状态

| 模块 | 状态 | 说明 |
|---|---|---|
| PyBullet 仿真闭环 | 已完成 | rule / perception / BC 三条执行链路 |
| 仿真回归 | 已完成 | seeds 0–19：rule 59/60、perception 59/60、BC 53/60 |
| 四器械分割训练栈 | 代码闭环完成 | 支持固定注册表 ID 与四类采集/训练/评估；正式权重和指标验收未完成 |
| 6D / 腕部 / 语音接口 | 离线部分完成 | 合成数学与 mock 测试通过；真实 6D 模型、现场手眼和麦克风验证待做 |
| PiPER 真机链路 | 已打通 | 手术刀完成抓起与放置；止血钳、组织镊待现场验证 |
| 真机标定 | 已完成 | 相机内参、外参、桌面平面、基座对齐已写入配置 |
| 真实六维力传感器 | 未接入 | 仅提供 `RealForceSensor` 接口，真机用夹爪扭矩 + 开度代理 |
| 端到端 VLA | 未实现 | 当前是模块化语言指令解析，不是以动作为输出的模型 |

> 仿真成功率不代表真机成功率。真机能力边界见第 9 节。
> 四器械阶段的整体规划、未完成项与验收口径见 [docs/roadmap.md](docs/roadmap.md)；手术剪几何已就绪，但分割权重仍为 3 类，暂以 `enabled=false` 保持 staged。

---

## 2. 主要功能

- **器械建模**：四类器械的几何、质量、质心、可抓段与配色参数（手术剪暂为 staged）。
- **RGB-D 感知**：颜色分割、分割网络、开放词汇三条路径；支持仿真与真实相机。
- **抓取推理**：几何规则抓取点与抓取质量网络；支持语言条件约束（抓中部/尾部/前端）。
- **执行策略**：规则管线、行为克隆（BC）管线、语言指令驱动。
- **安全层**：夹持力、接触力、关节速度、末端高度、末端位姿与急停约束。
- **真机工具链**：PiPER CAN 驱动、标定采集与求解、上机预检、监控台、运行时广播。
- **实验与回归**：多种子并行回归、端到端验收、安全层验收、本地 CI。

---

## 3. 系统架构

```text
语言指令 / 目标器械
        │
        ▼
RGB-D 感知（颜色分割 / 分割网络 / 开放词汇）
        │
        ▼
抓取参数推理（几何规则 / 抓取质量网络 / BC）
        │
        ▼
运动执行（UR5 仿真 / PiPER 真机后端）
        │
        ▼
安全层（限位、速度、夹持力、末端高度、急停）
        │
        ▼
闭合 → 抬升 → 验收 → 日志
```

关键模块：

| 模块 | 职责 |
|---|---|
| `demo_grasp.py` | 主入口：场景、感知、抓取、验收、示教与策略 rollout |
| `core/perception.py` | 感知：颜色/网络/开放词汇、位姿估计、失败标签 |
| `core/grasp_pipeline.py` | 抓取流水线：趋近、下降、闭合、抬升、放置 |
| `core/backend.py` | 执行后端：`SimBackend` 与 `RealBackend` |
| `core/piper_driver.py` | PiPER CAN 驱动：限位、限速、反馈一致性与急停 |
| `core/safety.py` | 安全约束层 |
| `core/camera.py` | 相机内参与 RealSense 输入 |
| `core/calibration_check.py` | 真机标定门禁（fail-closed） |

---

## 4. 环境要求

- Python 3.10（实测 3.10.22，建议 conda 环境 `pybullet310`）
- Windows 10/11、Linux 或 macOS；GUI 演示需要桌面环境
- 训练与推理均在 CPU 上完成，无需 GPU
- 真机功能额外需要：`python-can`、PiPER CAN 适配器、RealSense D435（可选 `pyrealsense2`）

使用本机 Python 时请确认解释器包含 `cv2`、`torch`、`pybullet`。系统 PATH 里的 `python` 可能缺少这些依赖，建议直接指定项目环境解释器，或设置 `PYTHON_EXE`。

---

## 5. 安装

```powershell
# 1. 创建并激活环境（示例）
conda create -n pybullet310 python=3.10 -y
conda activate pybullet310

# 2. 安装依赖
pip install -r requirements.txt

# 3. 如需严格复现实验版本
pip install -r requirements-lock.txt
```

可选依赖：

```powershell
# RealSense 实时相机（按平台安装）
pip install pyrealsense2

# 可视化与监控台依赖已包含在 requirements.txt（websockets）
```

---

## 6. 快速开始

### 6.1 仿真演示

```powershell
# GUI 演示：随机摆放三类器械，抓取指定目标
python demo_grasp.py

# 无头自动抓取
$env:AUTO_GRASP="1"; $env:TARGET_TOOL="forceps"; python demo_grasp.py
```

Windows 下也可双击 `run_demo.bat`。

### 6.2 测试与本地 CI

```powershell
# 单元测试（216 项）
python -m unittest discover -s tests -v

# 完整本地 CI：语法编译 + 单测 + pyflakes + 标定自检 + 端到端冒烟
python scripts/ci/check.py

# 跳过仿真抓取，约十余秒
python scripts/ci/check.py --skip-e2e
```

预期输出：`[CI PASS] 全部 5 步通过`。

### 6.3 真机使用

真机链路默认 fail-closed：标定未通过或未显式开启安全门时拒绝驱动。

```powershell
# 上机前预检（标定 / CAN / 相机 / 夹爪 / 限位）
.\scripts\real\preflight.ps1

# 标定一键闭环
.\scripts\real\run_calibration.ps1

# 启动真机抓取（低速、规则链路）
$env:REAL_GRASP_ENABLE="1"
$env:ARM_BACKEND="real"
$env:ROBOT_MODEL="piper"
$env:REAL_CAMERA="1"
python demo_grasp.py
```

完整步骤见 [真机启动指南](docs/real-robot/startup_guide.md) 与 [上机前核对清单](docs/real-robot/preflight_checklist.md)。

---

## 7. 目录结构

```text
pybullet_ur5_robotiq/
├── demo_grasp.py             主入口（仿真 / 真机共用）
├── core/                     核心库：感知、规划、控制、安全、后端
├── scripts/
│   ├── sim/                  仿真：采集、训练、评估、回归、验收
│   ├── real/                 真机：标定、驱动、检测、监控、预检
│   ├── ci/                  本地 CI 与日志清理
│   └── launcher_hub.py       统一启动枢纽
├── config/                   相机、标定、器械注册表
├── data/                     数据集、权重、示教、标定表
├── real_data/                真机采集、标定原始数据、运行日志
├── urdf/  meshes/            机器人模型与网格
├── launch/                   Windows 分类启动器
├── miniapp/piper-monitor/    监控小程序
├── docs/                     项目文档
├── logs/                     仿真回归与诊断日志
├── videos/                   演示视频
├── tests/                    216 项单元测试与布局契约
├── HANDOFF.md                交接与历史证据索引
├── requirements.txt
├── run_demo.bat
└── LICENSE
```

每个文件的职责见 [docs/FILES.md](docs/FILES.md)，环境变量见 [docs/CONFIG.md](docs/CONFIG.md)。

---

## 8. 实验结果

### 8.1 仿真抓取（seeds 0–19，纯物理口径）

| 策略 | 成功数 | 备注 |
|---|---|---|
| rule（规则） | 59/60 | hemostat seed0 失败 |
| perception（感知） | 59/60 | 本轮集成复测：forceps seed14 `FAIL_SLIP` |
| BC（行为克隆） | 53/60 | 历史基线，本轮未重跑；见 [结果说明](docs/results/results.md) |

2026-12-06 本轮 perception 复测与旧蓝布基线逐 seed 完全一致：scalpel 20/20、hemostat 20/20、forceps 19/20；证据为 `logs/sweep_integrated_20261206/summary.json`。`SAFETY_ENABLE=1` 的三工具 seed0 冒烟为 3/3，但这只是安全路径冒烟，不是 60 例安全全开回归。rule/BC 数字仍是既有历史基线。

三轮重复统计（2026-11-29）：

| 策略 | 成功率 | Wilson 95% 区间 |
|---|---|---|
| rule / perception | 177/180（98.3%） | 95.2% – 99.4% |
| BC | 159/180（88.3%） | 82.8% – 92.2% |

### 8.2 真机

| 器械 | 状态 | 记录 |
|---|---|---|
| 手术刀 | 抓起 + 放置成功 | 抓取点 (232, −283) mm，对中 0.9 mm |
| 止血钳 | 未完成 | 两次因 J5 接近 75° 限位上肢失败 |
| 组织镊 | 仅人工抓取 | 缺少自动运行日志 |

真机结论与可达性分析见 [抓取可达性分析](docs/real-robot/grasp_reachability_2026-12-04.md)。

---

## 9. 数据与模型

仓库包含运行与复现所需的代码、配置、权重和实验数据：

- `data/`：训练数据集、示教数据、A/B 档权重、BC 权重、标定表
- `real_data/`：真机采集、标定原始数据、诊断图与运行日志
- `logs/`、`videos/`：回归日志与演示视频

**唯一未入库**的是 grounding-dino 大模型：

```text
data/models/grounding-dino-tiny/model.safetensors  约 657 MB
```

该文件超过 GitHub 单文件 100 MB 限制，需从仓库的 **Releases** 页面下载后放回原路径。只跑仿真与测试不需要它。

---

## 10. 已知限制

1. **在线识别稳定性**：画面偏暗或偏绿时，开放词汇感知可能整帧漏检。当前提供低光告警与可选 CLAHE（`PERCEPTION_AUTO_CLAHE=1`），真机演示可使用 `measure_tools_dark.py` 量测结果作为兜底输入。
2. **止血钳可达性**：J5 上限约 75°，部分抓取点无竖直抬升解；已加入“允许转腕”兜底，尚未在真机验证成功率。
3. **组织镊**：仅完成人工抓取，缺少自动运行日志。
4. **力反馈**：无真实六维力/力矩传感器，只能使用夹爪扭矩与开度，扭矩噪声约 ±0.2 N·m，阈值不可设高。
5. **工作面高度**：绿色垫子 +22 mm 为估计值，建议用卡尺复核；视觉 z 与真机存在 2–3 cm 偏差。
6. **仿真视觉**：当前 PyBullet 版本无法渲染 URDF 器械的视觉体，仿真演示需使用 `GRASP_SOURCE=geometry-rule`。
7. **碰撞检查**：真机仅有联合限位与末端 z 下限，没有桌面/自身碰撞检测。
8. **真机数据**：真机结果来自单次现场测试，尚未形成三类器械各 20 次的闭环统计。

---

## 11. 文档索引

| 文档 | 内容 |
|---|---|
| [docs/README.md](docs/README.md) | 文档总入口 |
| [docs/FILES.md](docs/FILES.md) | 全部文件职责 |
| [docs/CONFIG.md](docs/CONFIG.md) | 环境变量与配置字段 |
| [docs/code_structure.md](docs/code_structure.md) | 架构与调用链 |
| [仿真流程](docs/simulation/simulation_pipeline.md) | 仿真数据、训练、评估流程 |
| [仿真基线](docs/results/simulation_baseline.md) | 逐 seed 结果 |
| [真机启动指南](docs/real-robot/startup_guide.md) | 真机逐步操作 |
| [真机标定](docs/calibration/real_calibration.md) | 相机、桌面、基座标定 SOP |
| [真机交接记录](docs/real-robot/piper_real_robot_handoff.md) | 硬件、驱动与现场问题 |
| [结果口径](docs/results/results.md) | 成功率定义与失败标签 |
| [交接索引](HANDOFF.md) | 历史证据导航 |

---

## 12. 许可证

本项目使用 BSD 风格开源许可证，详见 [LICENSE](LICENSE)。第三方模型与网格资源遵循其原始许可证。
