# 手术器械抓取：UR5 仿真 + PiPER 真机迁移

本仓库同时包含两条链路：

- **UR5 + Robotiq 的 PyBullet 仿真主链路**：手术刀 / 止血钳 / 组织镊的
  “器械建模 → RGB-D 感知 → 抓取参数推理 → 运动执行 → 抬起验收”闭环，
  推理阶段不使用仿真真值（真值只用于生成训练标签和对照上限）。
- **AgileX PiPER + RealSense D435 的真机迁移工具**：标定、采集、识别、
  安全门、PiPER CAN 驱动、监控台与演示入口。真机端到端属于**演示级**
  状态，尚未完成临床级验收，使用前必须阅读第 8 节的安全边界。

> 下载后无需任何外部数据即可运行仿真、单元测试与本地 CI。真机现场数据
> 仓库已包含数据集、现场数据、日志与演示材料；仅 grounding-dino 大模型需从
> Releases 单独下载，见第 4 节。

---

## 目录

1. [当前状态](#1-当前状态)
2. [环境与安装](#2-环境与安装)
3. [快速开始](#3-快速开始)
4. [目录结构](#4-目录结构)
5. [仿真链路](#5-仿真链路)
6. [验收与回归](#6-验收与回归)
7. [数据、训练与标定](#7-数据训练与标定)
8. [真机流程与安全边界](#8-真机流程与安全边界)
9. [已知限制与待办](#9-已知限制与待办)
10. [文档索引](#10-文档索引)
11. [许可](#11-许可)

---

## 1. 当前状态

### 1.1 链路就绪度

| 能力 | 状态 | 说明 |
|---|---|---|
| 仿真抓取（UR5 + Robotiq） | ✅ 可用 | `python demo_grasp.py`；三类器械均可纯物理抓取 |
| 仿真感知（颜色 / 分割 / 抓取网络） | ✅ 可用 | 默认颜色分割；`SEG_SOURCE=net-color` 为部署推荐 |
| 仿真端到端回归 | ✅ 可用 | `diag_e2e.py` 九态统计，只认 `PURE_PHYSICAL` |
| 真机视觉识别（Open Vocab / 分割网络） | ⚠️ 演示级 | 干净视野下三类可检出；偏暗/偏绿会漏检，演示可用量测 JSON 绕过 |
| 真机单把抓取 | ⚠️ 部分完成 | 手术刀已验证“抓起 + 放置”；止血钳受 J5 75° 限位；组织镊仅人工抓取 |
| 真机力反馈 | ⚠️ 间接 | 无 F/T 传感器，仅夹爪扭矩 + 开度，噪声约 ±0.2 N·m |
| 监控台跟随模式 | ✅ 已实现 | `--follow-ws` 订阅广播，不占用 CAN 与相机 |
| 本地 CI | ✅ 全绿 | 110 个 `.py`、169 个单测、pyflakes、标定自检 |

### 1.2 三类器械

| 器械 | 仿真 | 真机 |
|---|---|---|
| 手术刀 `scalpel` | ✅ 抓起 + 放置 | ✅ 已抓起并放到示教 A 点（对中 0.9mm，稳态扭矩 0.17 N·m） |
| 止血钳 `hemostat` | ✅ 抓起 + 放置 | ❌ 两次失败：J5 顶到 75° 限位 / 抬升可达性不足 |
| 组织镊 `forceps` | ✅ 抓起 + 放置 | ⚠️ 仅人工抓取，未留下自动 run 日志 |

> 真机当前**最可靠链路**：`measure_tools_dark.py` 量测三工具 →
> `REAL_PERCEIVED_JSON` 喂入位姿 → `demo_grasp.py` 抓取 →
> `REAL_PLACE_POINTS_JSON` 放置。演示时器械位置不能移动。

---

## 2. 环境与安装

- Python 3.10（实测 3.10.22，conda 环境名 `pybullet310`）
- 训练与推理都在 CPU 上完成，无需 GPU
- GUI 需要桌面环境；`AUTO_GRASP=1` 或 `DEMO_DIRECT=1` 时用 `DIRECT` 模式，
  无显示器也可运行；直接运行 `demo_grasp.py` / `run_demo.bat` 为 GUI 模式

```powershell
# 1) 创建并激活环境（推荐）
conda create -n pybullet310 python=3.10 -y
conda activate pybullet310

# 2) 安装依赖
pip install -r requirements.txt

# 3) 复现本文成绩时使用锁定版本
pip install -r requirements-lock.txt
```

**必须使用项目环境的解释器**：本文所有 `python` 命令均指
`C:\Users\<你>\Miniconda3\envs\pybullet310\python.exe`。系统 PATH 里的
`python` 通常缺 `cv2` / `torch` / `pybullet`，直接跑会报
`No module named 'cv2'`。

- `launch/*.bat` 会按 `PYTHON_EXE` → 常见 conda 路径 → PATH 顺序自动探测解释器；
  也可显式设置 `PYTHON_EXE`。
- `python-can` 用于 PiPER CAN 通信；`pyrealsense2` 仅实时 RealSense 功能需要，
  未包含在主依赖中；CLIP / Grounding DINO 是开放词汇可选后端，默认规则后端
  无额外依赖。
- Windows 上直接调用解释器（未 `conda activate`）时，环境内的
  `_conda_library_bin.pth` 会把 `Library\bin` 前置到 `PATH`，保证 conda 提供的
  DLL 可被找到。
- 本机 numpy 已用 pip wheel（自带 OpenBLAS）替换 conda 的 MKL 构建：conda MKL
  与 torch 自带的 `libiomp5md.dll` 在同一进程初始化会触发 OMP Error #15 并退出。
  重建环境时直接 `pip install numpy`，不要安装 conda 的 mkl 版 numpy。

---

## 3. 快速开始

### 3.1 只跑仿真（下载即用）

```powershell
# 可视化演示：随机摆放三类器械，抓取指定目标
python demo_grasp.py

# 无头自动抓取
$env:AUTO_GRASP="1"; $env:TARGET_TOOL="forceps"; python demo_grasp.py
```

Windows 下也可直接双击 `run_demo.bat`，或双击 `launch/start_hub.bat`
打开统一启动中心。

### 3.2 跑测试与本地 CI

```powershell
# 169 项数学 / 接口 / 目录 / 硬件安全契约
python -m unittest discover -s tests -v

# 本地 CI：语法编译 + 单测 + pyflakes + 标定自检（+ 可选 1 条纯物理 e2e）
python scripts/ci/check.py
python scripts/ci/check.py --skip-e2e      # 不跑仿真抓取，约十余秒
```

### 3.3 真机（必须先读第 8 节）

真机入口是 **fail-closed**：未通过标定检查或未显式打开安全门时拒绝驱动。

```powershell
# 只读预检：不发运动、不使能
python scripts/real/healthcheck.py
python scripts/real/check_calibration.py

# 演示入口（需要现场确认急停与净空）
$env:REAL_GRASP_ENABLE="1"; $env:ARM_BACKEND="real"; $env:ROBOT_MODEL="piper"
$env:REAL_CAMERA="1"
python scripts/real/start_demo.py
```

---

## 4. 目录结构

```text
pybullet_ur5_robotiq/
├── demo_grasp.py              主入口：场景、感知、抓取、验收（仿真 / 真机共用）
├── run_demo.bat               Windows 一键仿真演示
├── requirements.txt           依赖清单
├── requirements-lock.txt      锁定版本，用于复现成绩
├── core/                      库模块（被主入口与脚本共同 import）
│   ├── config.py              仿真空间 / 运动 / 物理参数（SIM_*）
│   ├── robot.py               UR5 + Robotiq85/140 与 PiPER 模型、关节控制
│   ├── grasp_api.py           GraspParam 数据结构 + 夹爪适配器
│   ├── grasp_pipeline.py      抓取执行流水线（趋近 / 下降 / 闭合 / 抬升 / 守卫）
│   ├── perception.py          RGB-D 感知：颜色 / 分割网络 / 开放词汇
│   ├── open_vocab.py          文本指代到候选掩码（规则 / CLIP / Grounding DINO）
│   ├── grasp_net.py           抓取网络：深度图 → 质量 / 角度 / 宽度
│   ├── seg_net.py             分割网络：RGB-D → 逐像素类别
│   ├── tool_model.py          A/B 两档器械几何与物理参数
│   ├── tool_registry.py       config/tools.json 加载与校验
│   ├── camera.py              相机内外参、去畸变、RealSense 数据源、颜色校正
│   ├── calibration_chain.py   识别点 → 机械臂基座的标定变换链
│   ├── calibration_check.py   标定完整性 / 残差判据（真机 fail-closed）
│   ├── safety.py              夹持力 / 接触力 / 关节速度 / 末端高度安全门
│   ├── force_sensor.py        六维 Wrench、仿真接触力、空传感器接口
│   ├── force_control.py       夹持力伺服与滑移检测
│   ├── backend.py             ArmBackend：SimBackend / RealBackend
│   ├── piper_driver.py        PiPER CAN 运动 / 夹爪驱动（限位、限速、反馈一致性）
│   ├── piper_can.py           CAN 总线打开与反馈帧解析（只读部分）
│   ├── runtime_broadcast.py   运行时 WebSocket 广播（关节 / 夹爪 / 相机 / 识别）
│   ├── estop.py               文件 IPC 急停（real_data/ESTOP）
│   ├── grasp_language.py      抓取部位 / 力度的语言条件解析
│   ├── vla.py                 自然语言 → 结构化 intent（规则 / 可选 LLM）
│   ├── policy.py              统一 Observation / Action / 策略接口
│   ├── imitation.py           示教录制、BC 训练与 BCPolicy
│   ├── real_data.py           真实 RGB-D / 掩码 / 位姿 .npz schema
│   ├── run_logger.py          阶段级 JSONL 日志
│   ├── contract.py            验收结果唯一输出出口
│   ├── settings.py            环境变量统一读取与校验
│   ├── hud.py / ui_theme.py   OpenCV HUD 与 Tk 主题
│   └── ...
├── scripts/
│   ├── launcher_hub.py        统一启动枢纽（只负责启动，不替代安全确认）
│   ├── sim/                   仿真侧：采集 / 训练 / 评估 / 验收 / 回归
│   ├── real/                  真机侧：标定 / 采集 / 识别 / PiPER / 监控 / 演示
│   └── ci/                    本地守门：check.py / clean_logs.py
├── tests/test_smoke.py        169 项冒烟与布局契约测试
├── config/                    相机参数、标定汇总、器械注册表
├── data/                      数据集、权重、标定表（全部入库，大模型除外）
├── urdf/  meshes/             UR5 / Robotiq / PiPER 模型与网格
├── launch/                    Windows 分类启动器（仿真 / 相机 / 真机）
├── docs/                      当前指南、真机总账、历史快照、事故与专项记录
├── archive/                   历史脚本与旧产物（不参与主链路，已归档）
├── real_data/                 真机现场数据与标定原始文件（已入库）
└── LICENSE
```

**体积与入库规则**：为了让老师下载后即可复现全部实验，本仓库**已入库**：

- 代码、配置、文档、测试与启动器
- `data/` 下的训练数据集、示教、A/B 档权重、策略权重与标定表
- `real_data/` 下的真机采集、标定原始数据、诊断图与运行日志
- `logs/`、`videos/`、`archive/`、`trial_run/`、`汇报材料/`

**唯一例外**是 grounding-dino 大模型：`data/models/grounding-dino-tiny/model.safetensors`
单文件约 **657MB**，超过 GitHub 普通仓库 100MB/文件的硬上限，因此不放进 Git 历史。
需要真机 open-vocab 时，请从仓库的 **Releases** 页面下载该模型并放回
`data/models/grounding-dino-tiny/`；只跑仿真与测试不需要它。

仓库总体积约 350MB（不含该模型）。如果只需要最小运行集，可只保留 `core/`、
`scripts/`、`config/`、`data/grasp_net/grasp_net_b.pt`、`data/seg_net/`、
`data/policies/bc_grasp.pt` 与测试。

每个文件的详细职责见 [docs/FILES.md](docs/FILES.md)；全部环境变量与相机配置字段
见 [docs/CONFIG.md](docs/CONFIG.md)。

---

## 5. 仿真链路

入口为 `demo_grasp.py`，三条可选链路：

| `GRASP_SOURCE` | 说明 |
|---|---|
| `network`（默认） | 抓取网络从深度图回归质量 / 角度 / 宽度 |
| `perception` | 感知模块的几何抓取点 |
| `geometry-rule` | 仿真真值位姿规则（**当前仿真视觉不可用时的推荐链路**） |

| `SEG_SOURCE` | 说明 |
|---|---|
| `color`（默认） | 颜色分割；仿真器械带区分色标，实测最稳 |
| `net` | 分割网络单独推理 |
| `net-color` | 网络为主、颜色兜底，部署场景推荐 |

### 5.1 关键实现

- **器械几何**：A 档为简化单箱体；B 档为多部件（环柄、双钳口、弹臂），
  质量按部件体积分配，避免零质量 link 只产生接触点不产生接触力。
- **托架**：器械静置在几何中心下方的小托架上，保证真实质心下不翘起。
- **抓取点约束**：端部限位 + 物理标定质量表；止血钳用掩码局部宽度区分
  “宽环柄”与“细钳杆”，避免下降时被指垫顶飞。
- **失败换点重试**：抓取网络返回 top-3 候选（非极大值抑制）；力闭合失败时
  张开、抬回中间高度、平移到次优候选点重新闭合，最多重试 2 次。
- **掉落重抓**：抬升阶段掉回桌面后重新感知、重新预测再抓一次
  （`GRASP_RETRY_ON_DROP`）。
- **夹爪解耦**：`GRIPPER_MODEL` 选择 85 / 140 适配器；140 的关节符号与 85 相反
  （URDF 轴向不同）已单独处理。

### 5.2 仿真视觉的已知问题

当前 PyBullet 版本（build Oct 21 2025）存在渲染回归：**URDF 器械的视觉体在
相机图像中不可见**（桌面与机械臂可见）。因此仿真相机识别不到工具，仿真演示
请使用 `GRASP_SOURCE=geometry-rule`。该问题不影响真机（真机走真实相机）。
代码在视觉未检出时会打印明确提示并回退到几何规则，不会静默失败。

---

## 6. 验收与回归

```powershell
# 端到端验收：三类器械各 6 次，只认纯物理抓取（禁用兜底约束）
python scripts/sim/diag_e2e.py --pure-only --repeat 6

# 安全层验收：默认放行 + 3 种硬停机 + 夹持力软限幅
python scripts/sim/diag_safety.py

# 多种子批量回归：60 次（20 seeds × 3 器械）并行，并与基线逐项对比
python scripts/sim/grasp_seed_sweep.py --seeds 1-20 --tools scalpel,hemostat,forceps `
    --jobs 4 --compare logs/sweep_openblas_full/summary.json
```

`grasp_seed_sweep.py` 为每个 (seed, tool) 起独立子进程，结果写入
`logs/sweep_<source>_<ts>/`（含逐例日志与 `summary.json`）。`--compare` 指定基线
后打印总体 / 分工具差异与逐项回退；**出现回退（基线 OK → 本次失败）时退出码为
1**，可直接用于 CI 守门。

`diag_e2e.py` 的九态：

| 标签 | 含义 |
|---|---|
| `PURE_PHYSICAL` | 纯物理抓取成功（唯一计入通过的口径） |
| `CONSTRAINT_RESCUE` | 靠兜底约束救回，医疗场景不计入成功 |
| `FAIL_SLIP` | 闭合成功但抬升时打滑 |
| `FAIL_NO_CONTACT` | 闭合无有效接触（单侧 / 零接触） |
| `FAIL_NO_LIFT` | 有接触但抬升不足 |
| `FAIL_VISION` | 视觉未识别 / 无有效抓取点 |
| `FAIL_IK` | 趋近阶段 IK 无解 |
| `FAIL_SAFETY` | 安全限幅触发 |
| `FAIL_PHYSICAL` | 兜底物理失败（旧格式兼容） |

加 `--json <path>` 可输出机读结果，便于回归比对。

### 6.1 当前实测（2026-12-04）

| 检查 | 结果 |
|---|---|
| 冒烟与布局契约测试 | **169/169 通过** |
| 本地 CI `--skip-e2e` | **110 个 `.py` 语法 + pyflakes 全过；标定自检 5/5** |
| 本地 CI 完整 | **5 步全过，1 条纯物理端到端冒烟 `PURE_PHYSICAL`** |
| 多种子回归（perception，seeds 1-20 × 3 器械） | 59/60；scalpel 20/20、hemostat 19/20、forceps 20/20（失败 hemostat seed14） |
| rule / BC 策略矩阵（seeds 0-19） | rule 59/60、BC 53/60 |
| 2026-11-29 三轮重复统计 | rule / perception 177/180（98.3%），BC 159/180（88.3%） |
| 真机单把抓取 | 手术刀 ✅；止血钳 ❌（J5 限位）；组织镊 ⚠️ 仅人工 |

> 结果口径：forceps 控制侧实验开关 `BC_FORCE_CLOSE_STOP` / `BC_MISS_RETRY` /
> `BC_REACTIVE_T2` **默认关闭**（同开只是把失败点从 seed1 移到 seed14，未通过
> 零回退约束）。A/B 证据见 [forceps 专项](docs/forceps_fix/spec.md)。

---

## 7. 数据、训练与标定

### 7.1 仿真数据与训练

```powershell
# 采集 300 个场景的抓取数据（B 档）
python scripts/sim/collect_grasp_data.py --scenes 300

# 采集 600 个场景的分割数据（域随机化颜色）
python scripts/sim/collect_seg_data.py --scenes 600

# 训练（CPU）；默认拒绝覆盖已存在权重，确认覆盖加 --force（先备份 .bak）
python scripts/sim/train_grasp_net.py
python scripts/sim/train_seg_net.py

# 物理标定：逐点 3 次试验，dangle<=5° 且 rise>=80mm 记为成功
python scripts/sim/calibrate_grasp_quality.py --trials 3
```

默认权重随 `TOOL_MODEL` 选择：

| TOOL_MODEL | 抓取权重 | 分割权重 | 标定表 |
|---|---|---|---|
| `b`（默认） | `data/grasp_net/grasp_net_b.pt` | `data/seg_net/seg_net_b.pt` | `data/grasp_quality_calib_b.json` |
| `a`（回退） | `data/grasp_net/grasp_net.pt` | `data/seg_net/seg_net.pt` | `data/grasp_quality_calib_a.json` |

### 7.2 真机标定（离线，可先用合成数据自检）

```powershell
# 一键自检（合成数据，不接硬件）：外参 / 桌面 / 基座 / 端到端链 / 阈值判据
python scripts/real/calib_selftest.py

# 标定状态验收：未 PASS 时真机入口拒绝驱动
python scripts/real/check_calibration.py

# 三个求解器都支持 --selftest
python scripts/real/calib_table_plane.py --selftest
python scripts/real/calib_camera_extrinsics.py --selftest
python scripts/real/calib_base_alignment.py --selftest

# 真实数据（npz 键名见各脚本 docstring）；默认只打印，--out 才落盘
python scripts/real/calib_table_plane.py --points real_data/calib/table.npz --out table_plane.json
python scripts/real/calib_camera_extrinsics.py --npz real_data/calib/cam_pts.npz --out cam_extrinsics.json
python scripts/real/calib_base_alignment.py --npz real_data/calib/base_world.npz --invert --out base_world.json
```

- 桌面：世界坐标点云 → 建议 `SIM_TABLE_HEIGHT`，同时报告倾角、内点率与残差；
- 相机外参：世界点 + 像素（带深度走 3D-3D SVD，无深度走 DLT-PnP）→ `R, t` 与重投影误差；
- 基座对齐：同一批末端点的 `base` / `world` 坐标 → `world <- base` 刚体变换。

汇总模板见 [config/calibration.json](config/calibration.json)：`null` 即未标定，
三项填全且 `_status` 改为 `done` 后 `check_calibration.py` 必须 PASS。仓库中的
`config/calibration.json` 是**本实验室工位的一次标定结果**，换电脑 / 换工位
必须重新标定。完整采集 / 阈值 / 失败对照见
[真机标定 SOP](docs/calibration/real_calibration.md)。

---

## 8. 真机流程与安全边界

### 8.1 必须遵守

1. **标定 fail-closed**：`check_calibration.py` 未 PASS → `demo_grasp` 拒绝驱动
   （应急可 `ALLOW_UNCALIBRATED=1` 降级，但不建议）。
2. **运动到位稳定计数**：`PIPER_SETTLE_STABLE=3`（连续 3 帧稳定才算到位）。
3. **安全兜底**：`SAFETY_Z_MIN=0.02`（末端最低 2cm）+ `FORCE_TARGET_N=6`（夹持力默认 6N）。
4. **真机首次抓取走规则 / 感知链路**：不要直接上 BC。
5. **成功判据**：默认 `REAL_TOOL_TRACKER=vision`；跟踪不到输出 **UNVERIFIED**
   （既不算成功，也不把“无法确认抬起”算成失败）。
6. **进程纪律**：停止真机程序必须杀进程树（`taskkill /F /T /PID`），否则残留
   Python 进程会占死 USB-CAN 适配器；每次上机前先 `tasklist` 确认无残留。
7. **急停走文件 IPC**：页面 / 桌面按钮写 `real_data/ESTOP`，抓取循环 20Hz 轮询软停，
   不占用 CAN。

### 8.2 演示级真机链路

```text
measure_tools_dark.py          量测三工具位姿 → measured_tools.json
        │
        ├─ REAL_PERCEIVED_JSON=measured_tools.json
        ▼
demo_grasp.py                  抓取（真机后端，fail-closed）
        │
        ├─ REAL_PLACE_POINTS_JSON=place_points.json
        ▼
放置到示教 A 点
```

- 启动器：`launch/start_real_grasp.bat`（会进入真实硬件链路）。
- 监控：`python scripts/real/monitor_app.py --follow-ws` 或
  `launch/start_monitor_follow.bat`，只订阅 `ws://127.0.0.1:8765/`，
  不打开 CAN / 相机；断线 1s 重连。
- 跟随模式禁用真机控制与急停发送（该进程无 CAN 句柄），急停以抓取进程窗口、
  页面按钮或物理断电为准。

### 8.3 环境变量速查（真机必设）

| 变量 | 值 | 作用 |
|---|---|---|
| `REAL_GRASP_ENABLE` | `1` | 允许驱动（安全门） |
| `ARM_BACKEND` | `real` | 启用 PiPER 后端 |
| `ROBOT_MODEL` | `piper` | 加载 PiPER 模型 |
| `REAL_CAMERA` | `1` | 启用 RealSense |
| `PIPER_CAN_CHANNEL` | `002B...:0` | 指定目标臂，避免驱动另一台 |
| `BROADCAST_STATE` | `1`（默认） | 启动运行时广播器 |
| `BROADCAST_PORT` | `8765`（默认） | WebSocket 端口 |

完整清单见 [docs/CONFIG.md](docs/CONFIG.md)。

---

## 9. 已知限制与待办

以下各项均已写入文档，不伪装成已解决：

1. **在线识别不稳**：画面偏暗或偏绿时 open-vocab 会整帧漏检。当前演示用
   `measure_tools_dark.py` 量测 JSON 绕过（`REAL_PERCEIVED_JSON`），
   因此**演示时器械位置不能移动**。已做颜色校正与逐类/组合策略对比，
   真机采用“scalpel/hemostat 走组合 open-vocab、forceps 走 net 分割”的分工。
   识别前会检查亮度 / 对比度，偏低时打印明确告警；`PERCEPTION_AUTO_CLAHE=1`
   可开启低光增强（默认关闭，不改变历史基线）。
2. **三工具完成度不齐**：手术刀 ✅ 抓起 + 放置；止血钳 ❌ 两次因 J5 顶到 75°
   限位失败（真机实际约 71.8°）；组织镊仅人工抓取，未留下自动 run 日志。
3. **抬升策略**：器械 x > 233mm 时竖直抬升无解；已加“允许转腕”兜底，
   但真机尚未验证成功率。可达性分析见
   [grasp_reachability_2026-12-04.md](docs/real-robot/grasp_reachability_2026-12-04.md)。
4. **力反馈**：无 F/T 传感器，只能看夹爪扭矩 + 开度，扭矩噪声约 ±0.2 N·m，
   阈值不能设高（当前 `PIPER_TOUCH_TORQUE_NM=0.10`）。
5. **工作面高度**：绿色本子 +22mm 是估计值，建议用卡尺复核
   （`REAL_WORK_SURFACE_OFFSET_MM`）；视觉 z 比真机低约 2~3cm。
6. **仿真视觉不可用**：当前 PyBullet 版本渲染不出 URDF 器械视觉体，
   仿真演示只能用 `GRASP_SOURCE=geometry-rule`；代码已加明确回退提示。
7. **监控台跟随模式**：`--follow-ws` 与 `launch/start_monitor_follow.bat`
   已实现并提供 selftest / 假广播联调入口，真机联调仍需现场确认。
8. **工作区基线**：仓库已按模块整理并提交基线；数据集、现场数据与日志均已入库，
   仅 grounding-dino 大模型需从 Releases 下载。

---

## 10. 文档索引

| 文档 | 内容 |
|---|---|
| [docs/README.md](docs/README.md) | 项目总览导航（仿真 / 真机 / 实验 / 标定 / 可视化） |
| [docs/CONFIG.md](docs/CONFIG.md) | 全部环境变量与相机配置字段 |
| [docs/FILES.md](docs/FILES.md) | 逐文件职责与脚本分类 |
| [docs/code_structure.md](docs/code_structure.md) | 代码架构与调用链 |
| [docs/results/simulation_baseline.md](docs/results/simulation_baseline.md) | 仿真基线（逐 seed 成功率） |
| [docs/results/real_robot_baseline.md](docs/results/real_robot_baseline.md) | 真机基线（UNVERIFIED 占比） |
| [docs/calibration/real_calibration.md](docs/calibration/real_calibration.md) | 真机标定完整 SOP |
| [docs/real-robot/piper_real_robot_handoff.md](docs/real-robot/piper_real_robot_handoff.md) | PiPER 真机总账 |
| [docs/real-robot/startup_guide.md](docs/real-robot/startup_guide.md) | 真机启动操作指南 |
| [docs/real-robot/overnight_2026-12-04.md](docs/real-robot/overnight_2026-12-04.md) | 2026-12-04 通宵记录（识别、身高、现场实测） |
| [docs/simulation/simulation_pipeline.md](docs/simulation/simulation_pipeline.md) | 仿真完整流程 |
| [docs/repo_audit_progress.md](docs/repo_audit_progress.md) | 仓库整理与回归实时进度 |
| [HANDOFF.md](HANDOFF.md) | 短交接索引（指向事实源与历史证据） |

历史快照、事故记录和已完成的 Forceps 专项修复分别位于
`docs/handoffs/`、`docs/incidents/`、`docs/forceps_fix/`，正文保留其发生日期。

---

## 11. 许可

见 [LICENSE](LICENSE)。本项目基于 `pybullet_ur5_robotiq` 修改。
