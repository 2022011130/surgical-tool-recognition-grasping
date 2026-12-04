# PiPER + RealSense 手术器械抓取系统 — 项目总览

> 本文档是整个仓库的入口导航，把仿真流程、真机流程、实验数据、标定 SOP、
> 可视化与小程序、技术总结全部串起来。两天后二次真机上机，请先跑完
> **[真机上机前一键准备](#-真机上机前一键准备)**，再看下面的闭环。

---

## 🚀 快速开始（二次上机前必读）

```powershell
# 0. 安装新增依赖（上次没有）
pip install websockets

# 1. 一键预检（真机电脑上跑；会检查标定/CAN/相机/广播器依赖/夹爪/限位/安全兜底）
.\scripts\real\preflight.ps1

# 2. 如预检报标定 FAIL（第二次上机大概率是这个——上次没完整闭环）
.\scripts\real\run_calibration.ps1        # 按 Phase 0→4 依次交互执行
.\scripts\real\run_calibration.ps1 -Phase 0    # 只跑离线预检
.\scripts\real\run_calibration.ps1 -Phase 1    # 只跑相机外参

# 3. 启动真机 demo_grasp（终端 A）
$env:REAL_GRASP_ENABLE="1"
$env:ARM_BACKEND="real"
$env:ROBOT_MODEL="piper"
$env:REAL_CAMERA="1"
python demo_grasp.py

# 4. 打开可视化（终端 B，同一台真机电脑）
python scripts/real/dashboard.py
# → 浏览器访问 http://<本机器IP>:8899/

# 5. 小程序远程看（手机或同局域网浏览器）
#   miniapp/piper-monitor → npm install → npm run build:h5
#   或者直接导入微信开发者工具 → 小程序里填 ws://<真机IP>:8765
```

---

## 📚 文档导航

### 🔧 配置与架构
| 文件 | 内容 | 什么时候读 |
|------|------|-----------|
| [CONFIG.md](CONFIG.md) | 所有环境变量（PIPER_*/BROADCAST_*/GRASP_* 等）及其默认值 | 改参数时先查这个 |
| [FILES.md](FILES.md) | 仓库全部文件清单与职责 | 找文件用 |
| [code_structure.md](code_structure.md) | 代码架构与调用链（核心模块间怎么串） | 改代码前先看 |
| [repo_audit_progress.md](repo_audit_progress.md) | 审计进度（160+ 项验收清单项） | CI / 回归时参考 |

### 🤖 真机（Real PiPER + D435）
| 文件 | 内容 |
|------|------|
| [calibration/real_calibration.md](calibration/real_calibration.md) | 真机标定完整 SOP（相机外参→桌面→基座） |
| [calibration/calib_acceptance_report_template.md](calibration/calib_acceptance_report_template.md) | 标定验收报告模板 |
| [calibration/calibration_failure_guide.md](calibration/calibration_failure_guide.md) | 标定失败对照表（新增） |
| [real-robot/piper_real_robot_handoff.md](real-robot/piper_real_robot_handoff.md) | 首次真机上机交接记录 |
| [real-robot/real_tool_recognition_plan.md](real-robot/real_tool_recognition_plan.md) | 真机视觉识别方案 |
| [real-robot/startup_guide.md](real-robot/startup_guide.md) | **真机完整启动操作指南（二次上机版，step-by-step）** |
| [real-robot/preflight_checklist.md](real-robot/preflight_checklist.md) | 二次上机前核对清单（打印版） |
| [real-robot/runtime_broadcast_arch.md](real-robot/runtime_broadcast_arch.md) | 运行时广播器 + dashboard + 小程序架构说明 |
| [real-robot/grasp_reachability_2026-12-04.md](real-robot/grasp_reachability_2026-12-04.md) | **抓取点/放置点可达性分析（J5 限位根因、竖直抬升边界、抬升策略）** |
| [real-robot/overnight_2026-12-04.md](real-robot/overnight_2026-12-04.md) | 2026-12-04 通宵记录（识别修复、工作面高度、现场实测） |
| [real-robot/night_campaign_2026-12-03.md](real-robot/night_campaign_2026-12-03.md) | 通宵抓取编排器试跑记录 |

> **真机当前最可靠链路（2026-12-04 已实测成功：手术刀抓起并放到示教 A 点）**
> `measure_tools_dark.py` 量测三工具 → `REAL_PERCEIVED_JSON` 喂入位姿 → `demo_grasp.py` 抓取
> → `REAL_PLACE_POINTS_JSON` 放置。启动参数与可达性结论见
> [grasp_reachability_2026-12-04.md](real-robot/grasp_reachability_2026-12-04.md)。

### 🧪 仿真（PyBullet）
| 文件 | 内容 |
|------|------|
| [simulation/simulation_pipeline.md](simulation/simulation_pipeline.md) | 仿真完整流程步骤（规则/感知/BC 三链路） |
| [results/simulation_baseline.md](results/simulation_baseline.md) | 仿真基线（逐 seed 成功率；必须保持） |
| [results/real_robot_baseline.md](results/real_robot_baseline.md) | 真机上次基线（UNVERIFIED 占比） |
| [results/results.md](results/results.md) | 旧版结果汇总 |

### 🛠️ 技术总结（每次改动的落点）
| 文件 | 内容 |
|------|------|
| [technical-notes/2026-11-30-runtime-broadcast-and-safety-gates.md](technical-notes/2026-11-30-runtime-broadcast-and-safety-gates.md) | **本次改动（标定门禁 + 广播器 + 稳定判定 + 小程序）** |

### 📂 其他
- [incidents/](incidents/) — 真机故障记录
- [handoffs/](handoffs/) — 真机交接快照
- [forceps_fix/](forceps_fix/) — 镊子修复子项目
- [presentation/](presentation/) — PPT 相关

---

## 🏗️ 仓库目录总览

```
pybullet_ur5_robotiq/
├── demo_grasp.py              # 主入口（仿真/真机共用；真机 fail-closed）
├── config/                    # 标定 JSON + 相机内参 + 机器人 URDF
├── core/                      # 35 个核心模块
│   ├── piper_driver.py        # 真机 CAN 驱动（含稳定计数）
│   ├── calibration_check.py   # 标定门禁（fail-closed）
│   ├── runtime_broadcast.py   # ⭐ 运行时广播器（WebSocket 8765）
│   ├── backend.py             # 执行层后端（sim/real）
│   ├── grasp_pipeline.py      # 抓取流水线
│   ├── perception.py          # 识别 + 深度反投影
│   ├── robot.py               # 机器人模型 + FK/DH
│   ├── camera.py              # RealSense / 合成相机
│   └── ...
├── scripts/
│   ├── ci/check.py            # CI 一键脚本（5 步 ~49s）
│   ├── real/                  # ⭐ 真机脚本合集（50 个）
│   │   ├── run_calibration.ps1     # 标定一键闭环
│   │   ├── preflight.ps1           # 上机前预检
│   │   ├── healthcheck.py          # 7 项健康检查
│   │   ├── check_calibration.py    # 标定门禁命令行
│   │   ├── calib_collect_*.py      # 标定采集（相机/桌面/基座）
│   │   ├── calib_*.py              # 标定求解器
│   │   ├── dashboard.py            # 本地 Web 可视化（HTTP 8899）
│   │   └── ...
│   └── sim/                   # 仿真辅助脚本
├── real_data/                 # 标定采集原始数据（.npz）
├── logs/                      # 运行时日志 / 预检 JSON
├── miniapp/piper-monitor/     # ⭐ 监控小程序（Taro 4.1.9）
│   ├── src/pages/monitor/     #   实时监控 tab
│   ├── src/pages/settings/    #   连接设置 tab
│   ├── src/components/        #   JointBar / StatusCard / GripperGauge
│   └── src/services/ws.ts     #   WebSocket 单例客户端
└── docs/                      # ⭐ 本文档导航下全部内容
```

---

## 🛡️ 真机安全约束（必须记住）

1. **标定 fail-closed**：`check_calibration.py` 未 PASS → `demo_grasp` 拒绝驱动（除非 `ALLOW_UNCALIBRATED=1` 降级）
2. **运动到位稳定计数**：`PIPER_SETTLE_STABLE=3`（默认 3 帧连续稳定才算到位，防单次抖动误判）
3. **安全兜底**：`SAFETY_Z_MIN=0.02`（末端最低高度 2cm）+ `FORCE_TARGET_N=6`（夹持力默认 6N）
4. **真机首次抓取走规则链路**：`GRASP_SOURCE=perception` 或 `geometry-rule`，不要直接上 BC
5. **真机成功判据**：默认 `REAL_TOOL_TRACKER=vision`（抓取前后用视觉确认抬起），识别不到 → UNVERIFIED

---

## 📊 仿真基线（必须保持）

| 链路 | seeds 0-19 成功率 | 备注 |
|------|------------------|------|
| 规则 | 59/60 | 仅 hemostat seed0 失败 |
| 感知 | 59/60 | 仅 hemostat seed14 失败 |
| BC | 53/60 | |

CI 回归：`python scripts/ci/check.py`（~49s，5 步全绿才算过）

---

## 🎛️ 环境变量速查（真机必设）

| 变量 | 值 | 作用 |
|------|----|------|
| `REAL_GRASP_ENABLE` | `1` | 允许驱动（安全门） |
| `ARM_BACKEND` | `real` | 启用 PiPER 后端 |
| `ROBOT_MODEL` | `piper` | 加载 PiPER 模型 |
| `REAL_CAMERA` | `1` | 启用 RealSense |
| `BROADCAST_STATE` | `1`（默认） | 启动运行时广播器 |
| `BROADCAST_PORT` | `8765`（默认） | WebSocket 端口 |

完整列表见 [CONFIG.md](CONFIG.md)
