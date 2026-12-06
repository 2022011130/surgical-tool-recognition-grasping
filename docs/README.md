# 文档索引

本目录按“架构与配置、仿真、真机、标定、结果、历史记录”组织。当前能力与限制以根目录 [README](../README.md) 为准；历史文档仅用于复盘，不代表当前状态。

## 1. 快速开始

| 文档 | 内容 |
|---|---|
| [项目 README](../README.md) | 项目简介、安装、快速开始、已知限制 |
| [执行路线图与未完成清单](roadmap.md) | 四器械阶段的整体规划、已完成项、真实缺口、依赖与下一步顺序 |
| [数据集规范](dataset_spec.md) | 仿真/真机 RGB-D、掩码、6D 位姿与划分口径 |
| [文件职责](FILES.md) | 仓库全部文件的职责与边界 |
| [配置说明](CONFIG.md) | 环境变量、相机与标定配置字段 |
| [交接索引](../HANDOFF.md) | 历史证据与阶段记录导航 |

## 2. 架构与设计

| 文档 | 内容 |
|---|---|
| [代码架构](code_structure.md) | 模块划分、调用链与数据流 |
| [改进计划与数据需求](improvement_plan_and_data_requirements.md) | 2026-11-23 历史方案，保留当时分析 |
| [整理与回归进度](repo_audit_progress.md) | 仓库整理、回归与验收进度 |

## 3. 仿真

| 文档 | 内容 |
|---|---|
| [仿真流程](simulation/simulation_pipeline.md) | 数据采集、训练、评估与验收流程 |
| [仿真基线](results/simulation_baseline.md) | 逐 seed 成功率与失败标签 |
| [结果口径](results/results.md) | 成功率定义、统计口径与复现命令 |

## 4. 真机

| 文档 | 内容 |
|---|---|
| [真机启动指南](real-robot/startup_guide.md) | 二次上机的逐步操作说明 |
| [上机前核对清单](real-robot/preflight_checklist.md) | 预检项目与安全确认 |
| [PiPER 真机交接](real-robot/piper_real_robot_handoff.md) | 硬件、驱动、CAN 与现场问题记录 |
| [真实器械识别方案](real-robot/real_tool_recognition_plan.md) | 真实数据采集、训练与验收门槛 |
| [运行时广播架构](real-robot/runtime_broadcast_arch.md) | WebSocket 广播、监控台与小程序 |
| [抓取可达性分析](real-robot/grasp_reachability_2026-12-04.md) | J5 限位、竖直抬升边界与抬升策略 |
| [2026-12-04 通宵记录](real-robot/overnight_2026-12-04.md) | 识别修复、工作面高度与现场实测 |
| [2026-12-03 通宵编排](real-robot/night_campaign_2026-12-03.md) | 通宵抓取编排器试跑记录 |
| [真机抓取状态](real-robot/real_grasp_status_2026-12-03.md) | 现场状态与失败项 |
| [安全抓取监控](real-robot/safe_grasp_monitor/spec.md) | 监控模式与安全约束 |
| [真机基线](results/real_robot_baseline.md) | 真机结果与 UNVERIFIED 占比 |

## 5. 标定

| 文档 | 内容 |
|---|---|
| [真机标定 SOP](calibration/real_calibration.md) | 相机外参、桌面平面、基座对齐 |
| [标定失败排查](calibration/calibration_failure_guide.md) | 常见失败现象与处理 |
| [标定验收报告模板](calibration/calib_acceptance_report_template.md) | 现场记录模板 |

## 6. 历史记录

| 文档 | 内容 |
|---|---|
| [2026-11-25 PiPER 状态快照](handoffs/2026-11-25_piper_snapshot.md) | 当时的相机 SN/内参、空载误差与夹爪阈值 |
| [2026-11-25 运行故障](incidents/2026-11-25_piper_runtime_fault.md) | CAN 双反馈、急停下坠与修复证据 |
| [Forceps 修复 Spec](forceps_fix/spec.md) | 镊子抓取专项修复与验收矩阵 |
| [Forceps 任务记录](forceps_fix/tasks.md) | 专项修复的任务与结果 |
| [运行时广播与安全门](technical-notes/2026-11-30-runtime-broadcast-and-safety-gates.md) | 广播器、标定门禁与稳定判定 |

## 7. 附件

| 路径 | 内容 |
|---|---|
| [assets/piper_real_robot_handoff/](assets/piper_real_robot_handoff/) | 厂商资料文本与实验室实拍图 |
