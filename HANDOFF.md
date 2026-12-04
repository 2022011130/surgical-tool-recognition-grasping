# 项目交接索引

> 当前索引更新于 2026-11-29。这里只指向当前事实源与历史证据，避免多份交接文档互相覆盖。

## 当前事实源

| 文档 | 用途 |
|---|---|
| [README.md](docs/README.md) | 项目总览入口（二次上机必读） |
| [PiPER 真机交接总账](docs/real-robot/piper_real_robot_handoff.md) | 当前硬件、实验室实拍、相机参数、实测记录、缺口与安全边界 |
| [docs/CONFIG.md](docs/CONFIG.md) | 环境变量与配置字段 |
| [docs/FILES.md](docs/FILES.md) | 文件职责和脚本分类 |
| [docs/code_structure.md](docs/code_structure.md) | 代码架构与主链路 |
| [仓库整理进度](docs/repo_audit_progress.md) | 本次整理的实际时间、移动/清理记录与回归结果 |
| [仿真基线](docs/results/simulation_baseline.md) + [真机基线](docs/results/real_robot_baseline.md) | 当前出厂配置与全部实测数字的单一事实源 |

## 历史证据

- [2026-11-25 PiPER 状态快照](docs/handoffs/2026-11-25_piper_snapshot.md)：保留三台 RealSense 的 SN/内参、真机空载运动误差和夹爪阈值；正文路径与“当前状态”均属于该日期。
- [2026-11-25 运行故障记录](docs/incidents/2026-11-25_piper_runtime_fault.md)：保留 CAN 双反馈、急停下坠和修复证据，不作为当前操作指南。
- [Forceps 专项修复 Spec](docs/forceps_fix/spec.md) 与 [任务记录](docs/forceps_fix/tasks.md)：已完成的专项修复及当时验收矩阵。

## 方案与汇报素材

- [真实器械识别方案](docs/real-robot/real_tool_recognition_plan.md)：识别扩展方案记录，部分能力已落地，当前实现以 FILES 为准。
- [改进计划与数据需求](docs/improvement_plan_and_data_requirements.md)：2026-11-23 历史方案，保留当时仿真视角。
- [PPT 汇报提纲](docs/presentation/ppt_outline.md)：早期组会结构素材，不作为当前能力清单。
- [PPT 数据素材](docs/presentation/summary_for_ppt.md)：分阶段实验结果汇总；当前回归数字以 README 和整理进度页为准。

## 使用边界

仿真命令可按 README 直接运行。真实机械臂使能、运动、夹爪、固件/零点/限位写入及实时相机操作不属于仓库整理测试；执行前必须单独确认现场动作范围、速度、强制暂停与物理断电位置。
