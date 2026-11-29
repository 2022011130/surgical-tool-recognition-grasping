# 结果口径（单一事实源）

更新：2026-11-29。历史文档保留各自发生日期的数字；本页只记录**当前出厂配置**的实测结果。
与本文不一致的旧数字，以本文为准并视为历史记录。

## 出厂配置

| 项 | 当前值 |
|---|---|
| 器械档位 / 夹爪 | `TOOL_MODEL=b` / `GRIPPER_MODEL=85` |
| 识别来源 | 仿真 `SEG_SOURCE=color`；`ARM_BACKEND=real` 时 `net` |
| 抓取参数来源 | `GRASP_SOURCE=network` |
| 验收口径 | `GRASP_ALLOW_CONSTRAINT=0`（兜底约束救回不计成功） |
| forceps 控制实验 | `BC_FORCE_CLOSE_STOP=0`、`BC_MISS_RETRY=0`、`BC_REACTIVE_T2=0`（默认关闭） |
| 感知截断恢复 | `PERCEPTION_TRUNC_RECOVER=0`（实验，默认关闭） |

## 测试与验收

| 检查 | 当前结果 | 证据 |
|---|---|---|
| 冒烟 / 契约测试 | **160/160** | [unittest 日志](../logs/repo_audit_20261129_final/unittest.log) |
| 快速端到端（scalpel seed1，无头） | **PURE_PHYSICAL** | `logs/verify_after_fix.log` |
| 安全层验收 | **5/5**（2026-11-29 历史复测） | `logs/repo_audit_20261129_004113/` |
| 标定链自检 | **3/3** | 同上 |

## 抓取矩阵

固定种子矩阵，`seeds 0–19`，与 perception 的 `seeds 1–20` 不混算。

| 管线 | 结果 | 失败 seed（2026-11-28 参考） |
|---|---|---|
| 规则原语 | **59/60** | forceps 0/20、scalpel 0/20、hemostat 1/20 |
| BC 行为克隆 | **53/60** | forceps 1（seed1）、scalpel 2（seed4/8）、hemostat 4（seed1/4/7/13） |
| forceps BC 三项实验同开 | 19/20 | seed14（**未验收，默认关闭**） |

forceps seed1 为"感知截断 + 下降顶滑"双重残留；三项控制实验只是把失败点换到 seed14，
不满足"其余 19 粒零回退"，故不作为默认配置。证据与结论见
[forceps 专项第 7/8 节](forceps_fix/spec.md)。

**2026-11-29 收尾重构后复核（BC，seeds 0–19）**：forceps **19/20**（败 1）、scalpel
**18/20**（败 4/8）、hemostat **16/20**（败 1/4/7/13），合计 **53/60**，失败 seed 与上表
逐项一致（`logs/regression_bc_forceps.log` 等）。

## 感知回归（perception 管线）

`seeds 1–20 × 3 器械` 共 60 例：**52/60**（scalpel 20/20、hemostat 13/20、forceps 19/20）。
相对 2026-11-27 旧算法基线 60/60 存在 **8 项 OK→FAIL**，是当前保留的红色事实，
不作为"全部通过"对外表述。详见 [整理进度](repo_audit_progress.md)。

**2026-11-29 收尾重构后全量复核（rule，seeds 1–20 × 3 器械）**：本次 **52/60**
（scalpel 20/20、hemostat 13/20、forceps 19/20），与 2026-11-29 基线
`logs/repo_audit_20261129_004113/perception_sweep/summary.json` **逐项完全一致（差 +0，
无 OK→FAIL / FAIL→OK）**。证据：`logs/sweep_perception_20261129_161902/summary.json`、
`logs/regression_rule_default.log`。说明本轮 `_safe_zone_adjust` 去重与同帧深度改动零行为漂移。

## 真机

- 仅完成离线链路与无硬件自检；`config/calibration.json` 仍为 unfilled，未做现场标定与实时抓取验收。
- 真机后端无 F/T 与末端真值，抓取验收只输出 **UNVERIFIED**，不会计为成功。
