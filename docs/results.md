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
| forceps 规则力控 | `FORCE_TARGET_FORCEPS_N=0`（默认关闭；两种来源实测 20/20） |
| perception 宽器械特例 | `PERCEPTION_LEGACY_TOOLS=hemostat`（perception 源跳过沿轴守卫/高度对齐/力控闭合） |
| 感知截断恢复 | `PERCEPTION_TRUNC_RECOVER=0`（实验，默认关闭） |

## 测试与验收

| 检查 | 当前结果 | 证据 |
|---|---|---|
| 冒烟 / 契约测试 | **161/161** | [unittest 日志](../logs/unittest_perception_fix.log) |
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

**2026-11-29 perception 回退修复后复核（BC，seeds 0–19）**：合计 **53/60**，失败集合
forceps{1}、scalpel{4,8}、hemostat{1,4,7,13}，与基线**逐 seed 完全一致，零漂移**；
平均抬升 96mm。本次改动只作用于规则/感知路径，BC rollout 未受影响（实测确认）。

**2026-11-29 主入口拆分后复核**：`_run_policy_rollout` 迁到 `core/policy_rollout.py`、
抓取执行阶段迁到 `core/grasp_pipeline.py`（`main` 由约 1250 行降到约 490 行）后，
三组链路各跑一遍，失败集合与拆分前**逐 seed 一致**：

| 链路 | 结果 | 失败 seed |
|---|---|---|
| perception（seeds 1–20 ×3） | **59/60** | hemostat 14 |
| 规则（seeds 0–19） | **59/60** | hemostat 0 |
| BC（seeds 0–19） | **53/60**（平均抬升 96mm） | forceps 1；scalpel 4/8；hemostat 1/4/7/13 |

证据：`logs/sweep_perception_after_grasp_split2/summary.json`、
`logs/sweep_rule_after_grasp_split/summary.json`、
`logs/regression_bc_after_grasp_split.log`；单测 161/161
（`logs/unittest_split_grasp.log`）。

## 感知回归（perception 管线）

`seeds 1–20 × 3 器械` 共 60 例：**59/60**（scalpel 20/20、hemostat 19/20、forceps 20/20）。
唯一残留：hemostat seed14（`FAIL_SLIP`，物理顶滑）。2026-11-27 旧算法基线为 60/60。

2026-11-29 定位结论：相对旧基线的 8 项 OK→FAIL 由 11-27 之后新增的三项仿真真值启发式
（沿轴守卫、力控闭合、闭环高度对齐）叠加造成，不是本轮重构引入。按“来源+器械”定向
关闭后恢复 7 项：

| 配置 | hemostat（seeds 1–20） | 说明 |
|---|---|---|
| 三项全开（修复前） | 13/20 | 8、9、10、12、13、14、19 失败 |
| perception 源 + hemostat 全关 | **19/20** | `logs/ab_hemostat_all_off_full/summary.json` |

forceps 关力控后两种来源均 20/20（`logs/ab_forceps_force_off_full/`、
`logs/ab_rule_forceps_force_off/`）；但 network/规则源的 hemostat 必须保留力控，
关掉会掉到 16/20（`logs/ab_rule_hemostat_force_off/`），因此特例按来源而非全局关闭。

**2026-11-29 修复后全量复核**：**59/60**，证据
`logs/sweep_perception_after_legacy/summary.json`。

## 规则链路（network 源，seeds 0–19）

**59/60**（scalpel 20/20、hemostat 19/20、forceps 20/20），唯一失败 hemostat seed0，
与 2026-11-28 参考失败集合**逐 seed 一致，零回退**。证据
`logs/sweep_rule_after_legacy/summary.json`。

## 真机

- 仅完成离线链路与无硬件自检；`config/calibration.json` 仍为 unfilled，未做现场标定与实时抓取验收。
- 真机后端无 F/T 与末端真值，抓取验收只输出 **UNVERIFIED**，不会计为成功。
