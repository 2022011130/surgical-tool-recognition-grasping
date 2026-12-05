# 结果口径（单一事实源）

更新：2026-12-06。历史文档保留各自发生日期的数字；本页只记录**当前出厂配置**的实测结果。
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
| 完整 CI / 契约测试 | **216/216；CI 5/5**（2026-12-06） | `python scripts/ci/check.py`；含 scalpel seed0 PURE_PHYSICAL |
| 快速端到端（scalpel seed1，无头） | **PURE_PHYSICAL** | `logs/verify_after_fix.log` |
| 安全层验收 | **5/5**（2026-11-29 历史复测） | `logs/repo_audit_20261129_004113/` |
| 标定链自检 | **5/5**（2026-12-06 完整 CI） | `python scripts/real/calib_selftest.py` |
| 新离线栈集成回归 | **59/60**（perception，seeds 0–19） | `logs/sweep_integrated_20261206/summary.json`；与蓝布基线逐 seed 一致 |
| 安全开启冒烟 | **3/3**（三类，seed0） | `logs/sweep_safety_on_final_20261206/summary.json`；不是 60 例安全全开回归 |

2026-12-06 集成回归的唯一失败为 forceps seed14 `FAIL_SLIP`，scalpel 20/20、hemostat 20/20、forceps 19/20。安全路径开发中修复了“合并夹爪各 link 的 AABB 把指间空区算成实体”的误报，最终改为逐 link 检查并加入回归测试。

## 抓取矩阵

固定种子矩阵，`seeds 0–19`，与 perception 的 `seeds 1–20` 不混算。

| 管线 | 结果 | 失败 seed（2026-11-28 参考） |
|---|---|---|
| 规则原语 | **59/60** | forceps 0/20、scalpel 0/20、hemostat 1/20 |
| BC 行为克隆 | **53/60** | forceps 1（seed1）、scalpel 2（seed4/8）、hemostat 4（seed1/4/7/13） |
| forceps BC 三项实验同开 | 19/20 | seed14（**未验收，默认关闭**） |

forceps seed1 为"感知截断 + 下降顶滑"双重残留；三项控制实验只是把失败点换到 seed14，
不满足"其余 19 粒零回退"，故不作为默认配置。证据与结论见
[forceps 专项第 7/8 节](../forceps_fix/spec.md)。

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

## 多轮重复统计（2026-11-29）

在收尾重构（`core.contract` / `core.settings`）之后，将三条链路各重复 **3 轮**，
每轮种子集合固定（rule 0–19、perception 1–20、BC 0–19），每轮都是独立进程重跑。
三轮结果**逐 seed 完全相同**，说明当前配置下结果稳定、重构零漂移。

| 链路 | 器械 | R1 | R2 | R3 | 合计 | 成功率 | Wilson 95% |
|---|---|---|---|---|---|---|---|
| 规则(network) | 镊子 | 20/20 | 20/20 | 20/20 | **60/60** | 100.0% | [94.0%, 100.0%] |
| 规则(network) | 止血钳 | 19/20 | 19/20 | 19/20 | **57/60** | 95.0% | [86.3%, 98.3%] |
| 规则(network) | 手术刀 | 20/20 | 20/20 | 20/20 | **60/60** | 100.0% | [94.0%, 100.0%] |
| 规则(network) | **合计** | 59/60 | 59/60 | 59/60 | **177/180** | 98.3% | [95.2%, 99.4%] |
| 感知(perception) | 镊子 | 20/20 | 20/20 | 20/20 | **60/60** | 100.0% | [94.0%, 100.0%] |
| 感知(perception) | 止血钳 | 19/20 | 19/20 | 19/20 | **57/60** | 95.0% | [86.3%, 98.3%] |
| 感知(perception) | 手术刀 | 20/20 | 20/20 | 20/20 | **60/60** | 100.0% | [94.0%, 100.0%] |
| 感知(perception) | **合计** | 59/60 | 59/60 | 59/60 | **177/180** | 98.3% | [95.2%, 99.4%] |
| BC 策略 | 镊子 | 19/20 | 19/20 | 19/20 | **57/60** | 95.0% | [86.3%, 98.3%] |
| BC 策略 | 止血钳 | 16/20 | 16/20 | 16/20 | **48/60** | 80.0% | [68.2%, 88.2%] |
| BC 策略 | 手术刀 | 18/20 | 18/20 | 18/20 | **54/60** | 90.0% | [79.9%, 95.3%] |
| BC 策略 | **合计** | 53/60 | 53/60 | 53/60 | **159/180** | 88.3% | [82.8%, 92.2%] |

失败标签矩阵（每轮完全相同，次数为 3 轮合计）：

| 链路 | 器械 | 失败标签 | 次数 |
|---|---|---|---|
| 规则(network) | 止血钳 | `FAIL`（早期中止，视觉未识别） | 3 |
| 感知(perception) | 止血钳 | `FAIL_SLIP` | 3 |
| BC 策略 | 镊子 | `FAIL_POLICY` | 3 |
| BC 策略 | 止血钳 | `FAIL_POLICY` | 12 |
| BC 策略 | 手术刀 | `FAIL_POLICY` | 6 |

口径与解读：

- 上表是**每轮试验合并**的 k/n；Wilson 区间按合并后的 k/n 估计，**未做配对检验**。
  同一批种子跨轮重复，三轮并非独立样本，区间只作描述性参考，不宜直接当作显著性结论。
- 总体看规则/感知 98.3% 与 BC 88.3% 的 Wilson 区间不重叠（95.2% vs 92.2%），
  差距主要体现在 BC 的 hemostat（80.0%，失败固定为 seed 1/4/7/13）与 scalpel；
  但按器械拆分后区间有重叠，样本量不足以对单器械差距下强结论。
- BC 的 `FAIL_POLICY` 是 `[策略验收] FAIL` 的统一标签；细分根因需要策略内部日志，
  当前未纳入自动分类。单轮历史数字（59/60、53/60）保留在下方各节，不被本表覆盖。

复现命令（`logs/` 已随仓库入库，可直接查看或本地重跑）：

```powershell
# 每轮：
python scripts/sim/grasp_seed_sweep.py --seeds 0-19 --tools scalpel,hemostat,forceps `
    --jobs 4 --source network --out logs/stats/rule_r1
python scripts/sim/grasp_seed_sweep.py --seeds 1-20 --tools scalpel,hemostat,forceps `
    --jobs 4 --source perception --out logs/stats/perception_r1
python scripts/sim/eval_policy.py --bc-only --policy data/policies/bc_grasp.pt `
    --tools scalpel --seeds 20 --seed-base 0 --timeout 400 --json logs/stats/bc_r1_scalpel.json
# （hemostat / forceps 各跑一次，同一轮用 + 连接汇总）
python scripts/sim/aggregate_sweeps.py --rule logs/stats/rule_r1/summary.json `
    ... --bc "logs/stats/bc_r1_scalpel.json+logs/stats/bc_r1_hemostat.json+logs/stats/bc_r1_forceps.json"
```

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
  自 2026-11-30 起真机入口为标定 **fail-closed**：`scripts/real/check_calibration.py` 未 PASS
  时拒绝驱动机械臂（应急 `ALLOW_UNCALIBRATED=1` 可降级）。步骤与阈值见
  [真机标定 SOP](../calibration/real_calibration.md)。
- 真机后端无 F/T；默认用视觉位姿跟踪（`REAL_TOOL_TRACKER=vision`）判定是否抬起，
  跟踪不到时输出 **UNVERIFIED**，不会计为成功。
