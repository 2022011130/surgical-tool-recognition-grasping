# Forceps 失败修复任务拆解

> **已完成专项任务记录（2026-11-28）。** 与本文同目录的 `spec.md` 配套阅读；这里不作为新的待办清单。

依赖关系：T1、T2、T3 相互独立，可并行/串行；T4 依赖 T1–T3 完成。

## T1 感知长度可信门 + 抓取点补正  —  ✅ 完成
- **改动 1**（见 spec.md §4.1）
- 文件：`core/perception.py`、`demo_grasp.py`
- 完成定义：
  - [x] 新增 `EXPECTED_PERCEIVED_LEN`（由 `TOOL_SPECS_B` 跨度 × 0.80 推导）。
  - [x] `detect()` 主校验块与 fallback 块加入 `< 0.72×期望` 判定，打 `FAIL_LENGTH_ABNORMAL` 并打印截断提示。
  - [x] `demo_grasp.py` 目标器械命中该标记时：换候选或沿长轴回移补正，打印 `[感知补正]`。
  - [x] 开关 `PERCEPTION_LEN_GUARD`（默认 1）。
- 验证：forceps seed14（感知 94mm < 阈值 101mm）被标记并触发补正，BC 由 FAIL→SUCCESS。

## T2 夹持点沿轴偏差守卫  —  ✅ 完成
- **改动 2**（见 spec.md §4.2）
- 文件：`demo_grasp.py`（阶段 3 闭合后、阶段 4 抬升前；BC rollout 的 `target_pos` 设置后）
- 完成定义：
  - [x] sim：`abs(_along) > ALONG_AXIS_GUARD_MM` 且 ≤ `ALONG_AXIS_GUARD_MAX_MM` → 沿轴回移抓取点到中线，打印 `[夹持点守卫]`（rule 死区 15mm，BC 死区 10mm）。
  - [x] BC rollout 内 `target_pos` 同样经 helper 修正（死区 `ALONG_AXIS_GUARD_MM_BC`）。
  - [x] 真机：用感知质心与垫中心沿轴偏差作等价信号。
  - [x] 开关 `ALONG_AXIS_GUARD`（默认 1）；`ALONG_AXIS_GUARD_MM`/`_MM_BC`/`_MAX_MM` 可调。
- 验证：forceps rule seed8 守卫回移 +22.2mm→中线，6N 仍打滑但 12N 稳持，最终 PASS。

## T3 BC 闭合距离门 + 停滞兜底  —  ✅ 完成
- **改动 3**（见 spec.md §4.3）
- 文件：`demo_grasp.py` `_run_policy_rollout`
- 完成定义：
  - [x] 闭合触发前加 xy/z 独立门（垫中心→目标：`POLICY_CLOSE_MAX_DIST_MM` 30mm xy、`POLICY_CLOSE_Z_TOL_MM` 6mm z、`POLICY_FINE_XY_TOL_MM` 4mm 精定位），不满足则抑制闭合并打印。
  - [x] 连续 `POLICY_STALL_STEPS`（150）步停滞或到位超时 `POLICY_CLOSE_GRACE_STEPS`（80）→ 兜底下降原语，打印提示。
  - [x] 开关 `POLICY_STALL_GUARD`（默认 1）。
- 验证：forceps BC seed13（lift 0→109mm）、seed14（半空闭合→108mm）均变 SUCCESS。

## T4 回归验证  —  ✅ 完成（依赖 T1–T3）
- 完成定义：
  - [x] `python -m unittest tests.test_smoke -q` → 全绿（**123 项**）。
  - [x] forceps rule 0–19 = **20/20**；forceps BC 0–19 = **19/20**（≥19/20 达标）。
  - [x] 三器械 rule + BC 各 20 seed 回归（12N、守卫全开、`GRASP_ALLOW_CONSTRAINT=0`）：
        scalpel rule 20/20、BC **18/20**（基线 16/20，净益 +2，seed6/15 由 T2 救回）；
        hemostat rule 19/20（败 0）、BC **16/20**（败 1/4/7/13，与全关基线一致，**零回退**）。
  - [x] 三个开关置 0 对照：`ALONG_AXIS_GUARD=0` forceps rule 仍 20/20（证明 12N 力本身修好 seed8）；
        `ALONG_AXIS_GUARD=0`+`POLICY_STALL_GUARD=0` BC forceps 复现基线 17/20 败 1/13/14（证明 T2+T3 修好 13/14）；
        scalpel BC 守卫关 16/20 → 开 18/20（证明 T2 净益）。
  - [x] 更新 `docs/code_structure.md`（§2.3 感知门、§2.11 守卫、§7 环境变量、§8 成功率）与 `docs/CONFIG.md`（全部新增开关默认值）。

### hemostat BC 守卫门控（T2/T3 收尾决策）
- T2 沿轴拉回 + T3 停滞兜底对 forceps/scalpel 是净益，但对 hemostat 是净损：
  hemostat 某些朝向 AABB 中心落在环/枢轴，T2 拉回拽偏（seed9/15/19 由 PASS→FAIL）；
  hemostat BC 策略能自行收敛，T3 兜底会拽偏已在正确轨迹上的抓取（seed15 由 PASS→FAIL）。
- 偏移量大小无法区分益/害（hemostat s7 +10.7mm 受益、s9 -11.7mm 受害，量级相同），故按器械类门控。
- 新增 `ALONG_AXIS_GUARD_BC_TOOLS`、`POLICY_STALL_GUARD_BC_TOOLS`（默认均 `forceps,scalpel`），
  BC 侧 T2/T3 仅对这两类生效；**rule 管线的 T2 不受此限，对全部器械生效**（rule 对 hemostat 是 Pareto 安全）。
- 验证：门控后 hemostat BC = 16/20（与全关基线同），scalpel 保持 18/20、forceps 保持 19/20。

附：forceps 夹持力调参（T2 配套）——基线 6N 握不住 seed8，15N 过夹使 seed18 翻转，**12N 为甜区**（seed8 滑移 0.4mm、seed18 滑移 4.4mm）。默认 `FORCE_TARGET_FORCEPS_N=12`。
