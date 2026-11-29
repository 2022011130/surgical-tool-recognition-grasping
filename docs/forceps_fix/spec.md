# Forceps 抓取失败根因修复 Spec

> **已完成专项修复记录（2026-11-28）。** 本文保留当时根因、参数选择与验收口径；最新仓库状态和本次复测见根目录 `README.md` 与 `docs/repo_audit_progress.md`。

## 1. 背景 / 复现结果
纯物理验收口径（`GRASP_ALLOW_CONSTRAINT=0`），forceps，seeds 0–19：

基线（修复前）：

| 管线 | 命令 | 结果 | 失败 seed |
|------|------|------|-----------|
| 规则原语 | `eval_policy.py --rule-only --tools forceps --seeds 20 --seed-base 0` | **19/20** | 8（FAIL_SLIP） |
| BC 混合策略 | `eval_policy.py --bc-only --policy data/policies/bc_grasp.pt --tools forceps --seeds 20 --seed-base 0` | **17/20**，平均抬升 91mm | 1、13、14 |

修复后（`GRASP_ALLOW_CONSTRAINT=0`，forceps 力 12N，守卫默认开）：

| 管线 | 结果 | 失败 seed |
|------|------|-----------|
| 规则原语 | **20/20（100%）** | 无 |
| BC 混合策略 | **19/20（95%）**，平均抬升 102mm | 1（残留：T2 仅消沿轴分量，留 ~5mm 横向残差，垫距工具 6mm 夹空） |

三器械回归（同口径，守卫全开 + hemostat BC 门控，见改动 5）：

| 器械 | rule | BC | 说明 |
|------|------|-----|------|
| forceps | **20/20** | **19/20** | 目标器械，达标 |
| scalpel | 20/20 | **18/20** | 基线 16/20 → 净益 +2（T2 救回 seed6/15） |
| hemostat | 19/20（败 0） | **16/20**（败 1/4/7/13） | 与全关基线一致，零回退 |

## 2. 根因（日志证据定位）

### 2.1 共同上游：forceps 感知掩码被截断
- B 档 forceps 真实 AABB 长度 **176mm**（`core/tool_model.py` `TOOL_SPECS_B["forceps"]`，x 跨度 -0.018~0.158）。
- 通过样本：感知长度 140–150mm、位置误差 ≤2.5mm、像素 ~388。
- 失败样本：感知长度 **94–134mm**、位置误差 **13–31mm**、像素 261–310（偏少）。
- 机制：掩码丢了尖端 → 质心向手柄端偏移 13–31mm → 抓取点偏离杆身中线。forceps 是唯一金色细尖端器械，颜色分割 + `MORPH_OPEN`(3×3) + 连通域面积过滤最容易把细尖端切断。

证据表（每个失败 seed 都抓到了完整日志）：

| seed | 管线 | 感知长度 | 位置误差 | 像素 | 结果 | 关键现象 |
|------|------|----------|----------|------|------|----------|
| 0 | rule | 140mm | 2.5mm | 388 | PASS | 沿轴偏差 -8.8mm，接触对称 5.4N |
| 8 | rule | 105mm | 16.4mm | 310 | FAIL_SLIP | 沿轴 **+22.7mm**（夹在手柄端）；探针通过，续抬翻滚脱出，滑移 85.7mm、接触归 0 |
| 1 | BC | 105mm | 22.0mm | 285 | FAIL | 策略在 ee-tgt=151mm/z=0.321 触发闭合，手臂停滞，半空抓空，lift 12mm |
| 13 | BC | 134mm | 13.5mm | 374 | FAIL | 策略停滞在 ee_dist=153mm，close_p 停在 0.40 不触发，lift 0 |
| 14 | BC | 94mm | 31.4mm | 261 | FAIL | ee-tgt=151mm 提前闭合，闭合后 pad 距 tool 49mm，lift 5mm |

### 2.2 下游失效模式 A：规则（seed 8）
抓取点落在杆身中手柄侧 **22.7mm**（`[闭合诊断] 沿轴=+22.7mm`）。下降对"目标点"残差 <2mm（对得很准），但垫相对**真实器械中心**沿轴偏 22.7mm。6N 力控给出对称接触、2cm 探针通过；但续抬时重力矩使器械翻滚（重试横滚 -154°）脱出。**不是闭合力问题，是夹持点选错。**

### 2.3 下游失效模式 B：BC（seed 1/13/14）
obs 带偏目标，策略收敛后**停滞在距目标 151–153mm 处**（`|dq|≈0`）。seed 1/14 闭合分类器饱和到 p≈0.87 提前触发，在距器械 13–49mm 的半空闭合→抓空；seed 13 close_p 停在 0.40 不触发→lift 0。三者均无力闭合。

### 2.4 下游失效模式 C：力控过夹翻转（seed18，实现期新发现）
修复 seed8 时把 forceps 目标夹持力从 6N 提到 15N，不料 seed18 新败：第一次探针通过（漂移 0.15mm），续抬时打滑检验漂移 18.9mm、姿态变化 132°——**15N 过夹把 forceps 薄臂挤翻**。
扫力确认是杠杆（夹持点守卫开/关结果一致，排除 T2）：

| 目标力 | seed8 | seed18 |
|--------|-------|--------|
| 6N | FAIL 滑移 85mm | PASS 滑移 3.2mm |
| 10N | FAIL 滑移 56mm | PASS 滑移 5.1mm |
| **12N** | **PASS 滑移 0.4mm** | **PASS 滑移 4.4mm** |
| 15N | PASS | FAIL 翻转 132° |

→ 取 **12N** 甜区（`FORCE_TARGET_FORCEPS_N` 当时默认 12）。scalpel/hemostat 仍用全局 6N。
> 2026-11-29 后续变更：默认已改为 **0（关闭力控）**。同口径实测 forceps 在
> perception（seeds 1–20）与 network 规则链路（seeds 0–19）均 **20/20**；开 12N 会在
> seed14 提前停止闭合、单侧接触后打滑变成 19/20。12N 结论作为历史实验记录保留，
> 设 `FORCE_TARGET_FORCEPS_N=12` 可复现。当前口径见 `docs/results.md`。

## 3. 目标
- forceps 规则 19/20 → **20/20**（消除 seed 8 类打滑）。
- forceps BC 17/20 → **≥19/20**（消除 151mm 停滞 / 半空闭合）。
- scalpel / hemostat 成功率不回退；123 项单测全绿。

## 4. 方案（三处独立改动，均带环境开关可回退）

### 改动 1：感知长度可信门（核心，治上游）
**文件**：`core/perception.py`、`demo_grasp.py`
- 新增按器械期望感知长度表 `EXPECTED_PERCEIVED_LEN`：取 `TOOL_SPECS_B` 各器械 `tool_bounds` 的 x 跨度 × 感知良率系数（统一 0.80）。
- `detect()` 校验块（现 611–613 行全局 `MIN_LENGTH/MAX_LENGTH` 检查之后）与 fallback 块（652 行）增加：若 `pose["length"] < 0.72 * EXPECTED_PERCEIVED_LEN[cls]` → 标记 `fail_tag=FAIL_LENGTH_ABNORMAL`，打印 `偏短，疑似掩码截断`。
- `demo_grasp.py` 感知消费侧：目标器械带 `FAIL_LENGTH_ABNORMAL` 时，不直接采用该抓取点：(a) 优先换用颜色/网络另一候选；(b) 否则把抓取点沿感知长轴从质心向"较长一端"回移补正，打印 `[感知补正]`。
- 开关 `PERCEPTION_LEN_GUARD`（默认 1）。

### 改动 2：夹持点沿轴偏差守卫（治规则 seed 8）
**文件**：`demo_grasp.py`，阶段 3 闭合结束后（现 2760–2775 行已算出 `_along` 并打印 `[闭合诊断]`）、阶段 4 抬升之前。
- sim 下若 `abs(_along) > ALONG_AXIS_GUARD_MM`（默认 15mm）→ 判定夹持点偏离杆身中线，不抬升；把目标抓取点沿工具长轴向中心回移 `_along`，重新趋近→下降→闭合（最多 1 次）。打印 `[夹持点守卫]`。
- 真机无真值：用感知质心与当前垫中心的沿轴偏差作等价信号。
- 这是已有 `[闭合诊断]` 信号的产品化，零新增感知依赖。开关 `ALONG_AXIS_GUARD`（默认 1）。

### 改动 3：BC 提前闭合 / 停滞守卫（治 BC seed 1/13/14）
**文件**：`demo_grasp.py` `_run_policy_rollout`（闭合触发 1833–1847 行、停滞诊断 1806 行附近）。
- **闭合距离门**：触发闭合前要求 `‖obs.ee_pos - target_pos‖ < CLOSE_MAX_DIST_MM`（默认 30mm）；不满足时忽略 `close_prob`（即使 p=0.87 也不闭），打印 `[策略] 距目标过远，抑制闭合`。
- **停滞兜底**：连续 `STALL_STEPS`（默认 150 步）`|dq|max≈0` 且 `ee_dist > CLOSE_MAX_DIST_MM` → 回退到规则下降原语（复用阶段 2 下降到 `pre_close_pad_z` 的逻辑），再交由闭合。打印 `[策略] 停滞→规则下降兜底`。
- 开关 `POLICY_STALL_GUARD`（默认 1）。

### 改动 4：forceps 夹持力甜区（配套，治 seed18）
**文件**：`demo_grasp.py` `FORCE_TARGET_PER_TOOL`。
- forceps 目标夹持力由基线 6N 调整为 **12N**（`FORCE_TARGET_FORCEPS_N`，env 可覆盖）。6N 握不住 seed8，15N 过夹挤翻 seed18，12N 两者皆稳。
- scalpel / hemostat 仍用全局 `FORCE_TARGET_N=6`（轻扁器械过夹会轴向滑移翻倒）。

### 改动 5：hemostat BC 守卫按器械门控（收尾，防 scalpel/hemostat 回退）
**文件**：`demo_grasp.py`
- 回归发现：T2 沿轴拉回 + T3 停滞兜底对 forceps/scalpel 是净益，对 hemostat 却是净损——
  - T2：hemostat 某些朝向 AABB 中心落在指环/枢轴处，拉回中线反而失稳（seed9/15/19 由 PASS→FAIL，偏移量 ~11–15mm）。而 forceps seed14 偏移 +47mm、scalpel seed6/15 偏移 ~20mm 却受益。
  - T3：hemostat BC 策略能自行收敛到位，兜底下降把已在正确轨迹上的抓取拽偏（seed15 由 PASS→FAIL；关 T3 即回 lift 105mm 成功）。
  - **偏移量大小无法区分益/害**（hemostat s7 +10.7mm 受益、s9 -11.7mm 受害，量级相同），故不能用调大死区放过——必须按器械类门控。
- 新增 `ALONG_AXIS_GUARD_BC_TOOLS`（默认 `forceps,scalpel`）与 `POLICY_STALL_GUARD_BC_TOOLS`（默认 `forceps,scalpel`），BC rollout 内 T2/T3 仅对名单内器械生效；`_run_policy_rollout` 顶部算出 `_t3_guard = POLICY_STALL_GUARD_ON and target in POLICY_STALL_GUARD_BC_TOOLS`，循环内 3 处守卫判定改用它。
- **rule 管线的 T2 不受此限**（死区 15mm，对全部器械 Pareto 安全：hemostat rule 修 13/14 且无害），故不门控。
- 结果：hemostat BC 从守卫全开的 14/20 → 门控后 **16/20**，与全关基线完全一致（败 1/4/7/13），零回退；scalpel 保持 18/20、forceps 保持 19/20。

## 5. 验收 / 验证
1. ✅ `python -m unittest tests.test_smoke -q` → 123 项全绿。
2. ✅ 规则 forceps 0–19 → 20/20，seed 8 变 `PURE_PHYSICAL`，seed 18 不再翻转。
3. ✅ BC forceps 0–19 → 19/20（≥19/20），seed 13/14 变 SUCCESS；seed 1 为已知横向残差残留。
4. ✅ 三器械回归（12N、守卫全开、`GRASP_ALLOW_CONSTRAINT=0`，rule + BC 各 20 seed）：
   - forceps：rule **20/20**、BC **19/20**（败 1，已知横向残差残留）。
   - scalpel：rule **20/20**、BC **18/20**（败 4/8；基线 16/20 → 净益 +2，seed6/15 由 T2 救回）。
   - hemostat：rule **19/20**（败 0）、BC **16/20**（败 1/4/7/13，与全关基线一致，零回退）。
5. ✅ 各开关置 0 对照：
   - `ALONG_AXIS_GUARD=0`（12N）forceps rule 仍 20/20 → 证明 12N 力本身修好 seed8，rule 上 T2 非必需。
   - `ALONG_AXIS_GUARD=0`+`POLICY_STALL_GUARD=0` forceps BC = 17/20 败 1/13/14 → 精确复现基线，证明 T2+T3 修好 13/14。
   - scalpel BC 守卫关 16/20 → 开 18/20 → 证明 T2 对 scalpel 净益。
   - hemostat BC 守卫全开 14/20 → 按器械门控（改动 5）后 16/20 = 基线 → 证明回退来自守卫对 hemostat 的净损，门控可消除。

## 6. 风险 / 回退
- 改动 1 门限过严可能误杀正常感知 → 系数 0.72 留余量，且只触发补正/换候选，不直接判失败。
- 改动 3 回退规则下降可能改变 BC 成功样本分布 → 仅在停滞时触发，不影响正常收敛路径。
- 改动 5 器械白名单：若后续新增器械需 BC 守卫，需显式加入 `ALONG_AXIS_GUARD_BC_TOOLS` 与 `POLICY_STALL_GUARD_BC_TOOLS`（默认不含 hemostat）。真机无真值，T2/T3 本就不启用，门控仅影响仿真对照。
- 全部环境开关，可一键回退。

## 7. 2026-11-29 追加：seed1 截断恢复尝试与 A/B 结论

> 本节为新增实验记录，不改写上文 2026-11-28 的修复结论（forceps BC 19/20 已达标）。

### 7.1 动机与实现（补全改动 1）
上文改动 1（T1 长度可信门）只对偏短掩码打 `FAIL_LENGTH_ABNORMAL` 软标、打印 `[感知补正]`，并不实际修正抓取点。本节尝试补全它：在 `predict_grasp_params` 的 **network 分支**（BC 策略取数路径）真正触发截断恢复。
- 触发：`fail_tag == FAIL_LENGTH_ABNORMAL` 且 `PERCEPTION_LEN_MIN_RATIO=0.80` 能覆盖 forceps 截断簇（0.72 时 seed1 的 105mm 刚好压线不触发）。
- 方向：forceps 杆身等宽，截断后掩码质心落在剩余掩码中点，双侧伸展对称（seed1 实测 t_min=-50/t_max=+55mm、端宽 9.5/9.2mm），**无法靠"哪侧短"区分手柄/尖端**；PCA yaw 还有 180° 歧义。改用抓取网络原始候选（限位/标定前）判向——截断掩码里 netpick 落在可见杆身（手柄侧），缺失尖端在其对侧，故沿轴"远离 netpick"回补（偏距 <5mm 居中则不猜）。
- 幅度 = 缺失长 × 增益 1.3（手柄密度大，质心漂移 > 缺失/2；seed1 实测 36mm 缺失→47mm 漂移），上限 45mm。
- 纯函数 `demo_grasp._truncation_recover_xy`，不读仿真真值，真机同样适用；单测 `TestTruncationRecover` 覆盖方向、yaw 翻转世界位移不变、死区、最小缺失、上限 cap、netpick=None。

### 7.2 seed1 单点验证结果
恢复把 seed1 目标从 (0.491,0.449)（偏真值 47mm）回补到 (0.558,0.470)（距真值 ~4mm），BC 策略也确实下到了 (0.557,0.472)。但 `[策略验收] 仍 FAIL`：`[闭合后] pad=(0.557,0.472) tool=(0.496,0.444) dxy=67mm`——下降过程中张开的夹爪把细长 forceps **顶推 67mm 后才闭合**，抓空。日志里 `z=0.315` 是腕部 z（垫比腕低 ~140mm），垫实际仅比目标高 6mm，T3 与策略下降/闭合时序均正常。**seed1 的残留是物理顶滑，不是定位问题。**

### 7.3 全量 A/B（同口径 `GRASP_ALLOW_CONSTRAINT=0`，forceps BC seeds 0–19）
| 配置 | 成功率 | 失败 seed |
|------|--------|-----------|
| 恢复 ON（`PERCEPTION_TRUNC_RECOVER=1`，ratio 0.80） | **17/20** | 1、3、14 |
| 恢复 OFF（默认，ratio 0.72）= 2026-11-28 参考 | **19/20** | 1 |

- seed1 未被修好（物理顶滑）；seed3、seed14 由 PASS→FAIL——30~45mm 回补把原本靠 T2/T3 收敛成功的截断样本顶滑。**净收益 −2，属净负改动。**
- 单独复核：`PERCEPTION_TRUNC_RECOVER=0` 时 seed3 重新 SUCCESS（抬升 103mm）；默认配置下 seed1 FAIL、seed3/14 SUCCESS，与参考完全一致，零回退。

### 7.4 结论
- `PERCEPTION_TRUNC_RECOVER` **默认 OFF**（保留代码 + 单测作实验基线，`PERCEPTION_TRUNC_RECOVER=1` 可复现），`PERCEPTION_LEN_MIN_RATIO` 默认还原为 **0.72**（已验证基线；诊断截断时可显式设 0.80）。
- forceps BC 出厂状态 = **19/20（败 1）**，与参考一致；seed1 判为"感知截断 + 物理顶滑"双重残留，spec 目标 ≥19/20 仍达标。
- 后续若再攻 seed1，正确杠杆是物理/控制（如减速下降、接触前预闭合、力伺服接近），而非感知回补；且须保证对其余 19 粒零回退。
- 单测 130 → **136**（新增 6 项截断恢复纯函数测试），全绿。

## 8. 2026-11-29 追加：控制侧 Fix1/Fix2/Fix3 的 A/B 与默认关闭结论

> 本节记录一次**未通过验收**的实验，代码保留在 env 开关后，默认关闭。

### 8.1 实验内容
针对 seed1 "下降顶滑" 的残留，实现三项控制侧改动（均仅对 `BC_FORCEPS_FIX_TOOLS` 白名单生效，默认 `forceps`）：

| 开关 | 内容 |
|---|---|
| `BC_FORCE_CLOSE_STOP=1` | BC 闭合改为"检测到接触即停"（残差 + 位移双条件），不再按固定行程闭合 |
| `BC_MISS_RETRY=1` | 闭合后指垫越过目标仍未接触时，拉回 `BC_RETRY_LIFT_MM` 重新闭合 |
| `BC_REACTIVE_T2=1` | 把 T2 沿轴拉回从"预先执行"改为"策略停滞时才执行" |

### 8.2 同口径 A/B（forceps BC seeds 0–19，`GRASP_ALLOW_CONSTRAINT=0`）
| 配置 | 成功率 | 失败 seed | 日志 |
|---|---|---|---|
| 三项全开 | 19/20 | **14**（seed1 修好，seed14 由 PASS→FAIL） | `logs/ab_forceps_bc.log` |
| 三项全关（= 2026-11-28 参考） | 19/20 | 1 | `logs/ab_forceps_bc_revert.log` |

结论：只是把失败点从 seed1 换到 seed14，**违反"其余 19 粒零回退"硬约束，净收益为 0**，不满足发布条件。

### 8.3 默认值决策
`BC_FORCE_CLOSE_STOP` / `BC_MISS_RETRY` / `BC_REACTIVE_T2` 默认全部为 **0（关闭）**，
出厂行为与 2026-11-28 参考逐 seed 一致（`forceps BC 19/20，败 seed1`）。
设对应 env=1 可复现实验；`tests/test_smoke.py::TestRepoConsistency` 会锁定默认值，防止再次被误开。
根治方向仍是物理/控制（减速下降、接触前预闭合、力伺服接近），且须先修好 seed14。

