# 仓库整理与回归验证进度

> 本页显示实际执行时间与实测状态，不提供不可靠的预计完成时刻。整理期间持续更新。

- **开始时间**：2026-11-29 00:41:13 +08:00（Asia/Shanghai）
- **最近更新**：2026-11-29 11:56:39 +08:00
- **当前状态**：**进行中**（审计 1–8 阶段已完成；forceps 改进任务进入实现与 A/B 验证）
- **当前阶段**：forceps 截断恢复实现与 A/B 验证（源码已解冻）
- **审计日志**：`logs/repo_audit_20261129_004113/`
- **硬件边界**：仅静态检查、仿真与既有数据离线验证；不使能、不运动真实机械臂，不操作夹爪，不连接相机做实时采集。

## 阶段看板

| 阶段 | 状态 | 实测结果 / 说明 |
|---|---|---|
| 1. 初始清单与快速基线 | **完成** | 修复既有外部接触过滤缺陷后：124/124 单测、3/3 端到端、5/5 安全、3/3 标定自检 |
| 2. 保守移动与最小修复 | **完成** | 7 项批准移动；130/130 单测、73 个 Python 文件语法检查、查看器离线 `--help` 全通过 |
| 3. 文档归类、事实更新与索引 | **完成** | 当前指南/总账/历史/事故/专项/PPT 已分层；15 份 Markdown 的 84 个本地链接无缺失 |
| 4. 缓存与完全重复项清理 | **完成** | 仅删除 7 个活跃源码缓存目录中的 109 个文件（1,048,210 字节）；不同包的空 `__init__.py` 保留 |
| 5. 静态、接口、快速仿真与离线验证 | **完成** | 73 文件语法、依赖、130/130 单测、3/3 端到端、5/5 安全、3/3 标定、监控台及既有 RGB-D 离线检查通过 |
| 6. perception 60 例全量回归 | **完成（红色事实保留，后续已修复至 59/60）** | 整理期 **52/60**；相对 2026-11-27 旧算法基线有 8 项差异。整理前哈希与单进程/开关 A/B 证明不是目录移动或安全修复引入。后续专项定位为三项后加启发式叠加，修复见文末「perception 8 项回退专项」 |
| 7. rule/BC 60 例全量回归 | **完成** | 10:47–11:54（`mibdtahkae`）：rule **59/60**、BC **53/60**（平均抬升 96mm）；逐 seed 与 2026-11-28 参考**完全一致**，无回归/无伪改善（`rule_bc_vs_reference.md`） |
| 8. 最终差异与交付核对 | **完成** | `git diff --check` 无错误；86 个冻结代码/配置哈希 0 缺失/0 变化；2,832 受保护文件 0 缺失/0 大小变化；15 份文档 94 个本地链接 0 缺失 |
| 9. 主入口模块拆分 | **完成** | `_run_policy_rollout` → `core/policy_rollout.py`；抓取执行阶段 → `core/grasp_pipeline.py`（`main` 约 1250→490 行）。每步按 perception 60 + rule 60 + BC 60 + 单测守门，失败集合逐 seed 与拆分前一致 |

## 暂停位置与恢复方式

- 原后台命令 `skcthmldzl` 已于 **2026-11-29 02:24:25 +08:00** 停止，原 PowerShell 进程已确认退出；没有重复启动的回归任务。
- `eval_policy.py` 只在全部结束时输出汇总，本次未生成 `final_rule_bc_eval.log`，因此不能恢复部分 seed 结果，也不把中止视为测试失败。
- 后续从第 7 阶段重新运行：`python scripts/sim/eval_policy.py --policy data/policies/bc_grasp.pt --tools scalpel,hemostat,forceps --seeds 20 --seed-base 0 --timeout 400`。
- 完成后与 2026-11-28 专项参考逐 seed 比较：rule 仅 hemostat seed0 失败；BC 失败为 forceps 1，scalpel 4/8，hemostat 1/4/7/13。
- 长回归期间继续冻结源码和配置，只更新本页及写入审计日志。

## 结果记录

| 时间 | 检查 | 结果 | 证据 |
|---|---|---|---|
| 00:43–00:46 | 修改前 unittest | **123/123 通过** | `baseline_unittest.log` |
| 00:43–00:46 | 修改前快速端到端 | **3/3 PURE_PHYSICAL** | `baseline_diag_e2e.log`、`.json` |
| 00:43–00:46 | 修改前安全验收 | **4/5**；异常接触力未触发 | `baseline_diag_safety.log` |
| 00:43–00:46 | 三个标定合成自检 | **3/3 通过** | `baseline_calibration_selftests.log` |
| 00:46–00:56 | 安全缺陷修复后 | **124/124 单测；5/5 安全** | `baseline_fix_unittest.log`、`baseline_fix2_diag_safety.log` |
| 00:56–01:00 | 移动、启动器与布局契约 | **130/130 单测；73 文件语法通过** | `phase2_unittest.log`、`phase2_static_compile.log` |
| 00:56–01:00 | RealSense 离线入口 | `--help` 成功，未加载相机驱动 | `phase2_rs_viewer_help.log` |
| 01:00–01:10 | Markdown 本地链接 | **15 份文档 / 84 链接 / 0 缺失** | `phase3_markdown_links_final.log` |
| 01:07–01:13 | 谨慎清理 | **109 个可再生缓存文件；0 个重复源码删除** | `deletion_manifest.csv` |
| 01:16–01:24 | 最终静态、依赖与单测 | **73 文件语法通过；pip 依赖一致；130/130 通过** | `final_static_compile.log`、`final_pip_check.log`、`final_unittest.log` |
| 01:16–01:22 | 快速仿真与安全 | **3/3 PURE_PHYSICAL；5/5 安全；3/3 标定自检** | `final_diag_e2e.*`、`final_diag_safety.log`、`final_calibration_selftests.log` |
| 01:16–01:22 | 无硬件监控台与查看器 | **自检通过；离线 `--help` 通过** | `final_monitor_selftest.log`、`final_rs_viewer_help.log` |
| 01:22–01:24 | 既有真实 RGB-D 离线链路 | 分割与离线推理执行成功；图中无器械，`tools=[]` 与历史结果完全一致 | `final_real_seg.log`、`final_real_offline*.json/log` |
| 01:25–01:34 | 回归期间只读核对 | **2,832 个受保护初始文件 0 缺失/0 大小变化；84 个文档链接 0 缺失；86 个被测文件已冻结哈希** | `final_protected_files_check.log`、`final_markdown_links.log`、`frozen_code_config_hashes.csv` |
| 01:24–01:35 | perception 60 例 | **52/60**；scalpel 20/20、hemostat 13/20、forceps 19/20；相对旧基线 8 项 OK→FAIL | `perception_sweep/summary.json`、`final_perception_sweep_console.log` |
| 01:36–01:47 | perception 差异隔离 | 单进程默认 seed8 仍失败、关守卫后成功；关守卫仅部分恢复；关守卫+力控恢复多数旧结果，证明是新旧算法组合差异而非并发 | `repro_s08_*`、`repro_hemostat_*`、`repro_s14_forceps_*` |
| 01:49–01:52 | 回归期间只读复核 | **86 个冻结代码/配置哈希 0 缺失/0 变化；2,832 个受保护初始文件 0 缺失/0 大小变化；活跃源码无 pyc** | `final_frozen_hashes_check.log`、`final2_protected_files_check.log` |
| 01:52–01:55 | 文档收尾后复检 | **130/130 单测；15 份文档 94 个本地链接 0 缺失；`git diff --check` 无错误** | `final2_unittest.log`、`final2_markdown_links.log` |
| 01:57 | BAT 静态目标检查 | **9 个 BAT / 9 个 Python 引用 / 0 缺失**；只解析文本，未执行任何 BAT | `final_bat_static_links.log` |
| 01:48–02:24 | rule/BC 长回归（首次） | **用户主动暂停，后台进程已停止**；未生成最终汇总，无逐 seed 结论，后续需重跑 | 本次无 `final_rule_bc_eval.log` |
| 10:47–11:54 | rule/BC 长回归（重跑 `mibdtahkae`） | **完成**：rule 59/60、BC 53/60；逐 seed 与 2026-11-28 参考完全一致 | `final_rule_bc_eval.log`、`rule_bc_vs_reference.md` |
| 11:55–11:56 | 阶段 8 最终核对 | `git diff --check` 无错；86 冻结哈希 0 缺失/0 变化；15 文档 94 链接 0 缺失 | 本次内联复核 |

### perception 红色结果与归因边界

- 回退项：hemostat seeds **8、9、10、12、13、14、19**，forceps seed **14**；没有把这些失败写成通过。
- 旧基线生成于 **2026-11-27 14:10:39**，60 份旧日志均无当前夹持点守卫/力控标记；当前代码在这些案例中会执行沿轴回中和目标力闭合。
- 整理前哈希对比：所有 `core/`、`config/` 和回归脚本保持原哈希；主入口只改了默认关闭的安全接触筛选。`_safety_step` 在 `SAFETY_ENABLE=0` 时先返回，不执行该函数，因此本次安全修复不能解释这些默认仿真差异。
- 诊断没有修改源码，也没有把关闭守卫/力控设为默认修复。当前 52/60 是需要后续算法专项处理的真实结果；本次整理不擅自重调抓取算法。

以上日志均位于 `logs/repo_audit_20261129_004113/`。安全红基线根因：`demo_grasp.py` 的接触筛选同时排除了机械臂自身和目标器械，但查询结果本就都涉及机械臂，导致外部接触力列表恒为空。已最小修复并新增回归测试；夹持软限幅用例提高非目标接触阈值仅为隔离变量，异常接触硬停机仍由独立用例严格验证。

## 移动与清理台账

- 移动原路径、目标路径、前后哈希：`move_manifest.csv`。
- 缓存候选：`cache_candidates.csv`；重复哈希候选：`duplicate_candidates.csv`。
- 实际删除记录：`deletion_manifest.csv`。仅删除 7 个活跃源码 `__pycache__` 目录中的 **109 个缓存文件，共 1,048,210 字节**；清理后活跃缓存目录为 0。
- 唯一同哈希组是两个空的包标记 `core/__init__.py`、`scripts/__init__.py`，包语义不同，均保留；未删除任何重复源码。
- 未删除任何数据、日志、模型、图片、视频或归档文件。

## 阻塞与未测项

- 审计 1–8 阶段已完成；forceps 改进任务亦已完成（截断恢复实现 + A/B，净负故默认 OFF，出厂零回退，见文末小节）。当前无进行中的代码任务，仅剩真机侧待复核项。
- 真机运动、实时相机、CAN 使能和夹爪动作明确不在本次验证范围。
- perception 全量回归已完成并保留 52/60 红色事实；rule/BC 已完成（59/60、53/60），与参考逐 seed 一致，未把历史参考伪报为本轮新通过。
- 既有真实图像未对准器械工作区，0 检出只证明离线链路及历史一致性，不证明真实器械识别准确率或真机抓取能力。

## forceps 改进任务（源码冻结期间仅只读分析，未改源码）

> 第二个任务：继续改进 forceps 失败。长回归运行中源码冻结，先用不改源码的实验把根因和可行方向摸清，等回归结束再实现与 A/B 验证。

- **seed1 复现**：forceps BC seed1 稳定 FAIL（lift=1mm，闭合 `contact=(0,0)` 抓空）。日志 `repro_s01_forceps_bc_before.log`。
- **真根因（比旧记录“5mm 横向残差”更深）**：forceps 真实生成于 `(0.561,0.470)` yaw=201°；感知返回 `pos=(0.516,0.455)` yaw=20° **length=105mm**（真值跨度 176mm，掩码被颜色/形态学切断，丢失尖端 71mm），实际 xy 误差约 **47mm**。
  - **T1 长度门漏报**：阈值 `0.72 × 0.80 × 176 = 101.4mm`，105mm 刚好压线不触发。把 `PERCEPTION_LEN_MIN_RATIO` 提到 0.80 能抓到（打印 `FAIL_LENGTH_ABNORMAL`），但 **抓到只打印、不做位置修正**，结果完全不变（实验 `exp_s01_ratio080.log`）。
  - **T2 沿轴修正走反方向**：PCA yaw 有 180° 歧义，seed1 感知 yaw(20°) 与真值(201°) 接近反向，T2 沿轴 +11.9mm 反而远离真值；且 T2 只管沿轴、BC 死区 10mm、上限 50mm。
  - **T3 放行闭合**：垫中心靠近（错误的）目标，xy/z 距离门通过 → 半空闭合抓空。
- **掩码扫描方向的可行性实验**（`exp_s01_perception_src.log`，临时 `GRASP_SOURCE=perception`，不改源码）：走 `_perception_shaft_target` 掩码钳杆扫描后，seed1 从 **0 接触 → 双侧接触（18.7N / 20.2N，dxy=1mm）**，但抬升仅 4mm、力闭合未通过（工具在错误接近阶段被碰移后抓取几何仍不稳）。说明掩码扫描能改善接触，但被截断的尖端不在掩码内，单靠掩码扫描无法完全恢复。
- **待实现方向（回归结束、源码解冻后）**：让 `predict_grasp_params` 的 network 分支在 T1 标记 `FAIL_LENGTH_ABNORMAL` 时，实际触发掩码钳杆恢复（目前只打印）；env 开关默认开、仅对 forceps 生效，A/B 验证 forceps 0–19 且确认 scalpel/hemostat 无回退。若验证无收益则如实保留为“需分割/感知专项”的残留，不强塞高风险改动。
- **约束**：所有实现用 env 开关可回退；新增/补全单测；不删除不确定内容；不改动历史 `docs/forceps_fix/` 记录，只追加本次分析。

### forceps 实现与 A/B 结果（2026-11-29，源码已解冻）

- **已实现**（上文"待实现方向"）：`demo_grasp._truncation_recover_xy` 纯函数 + network 分支接线 + `PERCEPTION_TRUNC_*` 环境开关。方向用抓取网络原始候选判向（截断掩码里 netpick 落在可见杆身手柄侧，缺失尖端在对侧，故远离 netpick 回补；杆身等宽无法靠"哪侧短"判向，PCA yaw 180° 歧义下世界位移不变）。幅度 = 缺失长 × 增益 1.3、上限 45mm；新增 6 项 `TestTruncationRecover` 单测。
- **seed1 单点**：回补把目标从偏真值 47mm 修到距真值 ~4mm，BC 也下到正确位置，但仍 FAIL——`[闭合后] dxy=67mm`，**下降时张开夹爪把细长 forceps 顶推 67mm 后才闭合，属物理顶滑，非定位问题**（日志 `ab_s01_recover_v5.log`）。
- **全量 A/B（forceps BC seeds 0–19，`GRASP_ALLOW_CONSTRAINT=0`）**：恢复 ON **17/20**（败 1/3/14）vs OFF **19/20**（败 1，= 2026-11-28 参考）。seed1 未修好，seed3/14 由 PASS→FAIL，**净 −2，净负**（日志 `ab_forceps_bc_0_19_recover_on.log`；OFF 复核 seed3 重新 SUCCESS，抬升 103mm）。
- **出厂决策（不伪报、不发净负改动）**：`PERCEPTION_TRUNC_RECOVER` 默认 **OFF**（保留代码 + 单测作实验基线），`PERCEPTION_LEN_MIN_RATIO` 默认还原 **0.72**。默认配置下 seed1 FAIL、seed3/14 SUCCESS，与参考逐 seed 一致，**forceps BC 出厂 = 19/20，零回退**。
- **scalpel/hemostat 无回退实测**（出厂默认配置，`eval_policy.py --bc-only --seeds 20 --seed-base 0`，`GRASP_ALLOW_CONSTRAINT=0`）：scalpel **18/20**（败 4/8）、hemostat **16/20**（败 1/4/7/13），合计 34/40、平均抬升 93mm，**逐 seed 与 2026-11-28 参考完全一致，零回退**（日志 `ab_scalpel_hemostat_bc_0_19_shipped.log`）。此前"白名单仅 forceps + ratio 还原 → 不影响这两类"的推断已被实测证实。
- **残留定性**：seed1 = 感知截断 + 物理顶滑双重残留，spec ≥19/20 目标仍达标；后续正解是物理/控制（减速下降、接触前预闭合、力伺服接近），而非感知回补。
- **验证**：`python -m unittest discover -s tests` **136/136**；全仓 161 个 .py 文件 ast.parse 全过。文档同步 `forceps_fix/spec.md` 第 7 节、`CONFIG.md`、`code_structure.md`。perception **52/60 红色事实保留**，未因本次改动伪报为通过。

### 2026-11-29 收尾：默认配置归位、健壮性与工程化修复

> 本轮不追新成功率，只消除"代码与文档不一致 / 未验收默认值 / 可复现性"三类遗留。

- **默认配置归位**：`BC_FORCE_CLOSE_STOP` / `BC_MISS_RETRY` / `BC_REACTIVE_T2` 由默认开改为 **默认关**。
  依据：同口径 A/B 三项全开 19/20（败 seed14），全关 19/20（败 seed1），只是转移失败点，违反零回退约束（`logs/ab_forceps_bc.log`、`logs/ab_forceps_bc_revert.log`）。详见 `forceps_fix/spec.md` 第 8 节。
- **健壮性**：补下降段高位/中间点 IK 无解退化（原先直接索引 None 会抛 TypeError 崩主流程）；抓取参数推断改用与掩码同帧的 `perception.last_depth()`，避免真机跨帧错位；抓取网络裁剪窗口由相机分辨率居中推导，不再写死 640×480。
- **可维护性**：抽出 `_safe_zone_adjust` 统一"端部限位 + 标定重排 + 止血钳镜像选边"，主候选/次优候选不再各写一份；开放词汇英文提示词改由 `tools.json` 的 `prompt_en` 驱动。
- **可复现性**：9 个 `.bat` 去掉 `C:\Users\HP\...` 硬编码，改为 `PYTHON_EXE` → 常见 conda 路径 → PATH 顺序探测；`requirements` 解释器要求写入 README；`docs/CONFIG.md` 补齐全部 24 个此前遗漏的环境变量（含本轮开关）。
- **回归护栏**：新增 `TestRepoConsistency`（默认开关、启动器路径、CONFIG 覆盖、裁剪居中、限位/镜像几何、注册表提示词与几何一致性），单测 136 → **160**。
- **验证**：`python -m unittest discover -s tests` **160/160**；无头端到端 scalpel seed1 `PURE_PHYSICAL`；forceps BC seed1 FAIL / seed14 SUCCESS（与出厂参考一致）。
- **重构零漂移复核（2026-11-29 收尾）**：rule 链路 `seeds 1–20 × 3 器械` 本次 **52/60**，与 2026-11-29 perception 基线逐项一致（差 +0，无 OK→FAIL；`logs/sweep_perception_20261129_161902/summary.json`）；BC 链路 `seeds 0–19` 合计 **53/60**，失败集合 forceps{1}、scalpel{4,8}、hemostat{1,4,7,13}，与基线逐 seed 一致（`logs/regression_bc_*.log`）。
- **仍未解决（如实保留）**：forceps BC seed1 的物理顶滑残留；perception 59/60（仅 hemostat seed14 顶滑残留，见文末专项）；`config/calibration.json` 仍为 unfilled，真机链路待现场标定。
  **2026-11-30 更新**：真机入口已改为标定 fail-closed（未 PASS 拒绝驱动），无位姿反馈时验收输出 UNVERIFIED（不再误判 FAIL）；默认视觉位姿跟踪 `REAL_TOOL_TRACKER=vision`。步骤见 `docs/real_calibration.md`。

## perception 8 项回退专项（2026-11-29）

> 目标：定位 2026-11-27 旧算法基线（perception 60/60）→ 2026-11-29（52/60）的 8 项
> OK→FAIL，先于主入口拆分处理。

- **归因**：8 项回退（hemostat seeds 8/9/10/12/13/14/19、forceps seed14）由 11-27 之后
  新增的三项**仿真真值启发式**叠加造成，不是本轮重构或目录整理引入：
  1. 夹持点沿轴守卫（按 AABB 几何中心回拉）；
  2. 力控闭合（达到 6N/12N 提前停止）；
  3. 下降末端闭环高度对齐（把垫片压低到工具中心）。
  三项均在 `152213f` 引入；旧基线日志无 `[夹持点守卫]` / `[力控]` / `[高度对齐]` 标记。
- **单点 A/B（只跑失败 seed，环境开关，不改默认）**：

  | 配置 | hemostat 失败 seed | 结论 |
  |---|---|---|
  | 全开（当前） | 8,9,10,12,13,14,19 | 52/60 基线 |
  | 关守卫 | 12,13,14（8/9/10/19 恢复） | 守卫是部分回退主因 |
  | 关守卫+关力控 | 14（12/13 恢复） | 力控也是主因 |
  | 关守卫+关力控+关高度对齐 | 14（12/13 恢复） | 高度对齐影响 12/13 |
  | 守卫开+力控关+高度对齐开 | 9,10,13（14 恢复） | hemostat 14 需要守卫 |

- **结论**：hemostat 的不同 seed 对三项启发式的需求相反（13 需要关守卫、14 需要开守卫），
  单靠“按器械”全局开关无法同时满足；但 **perception 源**（抓取点来自掩码质心，本身是
  可夹持实体位置）整体关掉三项后，hemostat seeds 1–20 为 **19/20**（仅 14 残留），且不
  破坏原有 13 个通过 seed（`logs/ab_hemostat_all_off_full/summary.json`）。
- **关键反例（防止误把启发式全局关掉）**：network/规则源 hemostat 关力控会从 19/20 掉到
  **16/20**（`logs/ab_rule_hemostat_force_off/summary.json`），故特例必须按**来源**限定。
- **实现（最小、可回退）**：
  - 新增 `PERCEPTION_LEGACY_TOOLS`（默认 `hemostat`）：perception 源下跳过沿轴守卫、
    高度对齐，并把力控目标设为 0；network/规则源不受影响。
  - `FORCE_TARGET_FORCEPS_N` 默认由 `12` 改为 **`0`**：perception 与 network 两种来源
    forceps 均 20/20；12N 会在 forceps seed14 提前停止闭合、单侧接触后打滑（19/20）。
  - 新增 `HEIGHT_ALIGN` 环境开关（默认 1）用于 A/B 对照。
- **实测（新默认，`GRASP_ALLOW_CONSTRAINT=0`）**：
  - perception `seeds 1–20 × 3 器械`：**59/60**（scalpel 20/20、hemostat 19/20、
    forceps 20/20），唯一残留 hemostat seed14 `FAIL_SLIP`
    （`logs/sweep_perception_after_legacy/summary.json`）。相对修复前 52/60 恢复 7 项。
  - 单测 **161/161**（新增默认值与来源判定锁定用例）。
  - 规则链路（network 源，seeds 0–19）：**59/60**（败 hemostat seed0），与
    2026-11-28 参考失败集合逐 seed 一致，零回退（`logs/sweep_rule_after_legacy/`）。
  - BC 链路（seeds 0–19）：**53/60**，失败 forceps{1}、scalpel{4,8}、hemostat{1,4,7,13}，
    与基线逐 seed 一致，零漂移；平均抬升 96mm。
- **残留定性**：hemostat seed14 的感知点在器械远端（离几何中心约 49mm），下降时垫片
  碰动器械 6.4mm 后单侧接触；改用几何中心可过，但同一规则会让 seeds 9/10/13 失败
  （中心落在环孔/枢轴）。正解需要按器械局部几何判断中线是否可夹，属独立专项，
  本轮不引入高风险特判。

## 主入口模块拆分（2026-11-29）

- **范围**：`demo_grasp.py` 两个大块迁到独立模块，算法与 stdout 契约不变。
  - `_run_policy_rollout` → `core/policy_rollout.py::run(host, robot, tools, init_pose)`；
  - 抓取执行阶段（预测→趋近→下降/高度对齐→闭合→抬升/打滑检验→五态验收）
    → `core/grasp_pipeline.py::run(host, st, ui, robot, init_pose, cmd)`。
- **上下文传递**：`host` 为 `demo_grasp` 模块，运行期读取模块级配置/helper 与
  `PERCEIVED`；`st` 承载跨迭代状态（tools / grasp_triggered / grasped_tools /
  grasp_constraint / auto_fired / auto_retries 等）；`ui` 承载 dialog、
  update_status_text、clear_constraint。避免 import 期值绑定。
- **控制流**：原外层 `continue` 改为返回 `"continue"`；内层 `continue` 保持原样。
  迁移后逐行 AST 比对，确认除前缀改名与这 4 处外结构完全一致。
- **守门结果**（每步均跑）：
  - 单测 **161/161**；
  - perception `seeds 1–20 ×3`：**59/60**（仅 hemostat seed14）；
  - 规则 network `seeds 0–19`：**59/60**（仅 hemostat seed0）；
  - BC `seeds 0–19`：**53/60**，失败 forceps{1}、scalpel{4,8}、hemostat{1,4,7,13}。
  - 三组失败集合与拆分前基线**逐 seed 一致，零行为漂移**。
- **过程中发现并修复**：机械替换把抬升候选循环内的 `continue` 误改成
  `return "continue"`，导致远端 seed 提前返回、主循环空转（5 例 TIMEOUT）。
  按 AST 循环层级修正后复跑通过；结构校验脚本同时改为只改写外层 `continue`。
- **main 规模**：约 1250 行 → **489 行**；剩余为场景/机器人装配、键盘与 VLA
  指令路由、主循环与收尾。
