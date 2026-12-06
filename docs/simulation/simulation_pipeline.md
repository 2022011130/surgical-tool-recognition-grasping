# 仿真完整流程步骤

> 对应 PyBullet 环境；所有 seed 可复现。`python scripts/ci/check.py` 负责静态检查、单测与
> scalpel seed0 端到端冒烟；60 例矩阵由 `grasp_seed_sweep.py` / `eval_policy.py` 单独执行。

---

## 前置条件

```powershell
pip install pybullet numpy scipy opencv-python torch
```

## 1. 启动（默认 GUI 模式）

```powershell
# 固定 seed 复现单次结果
$env:GRASP_SEED="0"
python demo_grasp.py
```

| 环境变量 | 作用 |
|---------|------|
| `GRASP_SEED` | 固定随机种子，让器械摆放可复现 |
| `AUTO_GRASP=1` | 自动测试模式（无头 DIRECT） |
| `DEMO_GUI=1` | 自动模式仍保留 GUI 渲染 |
| `DEMO_DIRECT=1` | 强制无头（CI 用） |
| `POLICY_ROLLOUT=1` | 策略闭环 rollout（跑一次抓取后退出） |

## 2. 控制逻辑

| 按键 | 功能 |
|------|------|
| 1 / 2 / 3 | 选择器械类型 |
| G | 抓取（用当前选择的器械） |
| R | 重置场景 |
| V | 恢复默认视角 |

## 3. 三条抓取链路

### 3a. 规则链路（推荐真机首次上机用）
```powershell
$env:GRASP_SOURCE="perception"    # 或 geometry-rule
python demo_grasp.py
```
- **geometry-rule 59/60**（2026-12-06 repair3，seeds 0-19；hemostat 20/20，仅 forceps seed14 `FAIL_SLIP`；相对 repair1 三项改善且无 OK→FAIL 回退）
- 证据：`logs/sweep_rule60_repair3_20261206/summary.json`
- 位置：`core/grasp_language.py` + `core/grasp_pipeline.py`
- 思路：识别 → 安全区调整 → 规则生成抓取姿态 → 运动 → 闭合 → 抬升

### 3b. 感知链路（默认）
```powershell
# 默认就是这个
python demo_grasp.py
```
- **感知 59/60**（2026-12-06 最终复测，seeds 0-19；仅 forceps seed14 `FAIL_SLIP`，与 repair1 逐 seed 一致）
- 证据：`logs/sweep_perception60_final_20261206/summary.json`
- 位置：`core/perception.py` + `core/grasp_net.py`
- 思路：Grounding DINO → Mask R-CNN → 深度反投影 → 中心 refine → 抓取姿态

### 3c. BC 链路（最后用）
```powershell
$env:GRASP_SOURCE="bc"
python demo_grasp.py
```
- **BC 最终复测 60/60**（seeds 0-19，使用 `data/policies/bc_grasp.pt`；scalpel/hemostat/forceps 均 20/20，成功幕平均抬升 105.8 mm；逐 seed 成功状态和抬升值均与 repair1 一致）
- 证据：`logs/bc60_final_bc_grasp_20261206.json`
- 位置：`core/imitation.py` + `scripts/sim/record_grasps.py`
- 思路：预录制示教 → 行为克隆 → 直接预测关节轨迹

## 4. CI 回归（一键）

```powershell
python scripts/ci/check.py
# 最终 5 步实测 55.4s：语法编译（128 文件）→ 275 单测（2 项可选测试跳过）→ pyflakes → 标定数学自检 5/5 → e2e PURE_PHYSICAL
# 期望：[CI PASS] 全部通过
```

安全全开使用同一 perception 链路并设置 `SAFETY_ENABLE=1`、`GRASP_ALLOW_CONSTRAINT=0`。
最终 60 例为 **57/60 PURE_PHYSICAL**（scalpel 20/20、hemostat 19/20、forceps 18/20）；
forceps seed1/14 与 hemostat seed6 保留安全失败，证据为
`logs/sweep_safety60_repair3_20261206/summary.json`。

## 5. 真机 vs 仿真差异

| 维度 | 仿真 | 真机 |
|------|------|------|
| 相机 | PyBullet 合成渲染 | RealSense D435 实流 |
| 机械臂 | 孪生 PiPER URDF + 物理引擎 | PiPER 实机 CAN 驱动 |
| 夹爪 | 虚拟接触 | `core/grasp_api.py` 扭矩闭合 + 空载阈值 |
| 成功判据 | `PURE_PHYSICAL`（物理引擎检测抬起） | 默认视觉位姿跟踪；识别不到 → UNVERIFIED |
| 标定 | 用默认 eye/target/up | 必须实测标定（fail-closed） |
| 广播器 | 开（推孪生状态 + 合成帧） | 开（8765 WebSocket，真机 CAN 反馈 + RealSense） |

## 6. 真实数据录制（用于 BC）

```powershell
$env:RECORD_EVERY="6"              # 每 6 次抓取录制一幕
python scripts/sim/record_grasps.py
# → real_data/recordings/*.npz
```
