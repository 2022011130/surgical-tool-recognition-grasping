# 仿真基线（必须保持）

> 每次改动后跑 `python scripts/ci/check.py` 回归；以下数字任何一项变化都需要
> 单独评估——除非改动本身就是为了提升某 seed 的成功率。

---

## CI 全量（2026-12-06 实测 49.9s）

| 步骤 | 期望 |
|------|------|
| 语法编译 | 115 文件全过 |
| 单元测试 | 216/216 OK |
| pyflakes | 0 警告 |
| 标定数学自检 | 5/5 合成数据 PASS |
| e2e 冒烟 | scalpel seed0 → PURE_PHYSICAL |

## 2026-12-06 亮青蓝手术布回归（perception，seeds 0–19）

- 合计 **59/60（98.3%）**：scalpel 20/20、hemostat 20/20、forceps 19/20。
- 唯一失败：**forceps seed14 → FAIL_SLIP**。感知长度仅 94 mm（阈值 101 mm，疑似掩码截断），
  闭合后对中误差 8.4 mm、单侧接触，抬升时滑移 10.6 mm。
- 相机使用仿真内置 `{}` 配置；`grasp_seed_sweep.py` 已默认如此，避免现场 `camera.json` 污染。
- 证据：`logs/sweep_blue_drape_20261206b/summary.json`（60 份逐次日志同目录）。

## 2026-12-06 新离线栈集成回归

- 默认 perception、seeds 0–19：**59/60（98.3%）**，scalpel 20/20、hemostat 20/20、forceps 19/20；唯一失败仍为 forceps seed14 `FAIL_SLIP`。
- 与上述蓝布基线逐项完全一致，无新增回退或伪改善；耗时 500.9s。证据：`logs/sweep_integrated_20261206/summary.json`。
- 安全开启初轮曾发现 forceps seed0 被“合并后的夹爪大 AABB”误伤；改为逐 link 检查后，三类 seed0 在 `SAFETY_ENABLE=1` 下 **3/3 PURE_PHYSICAL**。证据：`logs/sweep_safety_on_final_20261206/summary.json`。这只是安全路径冒烟，不是 60 例安全全开回归。
- 最终完整 CI：**216/216** 单测、115 文件语法与 pyflakes、标定 5/5、e2e scalpel seed0 PURE_PHYSICAL，合计 5/5。

## 三条链路 seeds 0-19

| 链路 | 成功率 | 失败的 seed | 说明 |
|------|--------|------------|------|
| 规则（perception / geometry-rule） | **59/60** | hemostat seed0 | 规则无法处理止血钳在某角度下的姿态 |
| 感知（默认 ground-dino + mask-r-cnn） | **59/60** | hemostat seed14 | 同样是止血钳，该 seed 下检测偏移过大 |
| BC（行为克隆） | **53/60** | 多个 | 示教数据覆盖不足 |

## 判定符号

demo_grasp 终端会打印标准契约：
```
[验收结果] seed=N: PURE_PHYSICAL / PARTIAL_CONTACT / CONTACT_ONLY / DROP / MISS
[策略验收] seed=N: rule / perception / bc — PURE_PHYSICAL
```
**PURE_PHYSICAL** = 物理引擎确认器械被抬起并离地。

## 保持基线的硬约束

1. **逐 seed 成功率**：任何改动后 seeds 0-19 必须保持上述数字（或提升）
2. **stdout 契约不改格式**：`[验收结果]` / `[策略验收]` 前缀固定、字段顺序固定
3. **随机种子固定**：`GRASP_SEED=N` 下器械摆放完全复现
4. **e2e 冒烟固定**：始终跑 scalpel seed0，必须 PURE_PHYSICAL
