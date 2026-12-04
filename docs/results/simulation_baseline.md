# 仿真基线（必须保持）

> 每次改动后跑 `python scripts/ci/check.py` 回归；以下数字任何一项变化都需要
> 单独评估——除非改动本身就是为了提升某 seed 的成功率。

---

## CI 全量（~49s）

| 步骤 | 期望 |
|------|------|
| 语法编译 | 95 文件全过 |
| 单元测试 | 169/169 OK |
| pyflakes | 0 警告 |
| 标定数学自检 | 5/5 合成数据 PASS |
| e2e 冒烟 | scalpel seed0 → PURE_PHYSICAL |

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
