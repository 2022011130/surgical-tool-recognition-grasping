# 模型卡片

- 权重: `grasp_net_b_scalpel-hemostat-forceps-scissors_seed1.pt`
- 模型: `GG-CNN style GraspNet`
- 随机种子: `1`
- 数据性质: `synthetic/simulation depth-only; no real-robot validation`
- 限制: 合成/仿真指标不等于真机指标；未通过评审不得启用新器械。

## 最终验证指标

```json
{
  "best_validation": {
    "pos": 1.0725664482768094,
    "pos_max": 2.381492548215862,
    "phi": 1.5302110589968188,
    "w": 0.8837900757789612,
    "qual": 0.9803393566608429,
    "hit": 100.0
  },
  "frozen_test": {
    "pos": 1.6316606718655609,
    "pos_max": 23.066652025485826,
    "phi": 1.4235995030393758,
    "w": 1.3824777603149414,
    "qual": 0.9652940551439921,
    "hit": 98.66666666666667
  }
}
```
