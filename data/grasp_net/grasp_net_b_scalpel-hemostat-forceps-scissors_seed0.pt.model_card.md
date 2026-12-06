# 模型卡片

- 权重: `grasp_net_b_scalpel-hemostat-forceps-scissors_seed0.pt`
- 模型: `GG-CNN style GraspNet`
- 随机种子: `0`
- 数据性质: `synthetic/simulation depth-only; no real-robot validation`
- 限制: 合成/仿真指标不等于真机指标；未通过评审不得启用新器械。

## 最终验证指标

```json
{
  "best_validation": {
    "pos": 1.5796941042419204,
    "pos_max": 16.928231541856206,
    "phi": 1.1788712553259422,
    "w": 2.10478138923645,
    "qual": 0.9643238794803619,
    "hit": 98.0
  },
  "frozen_test": {
    "pos": 1.7184161808743637,
    "pos_max": 21.542874629700727,
    "phi": 1.363773652755503,
    "w": 3.0491139888763428,
    "qual": 0.9602792259057363,
    "hit": 97.33333333333334
  }
}
```
