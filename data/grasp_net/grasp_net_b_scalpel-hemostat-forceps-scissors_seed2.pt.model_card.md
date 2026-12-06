# 模型卡片

- 权重: `grasp_net_b_scalpel-hemostat-forceps-scissors_seed2.pt`
- 模型: `GG-CNN style GraspNet`
- 随机种子: `2`
- 数据性质: `synthetic/simulation depth-only; no real-robot validation`
- 限制: 合成/仿真指标不等于真机指标；未通过评审不得启用新器械。

## 最终验证指标

```json
{
  "best_validation": {
    "pos": 1.5885667982954765,
    "pos_max": 12.808401584292564,
    "phi": 1.2280780019199478,
    "w": 0.6925545334815979,
    "qual": 0.9390690213441849,
    "hit": 98.0
  },
  "frozen_test": {
    "pos": 1.5588446892942522,
    "pos_max": 19.077335199781235,
    "phi": 1.2708170403279573,
    "w": 0.962768018245697,
    "qual": 0.9561357659101486,
    "hit": 98.66666666666667
  }
}
```
