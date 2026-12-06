# v4 冻结 test 评审报告（3 seeds）

- 测试帧：40，GT 实例：320
- 总体 mask AP50：0.7397 ± 0.0157
- 总体 mask AP50:95：0.3160 ± 0.0023

## 逐类 AP

| 类别 | AP50 | AP50:95 |
|---|---|---|
| 手术刀(scalpel) | 0.7114 ± 0.0139 | 0.3704 ± 0.0045 |
| 止血钳(hemostat) | 0.8730 ± 0.0146 | 0.3866 ± 0.0009 |
| 镊子(forceps) | 0.7259 ± 0.0115 | 0.3353 ± 0.0046 |
| 手术剪(scissors) | 0.6484 ± 0.0412 | 0.1717 ± 0.0077 |

## 混淆矩阵（IoU50，3 seed 求和；行=GT，列=预测）

> rows=GT (background row=FP), columns=prediction (background column=FN)

| GT \ Pred | background | scalpel | hemostat | forceps | scissors |
|---|---|---|---|---|---|
| background | 0 | 297 | 256 | 344 | 311 |
| scalpel | 20 | 164 | 10 | 41 | 5 |
| hemostat | 14 | 11 | 212 | 0 | 3 |
| forceps | 18 | 34 | 9 | 176 | 3 |
| scissors | 54 | 3 | 5 | 3 | 175 |

行归一化（召回视角）：

| GT \ Pred | background | scalpel | hemostat | forceps | scissors |
|---|---|---|---|---|---|
| background | 0.0% | 24.6% | 21.2% | 28.5% | 25.8% |
| scalpel | 8.3% | 68.3% | 4.2% | 17.1% | 2.1% |
| hemostat | 5.8% | 4.6% | 88.3% | 0.0% | 1.2% |
| forceps | 7.5% | 14.2% | 3.8% | 73.3% | 1.2% |
| scissors | 22.5% | 1.2% | 2.1% | 1.2% | 72.9% |

## 反射/孔洞/接触分层

| 分层 | 帧数 | AP50 | AP50:95 |
|---|---|---|---|
| specular_highlight | 20 | 0.7284 | 0.3136 |
| no_specular_highlight | 20 | 0.7622 | 0.3301 |
| depth_holes | 40 | 0.7397 | 0.3160 |
| no_depth_holes | 0 | — | — |
| contact | 25 | 0.7037 | 0.3061 |
| non_contact | 15 | 0.8193 | 0.3497 |

反光层 − 无放光层 AP50 差：**-0.0338**

## 限制

- 冻结 test 的 `depth_holes` 覆盖全部 40 帧，`no_depth_holes=0`；本报告不能给出“无孔洞”场景结论。
- 混淆矩阵为 IoU50 实例匹配统计，类别间形近（镊子/剪刀）混淆明显。
- 仿真数据，不能当作真机精度。
