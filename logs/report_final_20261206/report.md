# 仿真验收矩阵报告

生成时间：2026-12-06 22:15:07

## 抓取成功矩阵（PURE_PHYSICAL）

来源：`logs\sweep_scissors_review_4cls_20261206_r3\summary.json`

| 器械 | 成功/总数 | 成功率 | Wilson 95% | 失败标签 |
|---|---|---|---|---|
| forceps | 19/20 | 95.0% | [76.4%, 99.1%] | {"FAIL_SLIP": 1} |
| hemostat | 20/20 | 100.0% | [83.9%, 100.0%] | {} |
| scalpel | 20/20 | 100.0% | [83.9%, 100.0%] | {} |
| scissors | 20/20 | 100.0% | [83.9%, 100.0%] | {} |

## 剪刀启用评审（仿真）

- 旧三类逐 seed 无回退：**否**
- 回退项：[{"seed": 4, "tool": "forceps", "new_tag": "FAIL_SLIP", "baseline_tag": "PURE_PHYSICAL"}]
- 改善项：[{"seed": 14, "tool": "forceps", "new_tag": "PURE_PHYSICAL", "baseline_tag": "FAIL"}]
- 旧三类总数：本次 {"forceps": 19, "hemostat": 20, "scalpel": 20} / 对照 {"scalpel": 20, "hemostat": 20, "forceps": 19}
- 剪刀：20/20 PURE_PHYSICAL，Wilson95=[0.839,1.000]
- 评审后启用：**否（保持 enabled=false）**

## 语言 → 抓取 → 放置（仿真）

- 指令解析：通过
- 抓取：59/60，Wilson95 [0.9114, 0.9971]
- 抓取+放置：57/60，Wilson95 [0.863, 0.9829]
- 抓取失败：{"FAIL_SLIP": 1}
- 放置失败：{"FAIL_PLACE_UNSTABLE": 1, "FAIL_PLACE_NOT_RELEASED": 1}

| 器械 | 抓取 | 抓取率 | 抓取 Wilson95 | 抓取+放置 | 放置率 | 放置 Wilson95 |
|---|---|---|---|---|---|---|
| scalpel | 20/20 | 100.0% | [83.9, 100.0] | 19/20 | 95.0% | [76.4, 99.1] |
| hemostat | 20/20 | 100.0% | [83.9, 100.0] | 20/20 | 100.0% | [83.9, 100.0] |
| forceps | 19/20 | 95.0% | [76.4, 99.1] | 18/20 | 90.0% | [69.9, 97.2] |
- 说明：仿真验收，不能当作真机成功率；放置判据见 core.grasp_pipeline._sim_place

## 失败根因时序诊断（仿真）

| 器械 | seed | 安全 | 验收标签 | 主因 | 证据 | 最大力/N | 闭合前间距/mm | 闭合前对中/mm | 抬升漂移/mm |
|---|---|---|---|---|---|---|---|---|---|
| forceps | 14 | 0 | FAIL_SLIP | CONTACT_MODEL | OVERFORCE,SINGLE_SIDE | 178.868 | 37.035 | 2.4 | 294.523 |
| forceps | 1 | 1 | FAIL | INCONCLUSIVE |  | 0.0 | None | None | 0.0 |
| forceps | 14 | 1 | FAIL | CONTACT_MODEL | OVERFORCE,SINGLE_SIDE | 262.649 | 37.035 | 2.9 | 0.0 |
| hemostat | 6 | 1 | FAIL | GEOMETRY_XY_ALIGN | XY_MISALIGN,OVERFORCE | 98.866 | 34.039 | 36.3 | 0.0 |

## 6D 链路（合成网格验证）

> 程序化几何导出的 STL 合成网格；仅验证 pose6d 接口与模板渲染→ICP→ADD-S 链路，不代表真实 6D 精度。真实精度需 CAD/多视角网格与真实 RGB-D 重测。

| 器械 | ADD-S 均值/mm | 5cm+5° 命中率 | 渲染来源 |
|---|---|---|---|
| scalpel | 9.76 | 60% | stl_mesh |
| hemostat | 7.44 | 100% | stl_mesh |
| forceps | 5.91 | 100% | stl_mesh |
| scissors | 6.91 | 100% | stl_mesh |

## 消融 / 训练评测

### v4 冻结 test（3 seeds）
- 总体 AP50：0.7397，AP50:95：0.3160
- 注意：仿真冻结 test；depth_holes 覆盖全部帧、no_depth_holes=0，无孔洞场景不可由本测试集外推。不是真机精度。

| 类别 | AP50 | AP50:95 |
|---|---|---|
| scalpel | 0.7114 ± 0.0139 | 0.3704 ± 0.0045 |
| hemostat | 0.8730 ± 0.0146 | 0.3866 ± 0.0009 |
| forceps | 0.7259 ± 0.0115 | 0.3353 ± 0.0046 |
| scissors | 0.6484 ± 0.0412 | 0.1717 ± 0.0077 |
