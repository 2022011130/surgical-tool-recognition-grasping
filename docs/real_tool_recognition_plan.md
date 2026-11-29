# 真实手术器械识别与抓取方案

> **识别方案记录（2026-11-27），部分内容已实现，不能按“全部待做”理解。** 当前模块、注册表、采集/标注/评测脚本以 `docs/FILES.md` 为准；当前真实数据缺口与硬件证据见 `docs/piper_real_robot_handoff.md`。

> 目标：让现有程序在真实 RGB-D 相机的画面里稳定识别**当前 3 类 + 后续持续新增**的手术器械，
> 并驱动现有真机抓取链路；不依赖器械色标（色标仅作可选冷启动手段）。

**已确认场景前提（据此收敛范围）**：

- 器械单件分散摆放、互不遮挡 → 现阶段不需要实例拆分，S1（多类分割）足够；
- 背景为深色手术单 → 金属与背景对比度好，颜色阈值可保留为辅助/回退，但不作为主路径；
- 新器械每类可采 200–500 帧真实数据 → 可做完整域适配微调（先冻主干再全量），
  伪标签只用来降低标注成本，不作为唯一数据来源。

---

## 1. 现状与问题（实测）

用上传的三张真实器械照片跑了现有颜色阈值（`core/perception.py` 的 `CLASS_COLORS`）：

| 图片 | scalpel（灰） | hemostat（蓝） | forceps（金） |
|---|---|---|---|
| 镊子（深褐金属，白底） | **98.91%**（含整片背景） | 0% | 0.01% |
| 止血钳（不锈钢，白底） | **99.20%**（含整片背景） | 0% | 0.30% |
| 手术刀柄（不锈钢，白底） | **99.81%**（含整片背景） | 0% | 0% |

根因：

1. **颜色路径假设不成立**：设计前提是"刀=暗钢、钳=蓝柄、镊=金柄"且背景为绿色手术单；
   真实不锈钢三件全是低饱和金属色 → 蓝/金阈值 0 命中，灰阈值把白背景整片吃掉。
2. **分割网络处于合成域**：`seg_net` 由 `TINY_RENDERER` 合成渲染训练（含金属变体 ensemble），
   没见过真实高光、白背景、真实器械几何；镜面反射还会让 D435 深度出现空洞。
3. **类别硬编码**：同一组三类名称散落在 7 处——
   `core/perception.py`（SEG_CLASSES / CLASS_COLORS）、`core/seg_net.py`（CLASS_NAMES / N_CLASS）、
   `core/real_data.py`（CLASS_IDS）、`demo_grasp.py`（TOOL_SPECS 使用处、按键映射）、
   `core/vla.py`（指令白名单）、`scripts/sim/diag_e2e.py`、`scripts/sim/grasp_seed_sweep.py`。
   每加一件器械都要改多处并重训，**不具备扩展性**。
4. **缺少真实数据闭环**：`scripts/real/rs_viewer.py` 只能按键存快照；没有"采集→标注→训练→评测"的
   数据集流程；`scripts/sim/online_learn.py` 是对**抓取网络**做失败回流，不训练分割网络。

已具备、可直接复用的能力：

- 真机后端与安全门（`core/backend.py`）、夹爪力反馈判定（`demo_grasp.force_closure_real`）；
- 真实相机接入（`core/camera.py` 的 `RealSenseSource`，含深度对齐到彩色）；
- 标定脚本与模板（内外参 / 桌面高度 / 基座对齐，`scripts/real/calib_*.py` + `config/calibration.json`）；
- 离线推理入口（`scripts/real/offline_infer.py`，已走真实相机内参/外参路径）；
- 合成数据生成与训练（`collect_seg_data.py` / `train_seg_net.py`）、60 次并行回归与基线对比。

---

## 2. 目标与验收标准

功能目标：给定真实 RGB-D 一帧，输出每件器械的 `{类别, 实例掩码, 世界坐标, 主轴朝向, 可抓段}`，
直接喂给现有 `demo_grasp` 抓取流程；新增器械通过配置与数据接入，**不改业务代码**。

验收口径（真实测试集：单件、无遮挡、0.4–0.8 m、每类 ≥30 帧，固定不参与训练）：

| 指标 | 门槛 |
|---|---|
| 检出率（每类） | ≥ 95% |
| 前景分割 IoU（器械 vs 背景） | ≥ 0.85 |
| 实例分割 mIoU（多件场景） | ≥ 0.70 |
| 世界坐标中心误差 | ≤ 5 mm |
| 主轴角度误差 | ≤ 5° |
| 真机抓取（现有 3 类各 20 次） | 纯物理成功率 ≥ 90% |
| 仿真回归（seeds 1-20 × 3 类） | 保持 60/60，不因改造退化 |

失败必须落到明确标签，新增：`FAIL_VISION_LOWCONF`（置信度不足）、`FAIL_NO_DEPTH`（有效深度不足）、
`FAIL_OVERLAP`（实例粘连无法拆分）。

---

## 3. 总体架构

```
真实 RGB-D
  │
  ├─[A 数据层] 采集 → 半自动标注 → 数据集（合成 + 真实混合）
  │
  ├─[B 感知层] 前景分割 → 实例拆分 → 分类 → 位姿/可抓段
  │        ↑ 类别注册表（config/tools.json）
  │
  ├─[C 标定层] 内参/外参/桌面高度/基座对齐（已有脚本，只需填 config）
  │
  └─[D 执行层] 现有 backend + 抓取流程（按注册表取尺寸/可抓段/抓取参数）
```

核心设计：**一切以类别注册表为准**。类别数、名称、几何、可抓区域、权重路径都从
`config/tools.json` 读取，代码里不再出现 `"scalpel"/"hemostat"/"forceps"` 字面量（默认配置保持这三类）。

---

## 4. 关键改造

### 4.1 类别注册表（扩展新器械的关键）

新增 `config/tools.json`（默认即现有 3 类，行为不变）：

```json
{
  "version": 2,
  "classes": [
    {
      "id": 1,
      "key": "scalpel",
      "name_cn": "手术刀",
      "enabled": true,
      "geometry": {"length": 0.17, "width": 0.012, "height": 0.010, "mass": 0.03},
      "grasp": {
        "segments": [{"t0": 0.55, "t1": 0.85, "width": 0.010}],
        "avoid": "blade_end"
      },
      "color_hint": {"hsv_lo": [0, 0, 55], "hsv_hi": [180, 45, 255]},
      "weights": "data/seg_net/seg_net_b.pt"
    },
    {"id": 2, "key": "hemostat", "name_cn": "止血钳", ...},
    {"id": 3, "key": "forceps", "name_cn": "镊子", ...}
  ]
}
```

新增 `core/tool_registry.py`：加载/校验（id 唯一、key 合法、权重存在）、
`classes()` / `class_ids()` / `by_key()` / `enabled_keys()`。

替换点：

| 文件 | 现状 | 改为 |
|---|---|---|
| `core/perception.py` | `SEG_CLASSES`、`CLASS_COLORS` | 由注册表生成（color_hint 缺省则跳过颜色路径） |
| `core/seg_net.py` | `CLASS_NAMES`、`N_CLASS=4` | `N_CLASS = 1 + len(classes)`，checkpoint 内记录类别 key 顺序 |
| `core/real_data.py` | `CLASS_IDS` | 取自注册表 |
| `demo_grasp.py` | `TOOL_SPECS`、按键 1/2/3、`"scalpel"` 字面量 | 注册表 + 仿真几何（仿真仍可用 `tool_model`，仅训练/演示用） |
| `core/vla.py` | 三类白名单 | 注册表 key 校验 |
| `scripts/sim/diag_e2e.py`、`grasp_seed_sweep.py` | 默认三类 | 默认取注册表启用项（仿真回归仍固定三类） |

### 4.2 感知策略（不依赖颜色）

分两级落地，先简单后稳健：

- **S1（先做）多类分割 + 深度几何**
  - 输入 RGB-D（沿用 256×256 裁剪与 4 通道），输出 1+N 类；
  - 每类取连通域 → `_pose_from_mask` 的 PCA/平面估计（现有逻辑保留）；
  - 深度有效性不足 → `FAIL_NO_DEPTH`，不要拿 0/NaN 硬算。
- **S2（器械数 ≥10 或遮挡频繁时升级）类别无关实例分割 + 分类**
  - 二分类"器械 vs 背景"（对长尾新类最友好）；
  - 连通域/分水岭做实例拆分 → 形状+尺寸特征或小 CNN 分类；
  - 新器械只需少量样本即可加入。

深度鲁棒性（两阶段都要做）：

- 反光空洞：3×3/5×5 形态学闭运算补洞，只统计有效深度像素；
- 位姿只在实例内部有效深度上做平面拟合/主轴 PCA；
- 实例有效像素 < 阈值（如 120 px）或置信度 < 0.80 → 明确失败标签。

### 4.3 数据层（真实数据闭环）

1. `scripts/real/collect_real_data.py`（基于 `camera.RealSenseSource`）
   - 每帧保存 `rgb.png`（RGB）、`depth.npy`（米制 float32）、`meta.json`
     （时间戳、SN、内参、`extrinsics_source`、标定版本、采集人/场景备注）；
   - 支持连续采集（可配帧率）与按键触发；目录按 `日期/场景/器械组合` 组织；
   - 采集前强制检查：相机已连接、外参来源为 `calibration`（否则警告）。
2. `scripts/real/annotate_real.py`（半自动标注）
   - 用当前 `seg_net` 伪标签 + 深度前景生成初始掩码；
   - 鼠标/键盘修正（挑错实例、改类、擦除、合并/拆分），支持"只标注新增器械"；
   - 导出与现有训练一致的 npz：`rgb(256,256,3) / depth(256,256) f16 / mask(256,256) u8 / labels(N,5)`。
3. 合成域增强（扩展现有 `collect_seg_data.py`）
   - 背景：白布、金属盘、深/浅色布；器械：金属银、深钢、镀层；
   - 光照/高光/相机位姿/深度噪声/空洞模拟；保持 60/60 回归不受影响（默认参数不变）。
4. 数据划分：按"场景/日期"划分 train/val/test，测试集冻结。

### 4.4 训练与评测

- `scripts/sim/train_seg_net.py` 改造：
  - `--data` 可传多个目录（合成 + 真实）混合采样；
  - 类别数/名称从注册表读取，checkpoint 写入 `class_keys` 与输入尺寸；
  - 类别不均衡用采样权重；两阶段微调（先冻结主干只训头，再全量）。
- 新增 `scripts/real/eval_real_seg.py`：
  - 逐类 IoU/召回、混淆矩阵、中心/角度误差、失败案例导出（按标签分目录）；
  - 输出 JSON 供 CI/回归对比（沿用 `summary.json` 风格）。

### 4.5 抓取层

- 抓取段由注册表 `grasp.segments` 给出（沿主轴比例区间，避开刃口/尖端/环柄），
  `demo_grasp` 选点时只在该区间内采样；
- 尺寸/开度：用注册表实测宽度，必要时按器械调 `GRASP_CLOSE_SCALE`；
- 真机验证顺序：**识别 → 空跑定位（不闭合）→ 低速小力闭合 → 抬升**；
- `force_closure_real` 的 0.30 N·m 与开度门限在真机上按器械重新标定并记录到注册表；
- 金属薄件降低下降速度、增加闭合保持时间，减少打滑。

---

## 5. 实施阶段（里程碑）

| 阶段 | 内容 | 产出 |
|---|---|---|
| **P0 地基** | 注册表 + 7 处硬编码替换；`collect_real_data`；`annotate_real`；相关单测 | 默认 3 类行为不变，单测全绿，仿真 60/60 |
| **P1 域适配** | 合成增强（金属/深色布）；每类 200–500 帧（3 类约 600–1500 帧）混合训练；`eval_real_seg` | 真实测试集指标达标报告 |
| **P2 位姿/抓取** | 深度补洞与有效性门限；注册表抓取段；失败标签；仿真回归 | 真机可用的识别→抓取点输出 |
| **P3 真机闭环** | 标定（已有）→ 空跑 → 低速抓取 → 力/开度标定 | 现有 3 类真机成功率报告 |
| **P4 扩展 SOP** | 新器械 6 步流程固化（见下） | 新增器械不改代码 |

**新增器械 SOP**：① 在 `config/tools.json` 登记（id/key/尺寸/可抓段）→
② `collect_real_data` 采 50–100 帧 → ③ `annotate_real` 半自动标注 →
④ 混合数据微调 → ⑤ `eval_real_seg` 达标 → ⑥ 真机空跑+低速抓取验证。

---

## 6. 风险与对策

| 风险 | 对策 |
|---|---|
| 不锈钢高光/镜面导致深度缺失 | 补光/换角度；形态学补洞；有效深度门限 + `FAIL_NO_DEPTH`；必要时偏振片/结构光 |
| 白背景与金属同色，颜色路径失效 | 已确认使用深色手术单；颜色阈值仅作辅助；训练增强仍覆盖白/深色背景 |
| 器械重叠/遮挡 | 已确认单件分散；S2 实例分割作为器械数 ≥10 或出现重叠时的升级项 |
| 新类样本少（长尾） | S2 二分类+分类头；少量样本微调；难例挖掘 |
| 与现有仿真验收冲突 | 注册表默认 3 类；仿真路径不动；CI 保留 60/60 与 74 条单测 |
| 真实数据标注成本 | 伪标签+人工修正；先标新增器械；可选用色标冷启动 |
| 相机/机械臂未连接 | P0/P1 全部可离线完成；P3 等硬件就绪 |

---

## 7. 文件清单

新增：

- `config/tools.json` — 类别注册表（默认 3 类）
- `core/tool_registry.py` — 注册表加载/校验
- `scripts/real/collect_real_data.py` — 真实 RGB-D 数据集采集
- `scripts/real/annotate_real.py` — 半自动标注（伪标签 + 人工修正）
- `scripts/real/eval_real_seg.py` — 真实测试集评测
- `docs/real_tool_recognition_plan.md` — 本方案

修改：

- `core/perception.py`、`core/seg_net.py`、`core/real_data.py`、`core/vla.py`
- `demo_grasp.py`（注册表驱动，仿真几何仍走 `tool_model`）
- `scripts/sim/train_seg_net.py`、`scripts/sim/collect_seg_data.py`（增强）
- `scripts/sim/diag_e2e.py`、`scripts/sim/grasp_seed_sweep.py`（默认类别取注册表）
- `tests/test_smoke.py`（注册表解析、类别数一致性、checkpoint 元数据）

---

## 8. 验收命令（落地后）

```powershell
# 采集真实数据
python scripts/real/collect_real_data.py --sn 263322070776 --out real_data/dataset/2026-12-01/lab1

# 半自动标注
python scripts/real/annotate_real.py --in real_data/dataset/2026-12-01/lab1

# 合成 + 真实混合训练
python scripts/sim/train_seg_net.py --data data/seg_net,real_data/dataset/2026-12-01/lab1/labeled

# 真实测试集评测（输出 JSON 指标）
python scripts/real/eval_real_seg.py --data real_data/dataset/real_test --out logs/real_seg_eval.json

# 仿真回归不退化
python scripts/sim/grasp_seed_sweep.py --seeds 1-20 --jobs 4 `
    --compare logs/sweep_openblas_full/summary.json
```
