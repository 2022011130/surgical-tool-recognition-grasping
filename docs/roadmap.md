# 执行路线图（四器械 · 真机导向）

本文是当前唯一的执行顺序与验收口径。原则：**先把手术刀、止血钳、组织镊、手术剪四类做到高成功率，再新增牙科/根管工具**；所有真机结论必须现场复测，不能用仿真或合成数据代替。

## 0. 已确认与仍待现场确认

| 事项 | 当前约定 |
|---|---|
| 器械范围 | `scalpel` / `hemostat` / `forceps` / `scissors`；四类达标前不新增 |
| 夹爪 | AgileX PiPER + 蓝色平行二指夹爪；仿真最大开度约 0.10 m。真实最小/最大开度、最大夹持力仍需现场测量 |
| 夹持力 | 仿真默认目标 6 N；真机用扭矩阈值 0.30 N·m、上限 0.65 N·m 与开度代理，不是六维力反馈 |
| 台面 | 亮青蓝手术布，仿真默认 `(0.10,0.52,0.70)`，可设 `SIM_DRAPE_RGB`；真实纹理/色号待现场照片核对 |
| 相机 | 高杆/主视相机为 `263322070776`；随臂 `262522072447`、`263422075784` 与 J6 的对应关系需现场枚举 |
| 材质 | 全部按不锈钢建模与训练，颜色只作辅助，不走“颜色分割为主”旧路线 |
| CAD/STL | 当前没有；先用程序化几何。正式 6D 模型仍需 CAD 或经检查的多视角网格 |

## 1. 阶段状态（P0–P7）

| 阶段 | 目标 | 当前状态 | 验收口径 |
|---|---|---|---|
| P0 | 立项与数据规范 | **离线部分完成** | 四器械注册表、数据 schema v2、指标与复现命令齐备；硬件尺寸/CAD 待确认 |
| P1 | 仿真与安全 | **已完成并回归** | 蓝色台面、剪刀几何、桌面/非目标包围盒预检、可选腕部 hook；默认链路不变 |
| P2 | 实例分割训练栈 | **代码闭环完成，正式训练未做** | 四类采集/训练/评估可运行；逐类 IoU 与漏检率达标后才启用剪刀 |
| P3 | 6D 位姿估计 | **只完成接口，不是 6D 模型** | 需 CAD/网格与真实 RGB-D；ADD(-S)、5 cm/5° 分层指标待测 |
| P4 | 抓取与腕部微调 | **离线部分完成** | 6D 候选、手眼标定、阈值微调已测；真实手眼与腕部闭环待现场 |
| P5 | 语音与系统集成 | **离线部分完成** | 本地 ASR 可插拔；文本/语音冲突拒执行；麦克风实测未完成 |
| P6 | 真机实验与论文 | **等硬件** | 每类 20–30 次、失败矩阵、Wilson 区间与消融 |
| P7 | 真 VLA | **暂缓** | 需遥操作示教与 GPU；当前语言解析不是动作输出 VLA |

## 2. 本轮已落地的离线能力

### P1 仿真与安全

- 手术布颜色统一到 `core/config.py`，demo、采集、诊断共用同一色值。
- 手术剪程序化几何与抓取段已注册，但保持 `enabled=false`，避免旧权重类别错位。
- `core/safety.py` 增加桌面平面与非目标器械 AABB 检查；目标器械自动排除，随 `SAFETY_ENABLE=1` 生效。
- `core/grasp_pipeline.py` 在趋近后及下降段逐 link 检查碰撞，不把底座与手指合并成会包含指间空区的大 AABB；默认 `SAFETY_ENABLE=0` 时零行为变化。
- `grasp_seed_sweep.py` 默认使用仿真 `{}` 相机配置，避免现场外参把仿真回归误判为整帧漏检。

### P2 四器械实例分割

`SegNet` 可从权重推断宽度与输出类别数；采集、训练、评估支持显式类别列表，旧默认三类不变。训练入口逐一检查所选注册表 ID 的前景像素，目标类缺失或 ID 越界会直接拒绝训练，避免生成“五通道但没有剪刀样本”的伪四类权重。

```bash
# 1) 合成数据：显式包含 staged 的手术剪；使用独立目录，不覆盖旧数据
python scripts/sim/collect_seg_data.py --classes scalpel,hemostat,forceps,scissors --scenes 2000 --out data/seg_net_4cls

# 2) 训练：输出新文件，禁止未备份就覆盖活跃权重
python scripts/sim/train_seg_net.py --classes scalpel,hemostat,forceps,scissors --data data/seg_net_4cls --out data/seg_net/seg_net_b_4cls.pt --epochs 60

# 3) 冻结仿真场景评估；模型类别数从 head 自动读取
python scripts/sim/eval_seg_net.py --classes scalpel,hemostat,forceps,scissors --model data/seg_net/seg_net_b_4cls.pt --scenes 100 --metal-tools
```

正式启用门槛：刀/钳/镊逐类前景 IoU ≥0.55、剪 ≥0.45，验证集整帧漏检率 <5%，且三类旧器械的 seeds 0–19 成功率不下降。达到门槛后才允许修改 `scissors.enabled`；本轮临时一轮训练只验证软件链路，不是可用模型。

AutoDL 建议：实例分割先用 RTX 4090 24GB；6D 位姿有 CAD 后再考虑 A100 40GB；没有示教数据时不租 VLA 训练实例。训练脚本不依赖 Linux 专属接口，Windows 可采集与小规模自检，AutoDL 可复用同一命令。

### P3/P4 位姿、手眼与微调

- `core/grasp_6d.py`：从 `T_world_tool` 和注册表可抓段生成主/备抓取点；检查夹爪开度、位姿协方差与工具倾斜。
- `GRASP_SOURCE=pose6d` 可消费感知结果中的 `pose` 与 `pose_cov`。当前执行层只支持长轴近似水平，超过 30° 或标准差超限会拒抓，**不伪装任意姿态抓取**。
- `core/calibration_chain.py`：`solve_eye_in_hand()` 求 `T_gripper_camera`，OpenCV 精简构建缺少 `calibrateHandEye` 时使用 NumPy 后备求解；`wrist_pixels_to_base()` 完成腕部像素+深度到基座变换。
- `WRIST_REFINE_ENABLE=1` 时，下降中点调用注入的 `WRIST_TARGET_PROVIDER(tool_type)`；偏差 ≤3 mm 不动，超过后单次修正限幅 15 mm，provider 缺失或失败即中止。
- 真机手眼标定仍必须现场采集同步位姿；离线合成测试不构成现场标定结论。

### P5 语音/文本

- `core/speech.py`：可选 `sounddevice` + `faster-whisper`，默认关闭、默认 CPU、只加载本地模型，不自动下载。
- 输入窗口新增语音按钮：可单独语音，也可在文本框已有文本时组合；文本优先，但两者解析出不同器械时要求确认，不执行。
- 环境变量与离线自测命令见 `docs/CONFIG.md`。真实麦克风、中文识别率与延迟均待现场验证。

### 本轮最终验证

- 完整 CI **5/5**：216/216 单测、115 文件语法与 pyflakes、标定自检 5/5、e2e scalpel seed0 PURE_PHYSICAL。
- 默认三类 perception、seeds 0–19：**59/60**，scalpel 20/20、hemostat 20/20、forceps 19/20；与旧蓝布基线逐 seed 完全一致。证据：`logs/sweep_integrated_20261206/summary.json`。
- `SAFETY_ENABLE=1` 三类 seed0：**3/3 PURE_PHYSICAL**。证据：`logs/sweep_safety_on_final_20261206/summary.json`。该结果只证明安全开启冒烟，不代表四类或真机成功率。

## 3. 待硬件/数据，不在本轮伪造完成

1. 四器械实物尺寸、质量、最小可夹直径与夹爪真实开度/夹持力。
2. 四器械 CAD/STL 或经人工检查的多视角网格；高反光不锈钢的多视角重建需单独评估。
3. 每类真实 RGB-D/掩码/6D 位姿数据；冻结测试集按采集场次隔离。
4. 高台相机复标、腕部 eye-in-hand 标定、基座/桌面复核。
5. 每类真机 20–30 次闭环、失败分类、置信区间与消融。
6. P7 真 VLA 所需遥操作示教与 GPU 训练。

## 4. 明确不做

- 四类器械达标前新增牙科/根管工具。
- 把一轮冒烟训练称为可用权重，或把仿真成功率写成真机成功率。
- 继续依赖颜色阈值作为不锈钢器械的主感知路径。
