# 执行路线图与未完成清单（四器械 · 真机导向）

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
| P0 | 立项与数据规范 | **规范初版完成，实测参数与论文贡献未冻结** | 四器械注册表、数据 schema v2、指标与复现命令已写；实物尺寸、夹爪能力和 CAD 待确认 |
| P1 | 仿真与安全 | **默认/规则三类 59/60；安全全开 57/60，未通过；四类回归未完成** | perception 与 geometry-rule 均为 scalpel 20/20、hemostat 20/20、forceps 19/20；安全开启仍有 3 例失败，不能称四类高成功率 |
| P2 | 新感知训练系统 | **GPU 入口、正式划分、实例分割栈与四类合成训练已落地；v1–v4 均完成三 seed 验收，v4 冻结 test 显著提升但仍未完成剪刀启用评审** | YOLOv8-seg + BGRD、实例 AP/混淆矩阵、多 seed 和模型卡均已接入；v4 test AP50 为 0.729840–0.757753，剪刀最弱为 0.617045–0.695032；离线合成指标仍不等于真机能力 |
| P3 | 6D 位姿估计 | **只完成消费接口，不是 6D 模型** | 需 CAD/网格、真实估计器与 RGB-D；ADD(-S)、位姿命中率分层指标待测 |
| P4 | 抓取与腕部微调 | **离线算法接口完成，真实闭环未完成** | 6D 候选、合成手眼、阈值微调已测；真实 provider、手眼与力阈值待现场 |
| P5 | 语音与系统集成 | **本地模型、预录音频、别名/命令及冲突二次确认已验收；真实现场与端到端流程待测** | 干净 23/23、20 dB 人为噪声 7/7；TTS 和人为噪声不能替代真实麦克风与说话人 |
| P6 | 真机实验与论文 | **未完成，等硬件与真实数据** | 每类 20–30 次、失败矩阵、Wilson 区间、消融与论文图表均未完成 |
| P7 | 真 VLA | **未开始，暂缓** | 需遥操作示教与 GPU；当前语言解析不是动作输出 VLA |

## 2. 本轮已落地的离线能力

### P1 仿真与安全

- 手术布颜色统一到 `core/config.py`，demo、采集、诊断共用同一色值。
- 手术剪程序化几何与抓取段已注册，但保持 `enabled=false`，避免旧权重类别错位。
- `core/safety.py` 增加桌面平面与非目标器械 AABB 检查；目标器械自动排除，随 `SAFETY_ENABLE=1` 生效。
- `core/grasp_pipeline.py` 在趋近后及下降段逐 link 检查碰撞，不把底座与手指合并成会包含指间空区的大 AABB；默认 `SAFETY_ENABLE=0` 时零行为变化。
- `grasp_seed_sweep.py` 默认使用仿真 `{}` 相机配置，避免现场外参把仿真回归误判为整帧漏检。
- 闭合阶段的力目标提前停止新增双侧真实接触门，避免单侧达到 6 N 就冻结闭合；geometry-rule 的 hemostat seed14/18/19 因此恢复为 `PURE_PHYSICAL`，默认目标力、40 N 夹持限幅和滑移判据均未改变。
- `SimBackend.snap_joints` 只在 `SAFETY_ENABLE=1` 时同步重置后的电机目标，避免旧目标在下一物理步反向冲击；默认、geometry-rule 和 BC 不启用该同步。安全 forceps seed8/17 因此恢复为 `PURE_PHYSICAL`。
- 当前 `SAFETY_ENABLE=1` 的 60 例全量回归为 **57/60 PURE_PHYSICAL**：scalpel 20/20、hemostat 19/20、forceps 18/20。相对 repair1 修复 forceps seed8/17，但新增 hemostat seed6 安全停机回退；forceps seed1/14 仍失败。证据为 `logs/sweep_safety60_repair3_20261206/summary.json`，不得以总数上升掩盖逐项回退。

### P2 GPU 训练入口、正式划分与 YOLOv8-seg 实例分割

- `core/training.py` 统一 YAML/JSON、CPU/CUDA、CUDA 真实前向/反向自检、AMP、多 seed、最小样本/batch 门禁、按 session 隔离的正式划分和测试集 SHA256 冻结。旧按帧 random 只保留历史复现，并明确标记为非论文划分。
- `scripts/sim/train_yolo_seg.py` 已接入真实 Ultralytics YOLOv8-seg，包装实际 `optimizer.step` 统计有效训练步，未达 `min_steps` 会写 `FAILED.json` 且拒绝交付模型卡。`core/instance_seg.py` 提供独立实例 ID、同类多实例、mask AP50/AP50:95、混淆矩阵及反光/深度空洞分层。
- 四通道输入是真实 **BGRD**：D=0 表示无效深度，D=1..255 线性映射 0.85–1.20 m；原始米制深度、有效位和相机坐标法向另存，不是把深度复制成伪 RGB。
- 正式实例数据 v1 共 480 帧、12 个 session、3200 个实例，覆盖 A/B 几何个体、单实例/多实例/接触粘连、剪刀开/合、金属高光和深度孔洞；BGRD 划分为 train 400、val 40、test 40，冻结清单为 `data/seg_yolo_4cls/formal_split.json`。
- 正式抓取数据 v1 共 600 场景、38,286 条标签，四类分别 9,277 / 8,981 / 9,691 / 10,337 条；按 session 划分为 train 400、validation 50、test 150，测试文件已逐文件核验 SHA256。
- AutoDL RTX 4090 上 CUDA 自检通过。抓取网络 1-epoch benchmark 为 255.735 帧/s、31.967 step/s、50 个真实训练步，峰值显存约 0.1468 GB；benchmark 不保存权重。
- 抓取网络三 seed 均完成 40 epochs、每个报告 2000 steps。冻结 test 命中可行区分别为 97.333% / 98.667% / 98.667%，质量分别为 0.960279 / 0.965294 / 0.956136。它们只是合成深度离线指标，不等于仿真抓取成功率或真机性能。
- YOLOv8-seg 的本地/云端 smoke 已验证 4 通道首层、预训练迁移、AMP、真实训练/验证和权重保存。v1 三 seed 权重与模型卡已下载并本地加载核验，但云端原始评估（conf=0.25）的实例掩码冻结 test AP50 仅为 **0.175603 / 0.220298 / 0.180918**，AP50:95 为 **0.067051 / 0.089997 / 0.072227**，剪刀 AP50 接近零，不能判定达标。另用本机 CPU 按 conf=0.001/max_det=300 复测并另存 `frozen_test_metrics_conf0001.json`，AP50 为 **0.228430 / 0.262356 / 0.219598**，AP50:95 为 **0.081803 / 0.103400 / 0.083923**；该文件不覆盖云端原始基线。
- v1 低 AP 的主要数据问题已定位到凸包标注：它填平止血钳/剪刀孔洞并扭曲非凸轮廓。v2 改用 `RETR_CCOMP` 非凸外轮廓、孔洞及零宽桥接，复用完全相同的 480 张图像和冻结划分；train/validation/test 标签栅格化平均 IoU 分别从 0.681000/0.679651/0.722341 提升到 **0.969050/0.988068/0.978059**，480 张图像 SHA256 全部一致。证据为 `data/seg_yolo_4cls_contour_v2/label_fidelity.json`；标签保真不等于模型精度。
- v2 三 seed 已完成训练、validation 和冻结 test 评估，统一使用 conf=0.001、max_det=300。validation AP50 为 **0.687137 / 0.694662 / 0.708174**；冻结 test AP50 为 **0.334202 / 0.344121 / 0.288234**，test AP50:95 为 **0.121937 / 0.123094 / 0.098205**。剪刀 test AP50 已从 v1 接近零提升至 0.336716 / 0.360832 / 0.330589，但总体和逐类结果仍不能判定达标，剪刀继续保持 `enabled=false`。
- v2 每 seed 29 个远端产物已下载，含 best/last、模型卡、results.csv、validation/test 指标和图表；全部远端/本地 SHA256 一致，六个权重均在本机以 4×256×256 输入完成 CPU 前向，参数量均为 3,391,644。证据为 `runs/yolo_seg_4cls_contour_v2/artifact_sha256.json`、`local_weight_verification.json` 和各 seed 指标文件。冻结 test 每类 AP、5×5 背景 FP/FN 混淆矩阵和反光分层均保留在 JSON；40 个 test 帧全部有深度孔洞，无孔洞分层为空，不能虚构对照指标。
- v3 在不改冻结 test 的前提下扩充八实例训练/验证分布：train 720 帧/5280 实例/11 sessions，validation 120 帧/800 实例/3 sessions，冻结 test 仍为 40 帧/320 实例/1 session；数据覆盖门禁见 `config/train_yolo_seg_4cls_contour_v3.yaml`，实际规模由 `data/seg_yolo_4cls_contour_v3/split.json` 复核。
- v3 三 seed 均完成 100 epochs、BGRD、AMP、AdamW、lr0=0.00125；梯度累积为 4，每 seed 有 100 行结果和 1157 个实际 optimizer steps，满足 100 步门禁。扩展 validation AP50 为 **0.508121 / 0.511144 / 0.518780**；冻结 test AP50 为 **0.417004 / 0.437865 / 0.403334**，AP50:95 为 **0.157571 / 0.172022 / 0.159138**。统一评估 conf=0.001、max_det=300、imgsz=256。
- v3 剪刀冻结 test AP50 为 **0.356266 / 0.385746 / 0.326699**，仍是最弱类，seed2 略低于 v2 的 0.330589，故 `scissors.enabled` 继续保持 `false`。96 个远端产物全部通过 SHA256 核验，六个 best/last 权重均通过本机四通道 CPU 前向；证据为 `runs/yolo_seg_4cls_contour_v3/download_sha256.json`、`local_verification.json` 和各 seed 指标文件。
- v4 在 v3 基础上新增两个独立训练场次（seed 4200/5200，各 320 帧、每帧 8 实例且含同类接触），train 扩至 **1360 帧 / 10400 实例 / 13 sessions**；validation 120 帧 / 3 sessions 与冻结 test 40 帧 / 320 实例保持不变，test 图像/标签/几何逐字节沿用 v3。配置为 `config/train_yolo_seg_4cls_contour_v4.yaml`，实际规模见 `data/seg_yolo_4cls_contour_v4/split.json`。
- v4 使用 YOLOv8s-seg（11,791,932 参数）、BGRD、AMP、AdamW、lr0=0.00125、200 epochs、batch 16；三 seed 各 4310 个实际 optimizer steps，均通过 100 步门禁。扩展 validation mask AP50 为 **0.821010 / 0.800950 / 0.811480**。
- v4 冻结 test mask AP50 为 **0.731411 / 0.757753 / 0.729840**，AP50:95 为 **0.318367 / 0.315864 / 0.313801**；逐类 AP50：手术刀 0.699618–0.726731、止血钳 0.863589–0.889793、镊子 0.719069–0.739106、剪刀 0.617045–0.695032。相对 v3，总体 AP50 提升约 0.30，剪刀由 0.326699–0.385746 提升到 0.617045–0.695032。
- v4 六个 best/last 权重远端/本地 SHA256 全部一致，并均在本机通过 4×256×256 四通道 CPU 前向（输出 [1,40,1344] 与 [1,32,64,64]）；每 seed 的 `frozen_test_metrics.json`、`results.csv`、模型卡与训练日志均已下载，证据目录 `runs/yolo_seg_4cls_contour_v4/`。
- 数据采集修复：`scripts/sim/collect_seg_data.py` 之前会继承 `config/camera.json` 的真机标定外参，导致新采集出现器械偏出视野并触发可见性门禁；现在与 `collect_grasp_data.py` 一致，默认强制写入输出目录内的 `_sim_camera.json`（内置俯视相机），仅显式设置 `CAMERA_CONFIG` 时才覆盖。修复后完整 CI 仍为 5/5。遗留限制：严格可见性门禁遇到不可见实例会中止整批，本次通过按缺失帧号分段续采补齐 640 帧；该行为尚未改为自动重试，后续采集仍需分段执行。

```bash
python scripts/sim/train_grasp_net.py --config config/train_grasp_4cls.yaml
python scripts/sim/collect_seg_data.py --scenes 320 --classes scalpel,hemostat,forceps,scissors --seed 4200 --start 1000 --session-id contour_v4_train_extra_4200 --multi-instance --contact --coverage --metal-tools --scissor-pose cycle --out data/seg_net_4cls_contour_v4_train_extra
python scripts/sim/prepare_yolo_seg.py --input data/seg_net_4cls --extra-train data/seg_net_4cls_contour_v3_train_extra --extra-train data/seg_net_4cls_contour_v4_train_extra --extra-val data/seg_net_4cls_contour_v3_dev --out data/seg_yolo_4cls_contour_v4 --channels 4 --formal --test-ratio 0.1 --freeze-manifest data/seg_yolo_4cls/formal_split.json --preserve-test-from data/seg_yolo_4cls_contour_v3 --min-train-multi 1200 --min-train-contact 1150 --min-val-multi 80 --min-val-contact 20 --min-val-eight-instances 80 --min-val-sessions 3
python scripts/sim/train_yolo_seg.py --config config/train_yolo_seg_4cls_contour_v4.yaml
python scripts/sim/eval_yolo_seg.py --data data/seg_net_4cls --split-manifest data/seg_yolo_4cls/formal_split.json --split test --model runs/yolo_seg_4cls_contour_v4/seed_0/weights/best.pt --device auto --conf 0.001 --max-det 300 --output runs/yolo_seg_4cls_contour_v4/seed_0/frozen_test_metrics.json
```

剪刀启用门槛保持不变：四类模型达标、旧三类无回退并完成启用评审后才允许修改 `scissors.enabled`；能保存权重不等于允许启用。v4 已把剪刀冻结 test AP50 提升到 0.617045–0.695032，但四类仿真抓取矩阵和旧三类无回退评审尚未完成，因此 `scissors.enabled` 继续为 `false`。

### P3/P4 位姿、手眼与微调

- `core/grasp_6d.py`：从 `T_world_tool` 和注册表可抓段生成主/备抓取点；检查夹爪开度、位姿协方差与工具倾斜；已补 CAD 路径/模板清单校验、离散对称方向结构、ADD 与对称 ADD-S 合成数学评估。没有 CAD/网格时只验收接口，不生成正式 6D 模型或精度。
- `GRASP_SOURCE=pose6d` 可消费感知结果中的 `pose` 与 `pose_cov`。当前执行层只支持长轴近似水平，超过 30° 或标准差超限会拒抓，**不伪装任意姿态抓取**。
- `core/calibration_chain.py`：`solve_eye_in_hand()` 求 `T_gripper_camera`，OpenCV 精简构建缺少 `calibrateHandEye` 时使用 NumPy 后备求解；`wrist_pixels_to_base()` 完成腕部像素+深度到基座变换。
- `WRIST_REFINE_ENABLE=1` 时，下降中点调用注入的 `WRIST_TARGET_PROVIDER(tool_type)`；偏差 ≤3 mm 不动，超过后单次修正限幅 15 mm，provider 缺失或失败即中止。
- 真机手眼标定仍必须现场采集同步位姿；离线合成测试不构成现场标定结论。

### P5 语音/文本

- `core/speech.py`：可选 `sounddevice` + `faster-whisper`，默认关闭、默认 CPU、只加载本地模型，不自动下载。本地 `faster-whisper-small` 已落盘并完成真实音频文件识别，不是读取 transcript 冒充 ASR。
- 输入窗口新增语音按钮：可单独语音，也可在文本框已有文本时组合；文本优先，但两者解析出不同器械时要求确认，不执行。冲突后的“选择文本/选择语音/取消/无关回复”完整二次确认已由预录音频覆盖。
- 干净预录音频 23/23 命令通过，规范化字符准确率 0.903448，平均延迟 3.234 s；20 dB 人为高斯噪声 7/7 命令通过，字符准确率 0.791667，平均延迟 2.608 s。证据为 `logs/speech_offline_audio_corrected_20261206.json` 与 `logs/speech_offline_audio_noise20_corrected_20261206.json`。
- 音频来自神经 TTS，噪声为人工叠加；这些结果不等于真实麦克风、真实说话人和现场噪声验收。环境变量与离线自测命令见 `docs/CONFIG.md`。

### 本轮最终验证

- 最终完整 CI **5/5**：275 项单测运行通过、2 项显式可选测试跳过，128 个 Python 文件语法与 pyflakes、标定自检 5/5、e2e scalpel seed0 PURE_PHYSICAL，最终复测总耗时 55.4 s。
- 默认三类 perception、seeds 0–19：**59/60**，scalpel 20/20、hemostat 20/20、forceps 19/20；与 repair1 逐 seed 完全一致，无新增回退，仅 forceps seed14 为 `FAIL_SLIP`。证据：`logs/sweep_perception60_final_20261206/summary.json`。
- 当前 geometry-rule、seeds 0–19：**59/60**，scalpel 20/20、hemostat 20/20、forceps 19/20；相对 repair1 改善 hemostat seed14/18/19，且无 OK→FAIL 回退，仅 forceps seed14 仍为 `FAIL_SLIP`。证据：`logs/sweep_rule60_repair3_20261206/summary.json`。
- BC 最终复测、seeds 0–19：**60/60**，scalpel/hemostat/forceps 均 20/20，60 个成功幕平均抬升 **105.8 mm**，使用 `data/policies/bc_grasp.pt`；证据：`logs/bc60_final_bc_grasp_20261206.json`。逐 seed 成功状态和抬升值均与 repair1 完全一致，无 OK→FAIL 回退。`eval_policy.py` 只统计成功幕平均抬升，失败幕的非零位移不再混入。
- `SAFETY_ENABLE=1` 三类 seeds 0–19：**57/60 PURE_PHYSICAL**，scalpel 20/20、hemostat 19/20、forceps 18/20。修复 forceps seed8/17，但新增 hemostat seed6 回退；forceps seed1 为接触力安全停机，seed14 为 F/T 安全停机。证据：`logs/sweep_safety60_repair3_20261206/summary.json`。所有失败均保留原判据，不代表真机成功率。
- AutoDL RTX 4090 完成 v4 正式训练：3 seed × 200 epochs，train 1360 / val 120 / 冻结 test 40，三 seed 均通过数据覆盖与真实 optimizer step 门禁；冻结 test mask AP50 为 **0.731411 / 0.757753 / 0.729840**。训练日志为 `logs/train_yolo_v4_20261206.log`，逐 seed 指标在 `runs/yolo_seg_4cls_contour_v4/seed_*/frozen_test_metrics.json`。
- 剪刀启用评审（仿真）：`GRASP_REVIEW_ENABLE=scissors` + 四类抓取权重（network）跑 20 seeds × 4 类 = **79/80 PURE_PHYSICAL**；剪刀 **20/20**，Wilson95 `[0.839, 1.000]`。同源 3 类对照（同权重/同 source）**59/60**。旧三类出现 forceps seed4 OK→FAIL 与 seed14 FAIL→OK 的对调，逐 seed 严格门禁未通过（总数仍 59/60），故 scissors 保持 `enabled=false`。证据：`logs/sweep_scissors_review_4cls_20261206_r3/summary.json`、`logs/sweep_3cls_network4_control_20261206/summary.json`、`logs/report_final_20261206/scissors_review.json`。
- 语言 → 抓取 → 放置（仿真，20 seeds × 3 类 = 60 例）：指令解析全部通过（抓取/放下），抓取 **59/60 PURE_PHYSICAL**，Wilson95 `[0.9114, 0.9971]`；抓取+放置 **59/60 PASS_PLACE**，Wilson95 `[0.9114, 0.9971]`。逐工具抓取/放置：scalpel 20/20、**20/20**；hemostat 20/20、**20/20**；forceps 19/20、19/20。唯一剩余失败为 forceps seed14 抓取 `FAIL_SLIP`（与放置无关）。判据均未放宽。证据：`logs/e2e_20seeds_placefix4_20261206/summary.json`。
- 放置专项修复（本轮）：把固定 4 个落点改为全桌 2cm 网格 + 净空/足印/IK 筛选，`NO_ZONE` 由 3 例降为 **0**；落点补偿改用抬升结束时的实际 EE 姿态（避免姿态分支旋转把器械中心甩出 70–90mm）；搬运/下降按关节最大速度补足步数（原步数不足会让末端落后 IK 目标 70–100mm，这是 hemostat 放置 11/20 的主因）；下降改为纯垂直分步；松爪后仅慢速抬 8cm 且拖动 >8mm 立即停手，松爪等待延长到 480 拍。hemostat 放置因此从 11/20 提升到 **20/20**。证据：`logs/e2e_20seeds_placefix3_20261206/summary.json`。
- 失败根因时序：forceps seed14（常规/安全）为 `CONTACT_MODEL`（闭合前垫间距 37mm、单侧接触、峰值 ≈179/263N）；hemostat seed6（安全）为 `GEOMETRY_XY_ALIGN`（闭合前对中 36.3mm + 98.9N）；forceps seed1（安全）在采集前即停机，证据不足。均未放宽判据。证据：`logs/diag_slip_20261206/summary.json`。
- 合成 6D 链路：程序化几何导出 STL（合成网格）→ 6 视角模板渲染 → ICP → ADD-S；scalpel/hemostat/forceps/scissors 平均 ADD-S **9.76 / 7.44 / 5.91 / 6.91mm**，5cm+5° 命中 60/100/100/100%。仅验证接口与数学，不能当真实 6D 精度。证据：`logs/pose6d_synthetic_20261206_r2/summary.json`。
- 工程化：采集器新增 `--retry/--resume`（坏场景重采样后跳过，不再整批中止，已用强制失败场景验证）；`eval_policy --bc-only` 不再打印 `rule=FAIL`；新增 `report_matrix.py`（Wilson/失败矩阵/剪刀评审/一键报告）、`run_full_matrix.py` 与 `ablation_v4.py`。
- v4 正式评审表（离线）：由既有 3 seed 冻结 test 指标汇总出逐类 AP、IoU50 混淆矩阵与反光/孔洞分层。总体 AP50 0.7397±0.0157；逐类 AP50 手术刀 0.7114、止血钳 0.8730、镊子 0.7259、手术剪 0.6484。反光层比无放光层 AP50 低 0.0338；冻结 test 的 `depth_holes` 覆盖全部 40 帧、`no_depth_holes=0`，故“无孔洞”场景不可外推。证据：`logs/yolo_v4_review_20261206/v4_eval_report.md`。
- 剪刀扩量数据（离线）：新增 320 场景 / 2549 标签（4 类各 2 件、剪刀开合交替、覆盖高光/孔洞），准备出 v5 数据集 **train 1679 / val 120 / test 40**，冻结 test 的 120 个资产 SHA256 校验通过、未重新划分。1 帧因实例轮廓退化被隔离（ep3087）。训练配置：`config/train_yolo_seg_4cls_contour_v5.yaml`；证据：`data/seg_yolo_4cls_contour_v5/data.yaml`。
- 放置稳定性：原“hemostat 释放后滚动”经时序诊断确认**不是释放后滚动**——释放本身只移动 0.2–1.2mm，真正的偏差在搬运阶段（器械中心相对末端漂移 20–90mm）。根因有三：①关节插值步数不足，末端长期落后 IK 目标；②搬运姿态分支与原补偿偏置不一致；③张开的手指与器械持续接触，回撤时把器械拖走/打飞。对应修复后 hemostat 20/20。同日 r2 又处理了最后 2 例放置失败：①松爪后器械仍带残余旋转/滑动时，按需延长静置（scalpel seed15 在 2s 后仍 57.8mm/s，延长后静止）；②指尖仍与器械接触时，先沿远离器械中心方向水平剥离 1–3cm，再补一段垂直抬离（forceps seed19 的环状结构挂住指面）。两者都不改最终判据，回归后放置提升到 **59/60**，仅剩 forceps seed14 抓取滑移。
- **进行中（AutoDL RTX 4090）**：v5 正式训练已启动（3 seeds × 200 epochs，train 1679 / val 120 / 冻结 test 40），训练结束后自动排队 v4 消融（100 epochs 全交叉 + 200 epochs 的 yolov8n）。启动命令：
  `python scripts/sim/train_yolo_seg.py --config config/train_yolo_seg_4cls_contour_v5.yaml`
  完成后用 `eval_yolo_seg.py --split-manifest` 做冻结 test 评测。

## 3. 当前结论：距离整体目标还差什么

**当前不能宣称“四类器械已经高成功率”，也不能把离线合成指标当作真机能力。** 三类默认仿真与 geometry-rule 均为 59/60，forceps seed14 尚未修复；安全全开为 57/60 且含一项 hemostat 回退，BC 最终复测为 60/60；手术剪仍为 staged。四类抓取权重已完成，YOLO v4 冻结 test AP50 已提升到 0.729840–0.757753，但剪刀启用所需的质量评审与四类仿真闭环仍未完成。当前仿真默认仍保留颜色路径用于旧基线对照，真机默认网络仍是旧三类权重。

| 缺口 | 当前事实 | 距离目标还差 |
|---|---|---|
| 四类仿真高成功率 | 三类 perception 59/60；forceps seed14 仍滑移；剪刀未启用 | 修复残留、训练并验收剪刀、四类同口径回归 |
| 新实例分割 | YOLOv8-seg、BGRD、独立实例标注、AP/混淆矩阵与分层评估已接入；v4 扩量到 1360 训练帧并使用 YOLOv8s-seg，三 seed 冻结 test AP50 为 0.729840–0.757753，剪刀提升到 0.617045–0.695032 但仍最弱 | 完成剪刀启用评审与四类仿真闭环、继续补真实数据与真实微调 |
| 6D 位姿 | 能消费外部 `pose`，但没有产生真实 6D 位姿的估计器 | CAD/网格、FoundationPose 或 CNOS+ICP、对称消歧和精度评估 |
| 腕部闭环 | 有手眼数学、变换和阈值修正接口 | 真实相机 provider、eye-in-hand 现场数据和闭环对照实验 |
| 安全与力控 | 桌面/仿真非目标 AABB 已接入；安全全开 60 例为 57/60，含 forceps seed1/14 与 hemostat seed6，默认安全仍关闭 | 处理残留和回退并复测、真机非目标障碍输入、夹爪开度/力阈值现场标定 |
| 语音闭环 | 本地模型和预录音频验收完成，含冲突二次确认、命令准确率、延迟和人为噪声 | 真实麦克风/说话人/现场噪声，以及命令到放置的端到端验收 |
| 真机与论文 | 没有本轮四类真机实验矩阵 | 标定复验、每类 20–30 次、消融、置信区间、论文图表与正文 |
| 真 VLA | 当前不是 VLA | 遥操作示教、动作数据、模型适配、训练与独立测试 |

## 4. P0–P7 详细完成/未完成清单

### P0 立项与数据规范

已完成：
- 四器械注册表和剪刀 staged 条目；真实/仿真数据 schema v2；采集覆盖矩阵、标注原则、划分原则和复现命令初版。
- 已固定“四类达标前不新增牙科/根管工具”“不锈钢颜色只作辅助”“仿真/合成/真机结果分开报告”。

未完成：
- 每件实物的长、宽、厚、质量、最小可靠夹持直径；夹爪真实最小/最大开度和夹持力。
- 真实手术布材质/纹理/色号照片；两台随臂相机与 J6 的实际对应关系。
- 论文主贡献尚未最终冻结：反光器械实例分割与 6D、位姿不确定性驱动的多视角微调、语言条件真实器械抓取基准，需确定主线与组合关系。
- **位姿命中指标口径需统一**：早期清单出现过 5 mm/5°，后文及当前数据规范采用 5 cm/5°；论文冻结前必须明确，不能混用。

### P1 仿真与安全

已完成：
- 亮青蓝手术布、剪刀近似几何与抓取段、仿真相机隔离、逐 link 碰撞预检；默认三类 perception 与 geometry-rule 均为 59/60，BC 最终复测为 60/60。
- 双侧真实接触才允许力目标提前停止，配合 2 cm 无滑移探针后的双侧力复核；安全模式电机目标同步修复 forceps seed8/17，且默认/规则/BC 不继承该同步。

未完成：
- `forceps seed14 FAIL_SLIP` 尚未修复，默认和规则均为 59/60；已尝试接触重定位、闭环高度保持、横向居中、预张爪、姿态与多种净空点策略，没有可同时保持默认和安全判据的通用修复。
- `SAFETY_ENABLE=1` 全量回归为 57/60：forceps seed1 当前为 80.2 N 异常接触力停机，seed14 当前为 168.4 N F/T 停机；hemostat seed6 从 repair1 的成功变为 F/T 安全停机。不得通过关闭安全、提高力上限或改写标签掩盖。
- 安全 hemostat 力控扩展实验虽修复 seed6，但造成 seed13/14 两项新回退，已完整回退；实验结果不能计入当前能力。geometry-rule 最终无 OK→FAIL 回退，默认 perception 与 repair1 逐 seed 一致；BC 最终复测证据为 `logs/bc60_final_bc_grasp_20261206.json`。
- 剪刀近似几何不是实测 CAD；剪刀开/合姿态、碰撞和四类抓取回归未验收。
- 真机路径目前只有桌面工作面检查；真实非目标器械/点云障碍尚未转换成 `obstacle_aabbs` 输入，不能把仿真碰撞结果外推到真机。

### P2 新感知训练系统

已完成：
- 现有 `SegNet` 保留旧三类复现能力；新基线使用真实 YOLOv8-seg，不再把语义分割多类别支持冒充实例分割。
- 独立 `instance_mask` 和实例记录支持同类多实例及接触粘连；评估包含逐类 mask AP50/AP50:95、101 点插值、背景 FP/FN 混淆矩阵与反光/深度空洞分层。
- 四通道 BGRD、米制深度/有效位/相机坐标法向存储、固定注册表 ID 到 YOLO 0 基类别的映射均已实现并有测试。
- 正式实例合成数据 v1 为 480 帧/3200 实例，正式抓取数据 v1 为 600 场景/38,286 标签；按 session 隔离并冻结测试 SHA256，连续帧不能跨 train/validation/test。
- YAML/JSON、CLI 优先级、多 seed、实际 optimizer step、最小样本/batch、CUDA/CPU、AMP、GPU 自检、吞吐 benchmark 和模型卡均已接入。
- AutoDL RTX 4090 实例已创建并完成抓取 benchmark、四类抓取网络三 seed 训练及本地下载核验；YOLO v1–v4 三 seed 权重、模型卡、训练曲线和冻结 test 指标均已下载并完成 SHA256 与本地四通道前向核验。v2 每 seed 642 个实际 optimizer steps；v3 为 100 epochs、每 seed 1157 个实际 optimizer steps；v4 为 200 epochs、每 seed 4310 个实际 optimizer steps，均满足 100 步门禁。按 epochs×batches 得到的 2500/4500 是 micro-step 口径，梯度累积为 4，不能据此误判未训练。
- 四类抓取网络输出为独立 seed 权重，不覆盖旧三类活跃权重；每个权重已本地加载验证。

未完成：
- YOLO v1–v4 三 seed 权重、模型卡、results.csv、验证集和冻结 test 指标已全部下载核验，验证集 AP 与冻结 test AP 已分开报告；v4 虽显著提升（test AP50 0.729840–0.757753），仍未完成剪刀启用评审，不得只根据 validation AP 放行。
- 当前 480 帧/3200 实例是本轮正式合成 v1，不等于原规划的每类约 2000 帧扩展目标已全部完成，也不等于真实数据规模达标。
- 每类 200–500 帧真实标注数据、冻结真实测试集、真实反光/遮挡和跨场地泛化仍未完成。
- 深度补全、多视角融合和金属反光专项模型尚未形成独立消融；当前高光/孔洞分层只提供诊断维度。
- 抓取网络尚无真实成功/失败样本微调，离线热图命中不能替代仿真闭环或真机抓取成功率。
- 剪刀仍为 `enabled=false`，正式实例指标达标后仍需旧三类回退检查、启用评审和四类抓取矩阵。

### P3 6D 位姿

已完成：
- `GRASP_SOURCE=pose6d` 的输入契约、`T_camera_tool → T_world_tool` 数据约定、位姿协方差字段和拒识接口。
- CAD 文件存在性与网格加载前置校验、模板清单数据结构、离散对称方向表示，以及 ADD/离散对称 ADD-S 的合成数学评估入口和测试。

未完成：
- 四器械 CAD/STL 或经人工检查的多视角网格；当前程序化几何不足以支撑正式 6D 精度结论。
- CAD 渲染/模板实际生产、FoundationPose 或 CNOS + ICP 的真实模型集成与运行入口。
- 真实对称器械方向消歧和 180° 翻转实验；合成数学测试不等于真实位姿消歧已达标。
- 按平放/侧放/叠放、遮挡、反光分层的真实 ADD(-S) 和位姿命中率；没有 CAD/网格不得伪造正式 6D 权重或精度。
- 能直接给 `GRASP_SOURCE=pose6d` 提供真实估计结果的生产 provider；因此该源当前是接口能力，不是可用真机感知能力。

### P4 抓取与腕部微调

已完成：
- 沿注册表可抓段生成主/备候选、开度检查、协方差/倾斜拒识、合成手眼求解、像素到基座变换和阈值微调。
- 当前执行层明确限制长轴倾斜超过 30°、平移标准差超过 10 mm 或朝向标准差超过 10°的输入。

未完成：
- 任意 6D 姿态下的完整抓取执行；当前仍以近似平放器械为主。
- 真实 `WRIST_TARGET_PROVIDER`、同步图像/机械臂位姿采集和每套腕部相机独立的 eye-in-hand 标定。
- “超过阈值才修正”的真机 A/B、修正成功率、过修正/振荡与碰撞统计。
- 按工具质量、摩擦和夹爪真实开度标定扭矩 + 开度代理阈值；无 F/T 时不能宣称直接测得夹持力。
- 真实多工具障碍、安全和放置区碰撞检查；真实放置位姿及放置成功判定也需现场验收。

### P5 语音与系统集成

已完成：
- 可选本地 `faster-whisper` 接口、录音失败报告、文本优先/语音补充、目标冲突拒执行和输入窗口语音按钮；本地 small 模型已打包落盘。
- 工具别名已扩展到剪刀；干净预录音频覆盖四类和中英文别名、抓取/放置/复位/急停，共 23/23 命令通过，并记录字符准确率与逐条延迟。
- 冲突后的完整二次确认已用音频覆盖选择文本、选择语音、取消及无关回复；未明确选择或取消时均不执行。
- 20 dB 人为高斯噪声组 7/7 命令通过；测试不依赖麦克风，也不会在运行时自动下载模型。

未完成：
- 当前音频是神经 TTS，不是真实现场说话人；真实麦克风、口音、距离、环境噪声和端到端延迟仍需现场复测。
- 抓取、放置、复位、急停命令需要逐条做“语音/文本 → 感知 → 抓取 → 放置 → 日志”端到端验收；急停仍须以独立安全链为准，语音不能作为唯一急停手段。

### P6 真机实验与论文

尚未完成：
- 高台相机、桌面、基座和腕部手眼的现场复验；每套硬件变更后需重新标定。
- 四类器械各 20–30 次抓取/放置，记录成功、滑移、位姿误差、视觉/IK/安全/力控失败原因。
- 消融：颜色 vs 新分割、单目 vs 双目/多视角、无/有腕部微调、合成 vs 真实微调；每组使用一致种子/位姿或配对设计。
- Wilson 区间、失败矩阵、显著性/配对统计、可复现命令、论文图表和正文；仿真结果不得填入真机表格。

### P7 真 VLA

尚未开始：
- 遥操作/示教数据采集、动作与语言对齐、训练/验证/测试任务划分。
- OpenVLA/SmolVLA 等模型适配、微调、推理控制和与现有安全层的集成。
- 在数据和基线不足前不租 A100 80GB；当前语言解析和规则/BC 管线都不能称为 VLA。

## 5. 无需真机的下一步执行顺序

| 顺序 | 工作包 | 完成判据 | 外部依赖 |
|---|---|---|---|
| N1 | 训练入口与数据划分补强 | 最小样本量/batch 门禁；按场次分层划分；冻结测试集；统一配置和复现记录 | 无真机；正式数据需采集 |
| N2 | 真正的实例分割基线 | 选定 YOLOv8-seg 等模型，支持实例掩码、注册表 ID、实例级 AP/mAP 和混淆矩阵 | 可用本地 CPU 自检；正式训练建议 RTX 4090 |
| N3 | 四类正式合成数据与训练 | 数据覆盖矩阵达标，四类权重不覆盖旧文件，固定测试集达到门槛 | RTX 4090 实例已提供；继续扩量与真实数据仍需存储/标注 |
| N4 | 当前仿真缺口回归 | forceps seed14；安全 forceps seed1/14 与 hemostat seed6；修复后重跑对应 60 例和 CI | 无 |
| N5 | 剪刀启用评审 | 四类模型达标、旧三类无回退后，才将 `scissors.enabled=true` 并跑四类抓取矩阵 | 依赖 N2/N3 |
| N6 | 6D 前置工程 | CAD/模板接口、对称性数据结构和合成评估先准备；真实模型精度必须等 CAD/网格 | CAD/网格是正式验收前置条件 |
| N7 | ASR 与命令离线验收 | 用预录音频覆盖四类别名和抓取/放置/复位/急停，报告识别与融合错误 | 可用预录音频；真实麦克风后复测 |

N4 中的 forceps/安全/rule/BC 可与 N1–N3 并行，但任何改变默认抓取行为的修复都必须重新跑 CI 与对应 60 例回归。forceps seed14 已尝试接触重定位、闭环高度保持、横向居中和多种净空点策略，均未同时满足力闭合与严格 15° 姿态判据，实验改动已全部回退；不得按 seed 特判或放宽验收。N5 不得因为“四通道权重能保存”就提前执行。

## 6. 讨论时需要冻结的决策

1. 论文主贡献选哪一条主线，哪些作为辅助消融；目标会议/期刊和实验规模是否匹配。
2. 位姿命中阈值最终采用 **5 mm/5°** 还是 **5 cm/5°**，并同步数据规范与评估代码。
3. 新实例分割首选模型、是否使用 RGB-D 四通道、实例粘连是否在第一阶段纳入硬指标。
4. 四类“高成功率”的仿真启用门槛和真机验收门槛分别是什么；不能只写一个总成功率。
5. 正式合成数据规模、真实标注预算、AutoDL 账号/计费与实例使用方式。
6. CAD/STL 能否由老师或工具厂商提供；若不能，是否接受多视角重建作为独立研究风险。

## 7. 版本与计算资源待办

- 本地提交 `7e43fde feat: 完善四器械离线感知与安全抓取链路` 已创建；此前 HTTPS 推送连接被重置，SSH 无可用权限，**推送仍待完成**。
- 本文档此次补充属于后续修订，是否已提交以 `git status` 为准。
- 已按授权创建 AutoDL 西北 B 区实例 `73914f9bf9-cdc40313`：RTX 4090 24GB、16 核 CPU、90GB 内存、30GB 系统盘 + 50GB 免费数据盘，PyTorch 2.5.1 / CUDA 12.4，按量 ¥2.08/小时；登录后余额记录为 ¥165.48。
- 已设置自动关机作为预算兜底；v2 产物下载核验后的可见余额为 ¥162.75。v3 完成后因正常开机时无空闲 GPU，仅以页面 ¥0.10/小时的无卡模式下载产物，SHA256 核验完成后立即关机；页面确认实例“已关机”、无运行中任务，可见余额 **¥157.59**。v4 训练前开机时余额 **¥157.58**，训练与评估完成后下载 139 MB 产物并核对 SHA256，随后关机；本次两次扣费共 ¥3.62（13:59 扣 ¥1.70、14:55 扣 ¥1.92），当前余额 **¥153.96**。实际费用仍以 AutoDL 账单为准；未操作无关实例，未绕过登录、实名、验证码或支付流程。
- 抓取网络已有实测吞吐，不能再写“GPU 未测”；后续耗时只能按相同模型/数据/环境的历史日志换算，不把本机 CPU 速度冒充 GPU 时间，也不提供未实测的固定总时长。
- 资源顺序保持：实例分割/抓取网络使用 RTX 4090 24GB；有 CAD 后再考虑 A100 40GB 做 6D；没有示教数据不租 A100 80GB、不做 VLA 训练。

## 8. 待硬件/数据，不在本轮伪造完成

1. 四器械实物尺寸、质量、最小可夹直径与夹爪真实开度/夹持力。
2. 四器械 CAD/STL 或经人工检查的多视角网格；高反光不锈钢的多视角重建需单独评估。
3. 每类真实 RGB-D/掩码/6D 位姿数据；冻结测试集按采集场次隔离。
4. 高台相机复标、腕部 eye-in-hand 标定、基座/桌面复核。
5. 每类真机 20–30 次闭环、失败分类、置信区间与消融。
6. P7 真 VLA 所需遥操作示教与 GPU 训练。

## 9. 明确不做

- 四类器械达标前新增牙科/根管工具。
- 把一轮冒烟训练称为可用权重，或把仿真成功率写成真机成功率。
- 继续依赖颜色阈值作为不锈钢器械的主感知路径。
