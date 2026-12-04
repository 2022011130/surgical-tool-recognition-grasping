# 通宵作战记录 · 2026-12-04

> 用户不在实验室，无法物理操作。授权自主推进，目标：明天导师检查前，把**识别状态**和**抓取流程就绪度**做扎实。
> 本文档随工作进展实时追加（每阶段一节，带时间戳）。

## 0. 起点状态（交接时，2026-12-04）

### 0.1 硬件 / 不可逾越的边界
- **002B 总线双控制器反馈 ID 冲突仍持续**：`can_scan` 连续 3 次 `jump=99.481°(J4)`，关节在两组间交替。
  根因是物理问题（第二台节点在同一 CAN 线广播），**软件无法隔离**，且命令帧 ID 不带设备地址 →
  任何运动指令会同时下达到两台臂 → **有碰撞风险**。
- 决策：**真实臂运动/抓取保持暂停（fail-closed）**，不冒险损坏机械臂。等用户回到实验室物理隔离
  002B 总线上的第二节点后，才能恢复真机抓取。
- 目标臂 002B 当前在**工作位**（主视相机可见，伸在绿色本子上方），未回零。
- 另一台臂 0041 在独立总线上，反馈干净，**全程不驱动**。

### 0.2 已完成（本会话早些时候）
- 修复相机偏绿：D435 自动白平衡在当前灯光下残留绿色通道偏高（白区 G 比 R/B 高 ~10）。
  在 `core/camera.py` 增加 `estimate_color_gain` / `apply_color_gain`（white-patch + 亮度保持 + 限幅），
  集成到 `RealSenseSource`（感知）和 `monitor_app.CameraWorker`（显示），启动时估计一次、运行中固定
  （不闪烁、不破坏检测稳定性）。环境变量 `REAL_CAMERA_COLOR_CORRECT=0` 可关闭。
  实测主视白色桌面从发青回中性，绿色本子/金属器械颜色自然；腕部相机无白区时不校正（避免失真）。
- `py_compile` 全过。

### 0.3 待解决（今晚主攻）
1. **forceps（组织镊）0% 检出**：net 路径只出 <120px 碎片（被 `MIN_INSTANCE_PX` 过滤），
   open-vocab 也完全检不到。是导师检查的最大风险。
2. **scalpel open-vocab 有 1 帧 51mm 离群跳变**（疑似臂在视野内干扰）。
3. 抓取流程代码就绪度：总线一好就能跑，但要先在仿真里把流程跑通、把 IK 失败等隐患排掉。
4. 抓取力测量：无 F/T 传感器，用夹爪扭矩/开度，需确认记录链路完整。

## 1. 今晚目标与边界

**能做（纯软件 / 相机只读，安全）**：
- 相机实时抓帧（只读，不驱动臂）→ 建固定测试集
- 离线在真实帧上反复跑 net / open-vocab，评估并改进识别（重点 forceps）
- 仿真环境跑通完整抓取流程（demo_grasp 仿真模式）
- 审查 night_campaign / grasp_pipeline / IK 等代码，修 bug
- 全部进展写文档

**不能做（物理 / 安全）**：
- 不下发任何真机运动指令（总线污染未解除）
- 不尝试真机使能/回零/抓取
- 不驱动 0041 臂

## 2. 阶段计划

| 阶段 | 内容 | 产出 | 状态 |
|---|---|---|---|
| S1 | 抓固定测试集（主视相机，RGB+深度，含校正前后对比） | `real_data/dataset/2026-12-04/perception_testset/` | 进行中 |
| S2 | 写离线推理脚本，在测试集上跑 net + open-vocab 基线，量化三把器械检出率/稳定性 | 识别基线报告 | 待开始 |
| S3 | 攻 forceps 0% 检出：调阈值/ROI/预处理/fine_mask/query，逐一试错记录 | forceps 改进报告 + 最优参数 | 待开始 |
| S4 | 仿真跑通 demo_grasp 完整流程，复现并排查 IK 失败隐患 | 仿真流程报告 | 待开始 |
| S5 | 审查 night_campaign/grasp_pipeline 安全与恢复逻辑，修发现的 bug | 代码审查记录 | 待开始 |
| S6 | 汇总：导师检查用的识别状态报告 + 流程就绪清单 + 明早演示建议 | 本文档 + 状态摘要 | 待开始 |

---

（以下随工作进展追加）

## 3. S1 完成：固定测试集（2026-12-04 01:05 左右）

- 用主视相机 `263322070776` 抓了 **20 帧对齐后的 RGB+深度**，存到
  `real_data/dataset/2026-12-04/perception_testset/`，每帧存 4 份：
  `rgb_raw.npy` / `rgb_corr.npy` / `depth.npy` / 可视化 `raw.png` + `corr.png`。
- 颜色校正增益 `gain_bgr=[0.982, 0.948, 1.079]`（压低 G、抬高 R，符合偏绿校正）。
- **重要发现**：这批测试集是**"臂在视野内遮挡器械"的困难场景**——主视画面里机械臂
  大臂横亘中间，绿色本子上的器械只露尖端。与历史 `check_2135`（干净视野、臂只露左下）
  完全不同。原因：臂当前在**工作位**未回零，而总线污染导致不能动臂回零。
- 因此本测试集评估的是"遮挡困难场景"，不能代表回零后的干净视野；需结合历史干净帧对比。

## 4. S2 进行中：识别基线评估

- 新增可复用脚本 [scripts/real/perception_eval_offline.py](../../scripts/real/perception_eval_offline.py)：
  在固定帧上跑 net / open-vocab，量化检出率/置信度/位置稳定性，支持 raw/corr 对比。
- **net 路径全 0% 根因已定位（非 bug）**：`core/perception.py` 中 `MIN_CONF=0.80`，
  而 seg_net 在真实帧上的前景平均置信度只有 **0.66**（合成域训练 → 真实域差距），
  全部被 `FAIL_VISION_LOWCONF` 过滤。这是已知的：真机主力是 open-vocab，不应为 net
  调低阈值（会引入误检、破坏稳定性）。
- 全部 4 组（net_raw / net_corr / ov_raw / ov_corr）后台评估中。
- **历史证据 `check_2135`**：干净视野下 forceps 曾检出 score=0.59，hemostat/scalpel
  也检出 → 证明算法在干净视野就绪，当前 0% 主因是臂遮挡，不是算法失效。

## 5. S5 进行中：代码审查（抓取流程就绪度）

- `core/grasp_pipeline.run()`：IK 容错健壮——趋近/高位/中位/低位每段 IK 无解都有
  降级回退（沿用上一可行关节），不会崩溃；趋近无解才 early_fail。
- `scripts/real/night_campaign.py` 主循环：安全检查（err / 总线跳变>5° / 运动中）
  每轮前置；home 失败 → recover_arm 重试 → 仍失败 halt；halt 时跳过收尾 home（避免
  向污染总线下发运动）。逻辑收敛安全，与上一轮修复一致。
- **记下的优化点（待办）**：forceps 的预检依次试 `["net","open-vocab"]`，但 net 在
  真实帧永远因 conf 不足失败，每轮白白跑一次 net 推理。可优化为 forceps 直接走
  open-vocab（或 net 失败后缓存结论）。

## 6. S3 重大发现：forceps 识别失败的根因（可修复）

用 4 张历史**干净视野**帧（`check_2135` / `precheck_2150` / `precheck_net_2150` /
`rate_t025`，臂不遮挡、颜色正常）做 open-vocab(gdino) 评估，脚本
[scripts/real/perception_eval_clean.py](../../scripts/real/perception_eval_clean.py)。
设 `OPEN_VOCAB_MIN_SCORE=0.05` 拿原始最高分，自行按多阈值统计。结果（4 帧，@0.35 检出率）：

| 配置 | scalpel | hemostat | forceps |
|------|---------|----------|---------|
| base（ALL_CLASSES=1 组合，fine=metal） | 25% (不稳) | **100%** (0.45-0.62) | **0%** (0.17/0.09/0/0) |
| wide_roi（ROI 放宽到 0,80,640,320） | 25% | 75% | 25% (frame3=0.41) |
| box_mask（fine=box） | 25% | 100% | 0% |
| no_allc（ALL_CLASSES=0，组合 query） | 0% | 100% | 0% |
| **单类 query="forceps"** | 0% | 0% | **100% (0.59-0.64)** |

**根因**：`OPEN_VOCAB_ALL_CLASSES=1` 时，gdino 忽略传入 query，一次送入三器械区分性
描述做多目标同框检测；在此模式下 gdino-tiny 对 **forceps 召回极低**（分数 0.09-0.17，
远低于阈值 0.35）。而**单类 query="forceps" 专注检测时，4 帧全部检出，均分 0.60**——
与 `check_2135` 历史 forceps=0.59 一致（那次就是单类模式）。

→ 真机当前配置 `OPEN_VOCAB_ALL_CLASSES=1` 是 forceps 一直 0% 的直接原因，**纯软件可修**。

**拟修复方案**：感知对三把器械**逐类单 query 检测**（scalpel / hemostat / forceps
各跑一次单类，合并结果），替代一次组合。代价是推理 ×3（识别慢约 3 倍），但三把召回
都拉满。需先补测 scalpel / hemostat 单类 query 也稳定，再落到 `perception.py`。

附带发现：这批历史帧颜色正常（估出增益 ≈[1,1,1]），说明偏绿是**当前相机临时状态**；
颜色校正在当前偏绿相机上已量化生效（hemostat 0%→20%），不影响历史基准。

### 6.1 决定性验证：逐类单 query，三把全部 100% 检出

补测单类 query（`ALL_CLASSES=0`，fine=metal，ROI=280,110,570,310），4 张干净帧：

| 器械 | 单类 raw 分数 | @0.35 | 组合模式@0.35 |
|------|--------------|-------|---------------|
| scalpel | [0.558, 0.437, 0.451, 0.433] | **4/4** (mean 0.470) | 25% (不稳) |
| hemostat | [0.502, 0.487, 0.486, 0.442] | **4/4** (mean 0.479) | 100% |
| forceps | [0.638, 0.587, 0.587, 0.589] | **4/4** (mean 0.600) | 0% |

→ **逐类单 query 是全面提升**：scalpel 25%→100%、forceps 0%→100%、hemostat 保持 100%。
代价仅为推理 ×3（识别非瓶颈）。

### 6.2 修复已落地

[core/perception.py](../../core/perception.py)
open-vocab 路径已加 `OPEN_VOCAB_PER_CLASS`（**默认 "1" 开启**）：对
scalpel/hemostat/forceps 逐类单 query 检测、合并结果（临时把 `OPEN_VOCAB_ALL_CLASSES`
置 0，调用完恢复）。真机自动生效；`OPEN_VOCAB_PER_CLASS=0` 可恢复原组合行为。
`py_compile` 通过（rc=0）。

**当前局限**：臂在工作位遮挡，forceps 物理不可见，只能验证检测层（已验证三把 100%）。
完整位姿链路（depth 反投影 → 抓取点）需等真机回零、干净视野 + 真实 depth 后实测确认。

### 6.3 端到端集成验证（不崩 + 召回提升）

在遮挡测试集（真实 depth + 主视相机外参 `config/calibration.json`）上跑
`perception.detect_tools(source="open-vocab")`，对比 per_class 开/关（前 5 帧）：

- `per_class=1`（新，默认开）：**全程无异常**；frame4 检出 scalpel score=0.38 且带 `pos`
  → 外参加载、depth 反投影、`_z_gate`、位姿估计全链路走通。forceps/hemostat 因臂
  物理遮挡未返回（属正确行为，非 bug）。
- `per_class=0`（原组合）：前 5 帧三把全部未检出。

→ 即使在困难遮挡场景，逐类单 query 也比组合模式召回更高，且真机链路集成无回归。
forceps 端到端实测（检测→位姿→抓取点）留待真机回零、干净视野后确认。

## 7. 导师检查摘要（明早演示前状态）

### 7.1 已就绪 / 已修复（软件侧）

- **识别（干净视野）三把 100% 检出**：通过逐类单 query 检测（`OPEN_VOCAB_PER_CLASS`，
  已默认开启）修复了 forceps 长期 0% 的问题。4 张历史干净帧上
  scalpel / hemostat / forceps 全部 4/4 检出（均分 0.47 / 0.48 / 0.60）。
  根因：`OPEN_VOCAB_ALL_CLASSES=1` 组合模式下 gdino-tiny 对 forceps 多目标同框
  召回极低；单类专注 query 则恢复正常。详见 §6。
- **相机偏绿修复**：软件白补丁通道增益（`core/camera.py`），主视白色桌面恢复中性；
  量化收益——遮挡测试集 hemostat 检出 **0% → 20%**。腕相机无白区时不校正（避免偏色）。
  开关 `REAL_CAMERA_COLOR_CORRECT`（默认 1）。
- **抓取力测量链路就绪**：无 F/T 传感器，真机用夹爪扭矩反馈（`torque_nm`）+ 开度
  （排除空夹到底）+ 稳定保持时间（排除碰撞尖峰）判定力闭合（`force_closure_real`，
  `demo_grasp.py:994`），阈值 `PIPER_TOUCH_TORQUE_NM` 可调，`night_campaign` 自适应
  调节；日志记录 `torque_peak` / `grip_open_final`。
- **抓取流程代码就绪**（审查通过）：`grasp_pipeline.run()` IK 每段无解有降级回退不崩；
  `night_campaign` 安全检查每轮前置、home 失败 recover 重试、halt 时跳过收尾 home
  （避免向污染总线下发运动指令）。
- **端到端集成无回归**：真实 depth + 主视外参上跑 `perception.detect_tools`，
  per_class 链路不崩、位姿走通（§6.3）。

### 7.2 当前阻塞（需物理操作，软件无法解决）

- **002B CAN 总线第二节点冲突**：目标臂 `002B004A4648570220393831:0`（1/3 臂）与
  另一台臂共享反馈 ID 0x2A1–0x2A8，`can_scan` 持续显示 `joint_jump ≈ 99°`（两臂位姿
  交替）。命令 ID 也共享 → 任何运动指令会到达两台臂 → 碰撞风险。
  **已 fail-closed 停发所有运动指令**，真机回零/抓取暂停，臂当前在工作位（遮挡主视）。
  需到实验室物理隔离第二节点后才能恢复。详见 §2。

### 7.3 仿真流程验证（2026-12-04 ~02:30 完成）

**结论：grasp_pipeline 执行层（趋近/下降/闭合/力检验/抬起/验收）完全就绪，端到端跑通。**

- **用仿真真值位姿（`GRASP_SOURCE=geometry-rule`）跑 GUI 自动抓取 hemostat → 成功：**
  趋近 → 下降分段对中（对中误差 2.4→0.35mm，闭合方向与工具长轴夹角 90°、垂直偏差 0°）
  → 夹爪闭合（开度规划 28→22→17→11mm，力闭合检测：左 12.6N / 右 19.4N ✅）
  → 抬起（无打滑，纯物理抓取成立，净抬升 102mm ≥100mm）
  → **验收 `PURE_PHYSICAL` 成功**（力闭合=True，打滑=False，最终滑移 0.41mm）。
  → 证明 grasp_pipeline 的 IK 容错、分段下降、夹爪开度规划、力闭合判定、物理抓取检验全部正常。

- **仿真视觉环境问题（不影响真机，不影响流程代码）：** 当前 PyBullet 版本（build Oct 21 2025）
  下，`ER_TINY_RENDERER` 把 urdf 材质颜色渲染成灰色（已加 `SIM_CAM_RENDERER=hw` 开关切硬件渲染
  修复颜色）；但更根本的是 **urdf 工具的视觉体在相机图像中不可见**（桌面、机械臂可见，唯独
  工具缺失）—— `createVisualShape(rgbaColor)` 直接指定颜色的物体能渲染，urdf 材质视觉体不显示。
  这是 PyBullet 版本回归，导致仿真相机识别不到工具。真机走真实相机，不受影响。
  修复方向：降级 PyBullet 版本，或加载 urdf 后用 `p.changeVisualShape` 重新指定 rgba 颜色。

- 无头 `p.DIRECT`：无渲染后端，相机拿不到图像 → 识别不到工具（渲染配置问题，非流程 bug）。

## 8. 总线隔离后启动手册（到实验室后按此执行）

### 8.1 物理隔离（必须先做，软件替代不了）

- 在 002B CAN 总线上，**拔掉或断电第二台机械臂的 CAN 节点**（反馈 ID 0x2A1–0x2A8
  的冲突源，不是目标臂）。
- 目标臂（1/3 臂，`002B004A4648570220393831:0`）保持连接。
- **绝不要驱动** `0041001B4648571220363032`（2/4 臂，独立干净总线）。

### 8.2 只读验证总线干净（`can_scan` 安全）

```bat
set PIPER_CAN_CHANNEL=002B004A4648570220393831:0
python real_data/diagnostics/2026-12-03_post_failure/can_scan.py
```
通过条件：目标通道单独在线、`err=0x0`、`joint_jump < 1°`、`motion=0`。
若仍有跳变，**不要继续**，重新检查物理隔离。

### 8.3 回零

```bat
set PIPER_HOME_YES=1
set PIPER_CAN_CHANNEL=002B004A4648570220393831:0
python scripts/real/piper_home.py
```
回零后主视相机应为干净视野（臂移出 FOV）。抓一帧确认三把器械可见、forceps 检出
（`OPEN_VOCAB_PER_CLASS=1` 默认开）。

### 8.4 启动识别 + 抓取（导师演示）

真机关键环境变量：
```
PYTHONUNBUFFERED=1  REAL_GRASP_ENABLE=1  ROBOT_MODEL=piper  ARM_BACKEND=real
SAFETY_ENABLE=1  REAL_CAMERA=1  REAL_CAMERA_SERIAL=263322070776
PIPER_CAN_CHANNEL=002B004A4648570220393831:0
SEG_SOURCE=open-vocab  OPEN_VOCAB_BACKEND=gdino  OPEN_VOCAB_MIN_SCORE=0.35
OPEN_VOCAB_PIXEL_ROI=280,110,570,310  OPEN_VOCAB_FINE_MASK=metal
OPEN_VOCAB_ALL_CLASSES=1  OPEN_VOCAB_PER_CLASS=0
PERCEPTION_QUERY=scalpel.hemostat.forceps  REAL_CAMERA_COLOR_CORRECT=1
# 注意：OPEN_VOCAB_PER_CLASS 必须=0（逐类会张冠李戴，见 §10.2）。
# forceps（组织镊）走 net 分割网络：TARGET_TOOL=forceps 时设 SEG_SOURCE=net
# （demo_grasp 真机已内置 forceps net 补检；night_campaign 自动 forceps→net）。
```
- 先 `python scripts/real/monitor_app.py` 看三相机画面 + 实时识别（确认 forceps 检出）。
- 再 `python scripts/real/night_campaign.py` 跑通宵抓取，或 `demo_grasp.py` 单步演示。

### 8.5 回退 / 调参

- forceps 仍不稳定：`OPEN_VOCAB_PER_CLASS=1` 已是逐类检测（当前最优）；可降
  `OPEN_VOCAB_MIN_SCORE` 到 0.25 提召回（可能增误检，需观察）。
- 颜色又偏绿：`REAL_CAMERA_COLOR_CORRECT=1` 默认开；确认主视画面有白色区域
  （白补丁增益依赖白区）。
- 抓取打滑：`night_campaign` 会自动降 `PIPER_TOUCH_TORQUE_NM` 与 `pad_clearance`。

## 9. 深夜收尾（2026-12-04 ~02:40）

### 9.1 本轮新增进展
- **S4 仿真抓取流程端到端跑通**：用 `GRASP_SOURCE=geometry-rule`（仿真真值位姿，绕过当前
  PyBullet 版本的 urdf 视觉渲染回归）跑 GUI 自动抓取 hemostat，完整执行 趋近→下降分段对中
  →夹爪闭合→力闭合检验→抬起→验收，结果 `PURE_PHYSICAL` 成功（力闭合=True，无打滑，最终滑移
  0.41mm）。证明 `grasp_pipeline` 执行层软件就绪（详见 §7.3）。
- **night_campaign 优化**：forceps 预检/抓取弃用必败的 net 路径（真机 net 置信度恒<0.80，
  被 `MIN_CONF` 过滤），直接走 open-vocab，每轮省一次推理。`perception_precheck` / `run_grasp`
  的默认 source 也统一为 open-vocab。`py_compile` 通过。
- **所有改动编译通过**：`core/perception.py`、`demo_grasp.py`、`core/camera.py`、
  `scripts/real/night_campaign.py`、`scripts/real/perception_eval_clean.py`、
  `scripts/real/perception_eval_offline.py` 全部 `py_compile rc=0`。

### 9.2 给导师的明早状态摘要
**识别侧（软件就绪，等真机干净视野验证）：**
- 干净 FOV 下三把器械（手术刀/止血钳/组织镊）逐类单 query 检出率 **100%（4/4 帧）**，
  forceps 从 0% 修复到均分 0.60。根因 = `OPEN_VOCAB_ALL_CLASSES=1` 组合 prompt 对 forceps
  近零召回；修复 = `OPEN_VOCAB_PER_CLASS=1` 逐类检测（默认已开）。
- 相机偏绿已修复（`REAL_CAMERA_COLOR_CORRECT=1`，白补丁色度增益，不依赖灰色世界）。
- 真机深度+外参+反投影+`_z_gate`+位姿管线端到端不崩，scalpel 能输出带 pos 的检测。

**抓取侧（软件就绪，等总线隔离）：**
- grasp_pipeline 执行层仿真端到端跑通（见上）；IK 每段容错、安全预检、回零失败重试/停机
  逻辑均已审查。
- 力测量链路完整：`RealBackend.grip_feedback` → 驱动 `PiperState` 扭矩/开度 → `force_closure_real`
  阈值判定，night_campaign 自适应调 `PIPER_TOUCH_TORQUE_NM`。
- **唯一阻塞**：002B CAN 总线双控制器 ID 冲突（两台臂共享反馈/命令 ID）→ 任何运动指令会
  到达两台臂 → 碰撞风险。已 fail-closed 停发所有运动。需到实验室物理隔离第二节点后，按 §8
  手册执行 can_scan 验证 → 回零 → 确认 forceps 检出 → 抓取演示。

### 9.3 明早待办（按顺序）
1. 物理隔离 002B 总线上的第二台臂节点（§8.1）。
2. `can_scan` 只读验证：err=0、joint_jump<1°、motion=0（§8.2）。
3. `piper_home` 回零 → 主视为干净视野 → 抓一帧确认 forceps 检出（§8.3）。
4. `monitor_app.py` 实时看三相机+识别 → `night_campaign.py` 或 `demo_grasp.py` 演示（§8.4）。
5. 若 forceps 仍不稳：`OPEN_VOCAB_MIN_SCORE` 0.35→0.25 提召回（观察误检，§8.5）。

## 10. 上午真机验证（2026-12-04，用户拔插后）

### 10.1 总线冲突已解决 ✅
用户重新拔插第一/第三台后，`can_scan` 只读确认：
- `002B`：`joint jump = 0.000`（此前 99.48°）、`err=0x0`、电压 23V、夹爪反馈正常。
  双控制器反馈 ID 冲突消失，**物理隔离成功，可以恢复运动**。
- `0041`（2/4 臂，独立总线）：未驱动，err=0。
- 002B 当前关节 ≈ `[-5.3,-0.2,-0.3,-8.1,9.8,9.0]°`（接近零位）。

### 10.2 重要纠错：per_class 是错误方向（真机叠加图暴露）
对当前真机帧跑识别并**逐类叠加图核对位置**，发现昨晚的 `OPEN_VOCAB_PER_CLASS=1`
（逐类单 query）虽然检出率"100%"，但**类别张冠李戴**：
- `scalpel` 单 query → 标到**止血钳**（双指环那把）
- `forceps` 单 query → 标到**手术刀**（深色柄那把）
- `hemostat` 单 query → 0%
- 换多个 forceps prompt（forceps/surgical forceps/长描述）单 query 都标到止血钳；
  tweezers/metal tweezers 无检出。

根因：per_class 单 query 破坏了 gdino 的**类间区分**，每个 query 独立找"最像的"，
导致多类指向同一物体。昨晚只看了检出率/分数、没用叠加图验证位置，误判为"修复"。
**若按 per_class 直接抓，会抓错工具——已纠正。**

### 10.3 正确分工（真机叠加图 + 多帧统计验证）
| 工具 | 识别路径 | 检出率 | 分数 | 位置稳定性 | 叠加图类别 |
|---|---|---|---|---|---|
| 手术刀 scalpel | open-vocab 组合（ALL_CLASSES=1） | 100% | 0.50 | xy std<1mm | ✅ 深色柄手术刀 |
| 止血钳 hemostat | open-vocab 组合（ALL_CLASSES=1） | 100% | 0.35 | xy std<1.5mm | ✅ 双指环止血钳 |
| 组织镊 forceps | **net 分割网络**（SEG_SOURCE=net） | 100% | 0.84 | xy std<2mm | ✅ 细镊子（质心 y≈222） |

- **open-vocab 组合模式**（一次送三类区分性短语）让 gdino 内部做文本-区域对齐与
  类间区分 → scalpel/hemostat 类别正确、位置稳定。
- **forceps 是 gdino-tiny 的盲区**（组合 0%、单 query 错位），但 **net 分割网络对
  forceps 是最强检出**（像素最多 1291、conf 0.84、质心正确）。forceps 必须走 net。
- forceps net 检出带软标 `FAIL_LENGTH_ABNORMAL`（感知长 ~97-101mm 略短于期望 101mm，
  疑似尖端截断），抓取层按既有 T1 沿长轴补正处理，不阻塞检出。

### 10.4 代码改动（全部 py_compile 通过）
1. `core/perception.py`：
   - `OPEN_VOCAB_PER_CLASS` 默认 **1→0**（默认关闭逐类，改回 ALL_CLASSES=1 组合区分性，
     类别正确）；per_class=1 保留为对照实验路径并加"真机勿用"注释。
   - open-vocab 组合分支显式设 `OPEN_VOCAB_ALL_CLASSES=1`。
   - 新增 forceps 专用 conf 阈值 `PERCEPTION_FORCEPS_MIN_CONF`（默认 0.70），其余类仍
     用全局 MIN_CONF=0.80。forceps 细镊子是 net 最强检出（conf~0.84），不应被全局 0.80 误滤。
2. `scripts/real/night_campaign.py`：恢复 forceps→net（昨晚误改为 open-vocab）。
   `perception_precheck`/`run_grasp` 默认 forceps→net、其余→open-vocab。
3. `demo_grasp.py` `perceive_real_scene`：目标工具为 forceps 且 open-vocab 未检出时，
   用 net 补检 forceps 合并进 PERCEIVED。

### 10.5 证据文件
- 组合模式叠加图：`real_data/dataset/2026-12-04/morning_allcls/perception/perception_{scalpel,hemostat}.png`
- per_class 错位叠加图：`real_data/dataset/2026-12-04/morning_check/perception/perception_{scalpel,forceps}.png`
- net forceps 多帧：`real_data/dataset/2026-12-04/morning_net/perception/perception_forceps.json/.png`
- 当前真实画面：`real_data/dataset/2026-12-04/morning_check/perception/raw_frame.png`
  （视野干净、无偏绿，绿本子上三把工具清晰，左下臂未遮挡工具）

### 10.6 上真机抓取前仍需确认（安全）
- 首次运动前请现场确认**物理急停可用 + 全路径净空**。
- 注意：失败抓取会把工具推离工作区（历史：止血钳被推 5cm 致下一轮 IK 无解）。
  night_campaign 已带多高度 IK 兜底 + 连续失败上限。

## 11. 真机抓取尝试 + 运动自检 + 监控架构（2026-12-04 上午，用户在旁）

### 11.1 回零与识别均成功，但抓取未进入运动
- `piper_home` 两次回零均成功：六轴精确到 `[0,0,0,0,0,0]`，夹爪 37.1mm，CAN 正常关闭。
- demo_grasp 真机 `perceive_real_scene` 识别（run_20261204_103051.log）：
  - 外参链正确（camera→桌面世界→PiPER基座）、RealSense 正常（640x480 fx=605.4）。
  - 止血钳 pos=(0.300,-0.265,0.032) score=0.353 钳杆修正-24mm；手术刀 pos=(0.204,-0.278,0.024) score=0.503。**类别/位置均正确**。
- 踩过的坑（已定位，按序）：
  1. **AUTO_GRASP 漏设**：真机默认进入交互主循环等手动触发，不自动抓 → 臂不动、进程不退出。必须 `AUTO_GRASP=1`（frame_count>60 自动触发）。
  2. **ROI 默认值是仿真坐标**：demo_grasp 默认 `ROI_Y=(0.18,0.82)`（正），真机止血钳基座系 y=-0.266（负）→ 判"超出工作区"过滤。须设真机 `PERCEPTION_ROI_X=0.10,0.55 / ROI_Y=-0.50,0.10 / Z_RANGE=0.0,0.20`。
  3. **OPEN_VOCAB_MIN_SCORE=0.35 滤掉止血钳**：止血钳 gdino 分数 ~0.34（min 0.337），阈值 0.35 刚好滤掉；须用 **0.25**（与 night_perception 验证一致）。
  4. **趋近高度 IK 无解**：默认趋近 target z=0.320 超限位/姿态偏差；night_campaign 文档基线为 `SIM_APPROACH_HEIGHT=0.13`（绝对 EE z，对 hemostat 安全）。但本次设 0.13 后进程即因 CAN 占用退出，未验证生效（见 11.2）。
- 结论：**识别链路已通，抓取卡在趋近高度与 CAN 占用**，臂始终未做实际抓取运动（每次都在零位或识别阶段）。

### 11.2 当前阻塞：卡死进程占用 002B CAN 适配器（需物理拔插）
- 现象：`Found candle usb device 1d50:606f, but access denied` ×2；can_scan 的 `devices` 只剩 0041，**002B 未枚举到**；打开 002B 报 `Device not found`。
- 根因：**PID 8752 卡死的 demo_grasp 残留进程**（378MB，加载 torch/gdino）占着 002B CAN 适配器。
  `taskkill /F /T` 两次均报"no running instance"但 tasklist 仍列出——**进程卡在内核态 USB 调用，软件杀不掉**。
- 责任归属：此前用 StopCommand 停止后台 demo_grasp，只停了 PowerShell 包装、**python 子进程未真正退出**，卡死占住 CAN。属进程管理不当。
- 解决：**物理拔插 002B 的 USB-CAN 适配器**（拔下等 3 秒再插回），强制释放卡死进程并重新枚举。
- 运动自检因此受阻：`motion_selftest.py` 报"夹爪开度逐帧跳变 39.2mm"——实为 002B 被占后读到 0041 的夹爪反馈（0041 gripper jump=39.2mm）。**不是关节冲突复现，是总线被占。**

### 11.3 经验教训（写入启动流程）
- **停止真机程序必须 `taskkill /F /T /PID <pid>` 杀进程树**，不能只靠 StopCommand（它只停外层 shell，python 子进程可能卡死占 CAN）。
- 后台跑真机程序时输出用 `> file 2>&1` 重定向到日志（不要用 `| Select-Object -Last`，会缓冲到进程结束、无法实时监控）；完整输出读 `real_data/logs/run_*.log`（stdout 重定向可能不全）。
- 每次上真机前：先 `tasklist` 确认无残留 python 抓取进程，再开 CAN。

### 11.4 监控架构决策（解决"控制台与抓取抢 CAN"）
- **CAN 总线是独占资源**：`monitor_app.py`（Tk 控制台）用 PiperDriver 自己开 CAN；`demo_grasp` 抓取也开 CAN → **两者不能同时跑**，否则 monitor_app 连不上、其急停失效。用户的担心成立。
- 项目已有**无冲突架构**（本次启用）：
  - `demo_grasp` 持有 CAN 抓取，同时 `core/runtime_broadcast.py`（WebSocket 8765）推送**关节角/夹爪扭矩/相机帧/识别结果**；
  - `scripts/real/dashboard.py` 为**订阅端（不占 CAN）**，浏览器 `http://<本机IP>:8899/` 实时显示上述全部 + 安全状态；
  - **急停走文件 IPC**：`real_data/ESTOP` 文件标志，抓取运动循环每 50ms 检测到即软停（保持当前位置，不坠落）。`estop_button.py`（Tk 红按钮）或控制台急停都写此文件，不占 CAN，与抓取无冲突。
- 依赖：`websockets` 已 `pip install`（16.1.1）装好（此前 "[broadcast] websockets 未安装" 导致未启用）。
- 不采用 monitor_app 与抓取并跑（CAN 冲突）。监控用 dashboard（订阅）+ 文件急停。

### 11.5 新增脚本
- `scripts/real/motion_selftest.py`：拔插/重启后运动自检。六轴各 ±2° 小运动（复用 PiperDriver
  跟随/到位/超时/ESTOP 校验）+ 夹爪开合 + 无论成败回零，输出 `real_data/logs/motion_selftest.json`。
  用法：`PIPER_CAN_CHANNEL=002B... python scripts/real/motion_selftest.py`。
  **写入启动流程：每次上真机抓取前先跑它**（用户要求）。

### 11.6 待办（拔插 002B 后按序执行）
1. can_scan 确认 002B 恢复（devices 含 002B、joint/gripper jump≈0、err=0）。
2. 跑 `motion_selftest.py` 确认六轴 + 夹爪运动正常 + 回零。
3. 启动 dashboard 监控（订阅）+ estop_button（文件急停），用户桌面可见。
4. demo_grasp 真机 hemostat（AUTO_GRASP=1、阈值 0.25、真机 ROI、SIM_APPROACH_HEIGHT=0.13，
   broadcast 开启）后台抓取，dashboard 实时监控，失败自动回零。
5. 成功后跑 night_campaign 自动轮流三把。

> 注：以上 11.6 已被 §12 的"启动流程 v2"取代（改用单一页面 + 内置急停，不再单开 estop_button）。

---

## 12. 用户 6 项新要求（2026-12-04 上午，重启电脑前）

### 12.1 用户原话要求（逐条，不得遗漏）
1. **只启动页面**：现在"小程序和页面同时启动了"，只需要启动页面；页面本身要包含**能运行的急停按钮**。
2. **修页面**：Windows 系统，页面**看不到相机视角**、显示 **WebSocket 断开**，都要修好。
3. **进程纪律**：每次操作完机械臂，**一定要回正，或先杀死未完成进程（失败/有误进程）再回正**，保证打开 USB-CAN 不失败，不要总出现进程卡死。
4. **重算 IK**：重新计算 IK、减小误差，并把**刚刚没有完成的任务继续完成**。
5. **抓取策略（临时）**：可以**多尝试几次抓取**；**抓取失败直接回正**；**暂时不要二次定位/二次抓取**。项目最终需要二次抓取和定位，但现在先给导师演示"真机识别 + 真机抓取"，二次环节经常导致卡死，先关掉。
6. **提速**：现在 1°/s、2°/s 太慢；用户在旁观察并保证安全，允许**机械臂运动/抓取定位稍快一点**。
- 附加：所有操作与结论持续写入本文档；"我之前说的都写进去"。

### 12.2 根因诊断（本次实测定位）
**问题 2（页面无相机 + WebSocket 断开）根因：**
- `dashboard.py` 只是 **WebSocket 订阅端**（HTTP:8899），数据由 `demo_grasp` 内的
  `core/runtime_broadcast.py`（WS:8765）推送。**只开页面、没有抓取进程 → WS 必然断开、相机全黑**（截图即此现象）。
- 更关键：广播推送代码位于 demo_grasp **交互主循环**内（`demo_grasp.py` L2288-2307），
  且 IK 失败会**提前退出进程** → 进程一退，广播即断，页面永久黑屏。
- 页面 JS 用 `ws://location.hostname:8765/`，URL 构造正确（非 bug）。
- 结论：**页面必须依赖一个存活的"数据源进程"**；而"只开页面"的要求与"独立订阅端"架构冲突 → 需改为**单一入口进程**（见 12.3 P0-1）。

**问题 1（小程序+页面同时启动）根因：** 启动脚本/流程同时拉了
`estop_button.py`（独立 Tk 小程序，截图中的"急停 · EMERGENCY STOP"窗口）与 `dashboard.py`。
页面已内置急停按钮（写 `real_data/ESTOP` 文件，50ms 软停，不占 CAN），**无需再开小程序**。

**问题 3（进程卡死占 CAN）根因：** 之前用 StopCommand 停后台 demo_grasp 只停外层 shell，
python 子进程卡在内核态 USB 调用 → 占死 002B 适配器（`access denied` / `Device not found`），
`taskkill /F` 也杀不掉，最后只能物理拔插。**必须改为进程树强杀 + 超时 + finally 回零**。

**问题 4（IK 无解）根因：** `ik_solve_simple` 判定需同时满足 位置残差≤10mm 且 姿态偏差≤5°
（`demo_grasp.py` L790-791）。止血钳在 (0.30,-0.29) 时原朝向与 flip 均无解。已加"真机兜底"
（多高度 + pos_tol 放宽到 25mm + 翻转，选关节行程最小）于 `core/grasp_pipeline.py`，
**尚未离线验证**（验证脚本因 `Piper6DoF.arm_controllable_joints` 构造顺序报错，需修正）。

**问题 5（二次抓取卡死）根因：** demo_grasp 默认 `GRASP_RETRY_ON_DROP=0`（真机已关），
但 `night_campaign` 仍会走 alt 点/多轮；需显式关二次定位并确保失败回正。

**问题 6（太慢）根因：** `night_campaign` base_env 硬编码 `REAL_ARM_SPEED_DEG_S="1.0"`
（`night_campaign.py` L154）；demo_grasp 默认 5.0。需统一提到 6~8°/s（用户旁站监护）。

### 12.3 完整执行清单（重启电脑后按序执行；P0 必做）

**P0-1 单一入口 + 只开页面 + 内置急停**
- 新增 `scripts/real/start_demo.py`（单进程）：
  - 主线程：打开 CAN + 相机，启动 runtime_broadcast（WS 8765），在**独立线程**持续推送
    关节/夹爪/相机/识别（不依赖交互主循环，进程活着就一直推）；
  - 后台线程：HTTP 服务 8899 提供 dashboard 页面（复用现有 HTML，含急停/解除按钮）；
  - 启动后**只自动打开浏览器页面**，不弹 Tk 小程序、不弹 PyBullet GUI（DIRECT）；
  - 页面按钮：`/estop` `/estop_clear` → 写/清 `real_data/ESTOP`；另有"开始抓取"按钮（可选）。
- 验收：双击一个入口 → 只出现浏览器页面；页面相机有画面、关节有数据、WS 显示"已连接"。

**P0-2 修 WebSocket / 相机**
- 广播改为**独立线程**推送（不再依赖主循环），进程存活即持续推。
- dashboard JS 增加 **WS 自动重连**（1s/2s/4s 退避）+ 状态文案区分
  "等待数据源进程"/"已连接"，相机断流显示"无信号"而非全黑。
- 可选兜底：WS 未连接时 dashboard 自己开 RealSense 出图（标注"本地相机"），WS 一连上即切换并释放。
- 验收：仅开页面时相机有图（本地或提示明确）；抓取进程启动后 2s 内 WS 变"已连接"。

**P0-3 进程纪律（防卡死占 CAN）**
- 所有真机子进程走统一 runner：`subprocess.Popen` + 看门狗超时 → `taskkill /F /T /PID` → `piper_home` 回零 → 释放 CAN。
- 主程序 `try/finally`：无论正常/异常/超时，finally 里必回零 + `drv.close()`。
- 启动前自检：`tasklist` 有残留 python 抓取进程则先强杀；否则拒绝开 CAN 并提示。
- 验收：连续 3 次"启动-中止-重启"，每次 USB-CAN 都能一次打开成功。

**P0-4 IK 重算与降误差**
- 修正离线 IK 验证脚本（`Piper6DoF` 需先 `load()`/正确构造），在 DIRECT 下量化：
  原逻辑 vs 多高度+翻转+pos_tol 25mm 的成功率与位置/姿态残差。
- 按验证结果调优：若仍无解 → 沿工具长轴向基座方向微移 10~30mm 重试（不改变抓取语义）。
- 目标：3 把工具在各自最优高度下 IK 成功率 ≥90%，位置残差 ≤15mm、姿态 ≤5°。
- 验收：离线探针输出逐工具成功率报告；真机趋近不再报"无满足限位"。

**P0-5 抓取策略（演示版，关二次）**
- `GRASP_RETRY_ON_DROP=0`；**关闭 alt 点/二次定位/二次抓取**；`NIGHT_MAX_ATTEMPTS` 设多轮（如 6~10）仅指"独立重开一轮"，不做失败后原地二次找点。
- **任一失败 → 立即回零**（night_campaign `recover_arm` + demo_grasp finally 双保险）。
- 验收：故意失败一次，观察臂自动回零、页面显示失败原因、无卡死。

**P0-6 提速**
- `REAL_ARM_SPEED_DEG_S` 1.0 → **6.0**（用户旁站可再调 8）；下降段单独中等速度；
  `SIM_GRASP_STEPS` 适度减少以加快仿真步进（不影响真机）。
- 验收：单把完整抓取耗时明显下降，无超调/抖动/跟随误差报警。

**P1（演示后）**
- 三相机二次状态判断（主/侧/腕）恢复；
- 二次定位/二次抓取（失败重定位重抓）恢复；
- 抓取成功后的放置流程（如需要）。

### 12.4 启动流程 v2（重启后照此操作）
```
# 1) 只读确认总线（可选）
PIPER_CAN_CHANNEL=002B004A4648570220393831:0  python real_data/diagnostics/2026-12-03_post_failure/can_scan.py
# 2) 运动自检（拔插/重启后必做；失败即回零）
PIPER_CAN_CHANNEL=002B... SELFTEST_DELTA_DEG=4 python scripts/real/motion_selftest.py
# 3) 单一入口（只开页面 + 内置急停 + 相机 + 抓取）
PIPER_CAN_CHANNEL=002B... python scripts/real/start_demo.py
# → 浏览器自动打开 http://<本机IP>:8899/ ，页面内红色"急停"可用
```
禁止：单独 `estop_button.py`（页面已含急停）；`AUTO_GRASP` 导致的 PyBullet GUI。

### 12.5 已知风险与规避
- 相机被两个进程同时打开会失败 → 单一入口独占相机；监控只做订阅。
- 广播线程与 CAN 读取竞争 → 广播线程内 `driver.read()` 加锁/复用主循环最新快照，避免重复读。
- 提速后跟随误差可能触发保护 → 先 6°/s，观察 `joint jump`，异常降回 4°/s。
- 电脑重启会清掉卡死进程（PID 8752），这是本轮 CAN 恢复的前提。

## 13. 2026-12-04 复盘：桌面监控台 + 下降过深/撞桌保护

### 13.1 现场状态（重新拔插后只读复核）
- `002B004A4648570220393831:0`：六轴 `[0,0,0,0,0,0]`，CAN 控制模式、状态正常，
  夹爪 60.4mm，`joint_jump=0.000`、`gripper_jump=0.200`。
- `0041001B4648571220363032:0`：另一台臂，严禁下发指令。
- 无残留 Python 进程；两路旧后台命令均已 `process_lost` 结束。

### 13.2 桌面监控方案（弃用网页 dashboard）
- 抓取进程 `demo_grasp` 已通过 `core/runtime_broadcast`（WS 8765）推送
  关节/夹爪/相机 JPEG/识别结果。
- `scripts/real/monitor_app.py` 新增 `--follow-ws`（默认 `ws://127.0.0.1:8765/`）：
  不打开 CAN/RealSense，只订阅广播；`state` 显示关节，`camera` 解码 JPEG 显示在
  「相机 1」；断线 1s 重连，状态「等待抓取进程广播 / 已连接（跟随）」。
- 跟随模式禁用真机控制与急停发送（该进程无 CAN 句柄），急停以抓取进程窗口或
  物理断电为准。
- 新增 `launch/start_monitor_follow.bat`，双击即在桌面打开跟随监控台。
- 非抓取时仍可单独运行 `launch/start_monitor.bat`（独占 CAN+相机，全功能）。

### 13.3 下降过深/撞桌卡死：根因与修复
根因：
1. 真机垫底只用 `table+1.5mm` 余量，镜像垫片与实物有数 mm 偏差 → 实际压桌；
2. 下降途中执行 x/y 残差修正与闭环 z 高度对齐（抓取中微调），撞桌时仍在修正下探；
3. `RealBackend.snap_joints` 用 `verify=True`，每小步受阻会在原地反复下发目标 ~10s，
   表现为"J3 已经顶住桌面，程序还在往下压"。

修复（`core/grasp_pipeline.py`）：
- 真机垫底下限改为 `REAL_PAD_TABLE_CLEARANCE`（默认 4mm）；
- 真机跳过中途对中修正与闭环高度对齐，只在下降结束后做一次抓前判定；
  低位闭合高度 IK 用 `REAL_LOW_IK_POS_TOL_M`（默认 3mm），避免"目标合规但实际低 10mm"；
- 两段下降逐点守卫：连续 `REAL_DESCENT_STALL_STEPS`（6）步关节最大变化
  `< REAL_DESCENT_STALL_DEG`（0.02°）→ 抛「下降受阻」；垫底低于
  `桌面+4mm-1.5mm` → 抛「下降触底保护」；
- 抓前判定：对中偏差 > `REAL_PREGRASP_XY_TOL_M`（10mm）或夹爪闭合方向与工具长轴
  垂直偏差 > `REAL_PREGRASP_PERP_TOL_DEG`（20°）→ 放弃本次并回正。
修复（`core/backend.py`）：
- `RealBackend.snap_joints` 改 `verify=False`，由上层守卫判定受阻，不再原地顶桌。
失败处理：异常向上抛 → `demo_grasp` 退出 → `night_campaign.home_arm()` 回正
（既有流程，单轮脚本同样先回正再下一步）。

### 13.4 验证记录
- `py_compile`：`core/grasp_pipeline.py`、`core/backend.py`、`scripts/real/monitor_app.py` 通过。
- 监控台跟随联调（假广播 8766，不碰硬件）：
  `monitor_selftest.png` 中「相机 1」显示 `FAKE CAM 108`，真机状态 `已连接（跟随）`，
  证明 state + camera 两条通道均可显示；修正了相机帧误投到真机队列的问题。
- 单轮真机抓取（止血钳，`NIGHT_MAX_ATTEMPTS=1`）结果见 §13.5。

### 13.5 真机抓取过程记录（12:05–12:15）
1. **12:05 止血钳 NO_DETECT**：当前桌面实际摆放的是手术刀，止血钳仅 20~40% 帧被
   弱检出（低于 80% 门槛）→ 未运动，正常回正。感知单独复跑确认：
   手术刀 100% 检出（score≈0.50），止血钳 0~20%，镊子 0%。
2. **12:12 手术刀**：
   - 视觉 pos=(0.234,-0.272,0.019)、yaw=-89°、width≈10mm；
   - 趋近成功移动到末端 z=0.100m；
   - 随后夹爪由 40.1mm 张到 60.9mm 时，反馈出现 **21mm 单帧跳变**，被
     `PIPER_FEEDBACK_JUMP_MM=20` 误判为"总线冲突"→软停，未进入下降；
   - 回正脚本读取同样被 21.4mm 跳变拒绝（默认上限 10mm），两次 home 失败；
     放宽阈值到 40mm 后手动 `piper_home.py` 成功回零（含先抬 J2/J3 5°）。
   复核静止状态：`joint_jump=0.000 / gripper_jump=0.100`，说明不是真正的双机冲突，
   而是夹爪快速张开期间的反馈稀疏/离群帧。
3. 修复（本次新增）：
   - `core/piper_can.py`：夹爪反馈增加与关节一致的离群帧剔除
     （`PIPER_REJECT_JUMP_MM` 默认 15mm，连续 8 帧才接受）；
   - `core/piper_driver.py`：`PIPER_FEEDBACK_JUMP_MM` 默认 10→30mm；
   - `night_campaign.base_env`：`NIGHT_GRIP_JUMP_MM` 默认 20→35mm；
   - 速度硬上限 `MAX_SPEED_DEG_S` 5→8（可用 `PIPER_MAX_SPEED_DEG_S` 覆盖），
     否则上层 6°/s 会被静默钳回 5°/s。
4. 受阻/触底保护、抓前对齐判定本次尚未真正进入下降段，待下一次抓取验证。

### 13.6 12:18 第二次抓取：触底保护生效 + 暴露的问题
- 本次速度已到 8.0°/s（硬上限从 5 提到 8）。
- 视觉：手术刀 pos=(0.229,-0.303,0.019) yaw=-85°，止血钳同时可见。
- 趋近到 z=0.100m 后进入下降，第一段就触发新加的触底保护：
  `下降触底保护（high-mid）：垫底 0.0239m 低于 桌面+4mm 安全线` → 主动停止，
  **没有继续下探**，随后尝试回正。
- 暴露的两个问题：
  1) 该工作点实测桌面 z≈0.0244m，而视觉抓取点 z=0.019m（比桌面还低 5mm），
     说明深度/抓取点高度偏低；同时夹爪垫片高约 52mm，趋近高度 0.10m 时
     垫底已经贴到桌面 → 趋近高度必须 ≥0.16m，已把 `APPROACH_HEIGHTS` 与
     真机兜底高度改为 0.16/0.18/0.20/0.24。
  2) 触底保护中止后 `night_campaign` 两次回正均 rc=5 失败，机械臂停在低位，
     用户断电。回正失败原因待上电后单独复现（优先怀疑低位姿态回零路径蹭桌/
     跟随误差），不再在抓取流程里自动重复回正。
- 用户反馈「跟随广播的急停没用、抓取时看不到相机」：
  - 跟随模式急停改为写 `real_data/ESTOP` 标志，抓取进程 20Hz 轮询后软停
    （不再依赖 CAN 句柄），并允许「解除急停」删除该标志；
  - `demo_grasp` 增加独立相机广播线程（`RealSenseSource.grab` 已加锁），
    抓取主流程阻塞时监控台仍能看到实时画面；
  - 抓取结束后监控台显示「等待抓取进程广播」属正常（进程已退出）。

### 13.7 当前状态与下一步
- 机械臂已被用户断电，停在低位未知姿态；所有 Python 进程已清理。
- 上电后顺序：只读扫描 → 使能 → `piper_home.py`（先抬后回零）→ 复核零位。
- 回正成功后先做**不下探的高度验证**：只趋近到 0.16m，确认垫底离桌面
  仍有安全余量，再单独验证低位闭合高度；确认无误后才做完整抓取。
- 工作点桌面 z≈0.0244m 与视觉抓取点 z≈0.019m 的矛盾需现场确认：
  若工具确实直接放在桌面上，应按 `桌面+3~5mm` 规划抓取中心，而不是相信
  视觉 z；必要时重新标定深度/桌面平面。

## 14. 2026-12-04 手动示教数据 + 高度根因（已修正）

### 14.1 两条臂的误操作与纠正
- 现场有两条 USB-CAN：1/3 臂 `002B004A4648570220393831:0`（在用的）、
  2/4 臂 `0041001B4648571220363032:0`。此前 `open_bus(0)` 默认打开的是 2/4，
  失能指令发错臂，导致 1/3 一直锁死搬不动。
- **失能指令正确载荷：`0x471 [0x07, 0x01, ...]`**（motor_num=0x07 全部电机）。
  写成 `[0xFF, 0x01]` 在 1/3 臂上无效（使能位仍为 1）。
- 2/4 臂已由用户拔线；后续所有脚本必须显式 `PIPER_CAN_CHANNEL=002B...:0`。

### 14.2 手动示教记录
- 文件：`real_data/logs/arm_manual_20261204_125837.csv`（3594 帧，186.6s，20Hz）
- 只读记录，不使能；给用户拖到理想抓取位姿并保持。
- 三段保持（PiPER 基座系，末端=第 6 轴法兰）：

| 段 | 时间 | 末端 x,y,z (mm) | RPY(°) | 夹爪 | 峰值扭矩 |
|---|---|---|---|---|---|
| A | 100.1–106.3s | 287.1, -278.1, 137.9 | 176.2, 1.6, 98.8 | 13.9mm | -1.05 N·m |
| B | 112.4–117.0s | 282.9, -294.6, 136.3 | 176.2, 7.8, 99.7 | 10.0mm | -1.05 N·m |
| C | 148.1–150.2s | 262.4, -339.7, 138.4 | 179.9, 6.7, 107.0 | 4.3mm | -1.04 N·m |

- 夹爪扭矩在手动强制闭合时饱和到 -1.04 N·m（手压），**不能直接当夹持力标定值**。
- 用同关节角跑 URDF FK：末端与真机反馈一致（Δ≤0.1mm），模型可信。
  该位姿下模型垫片底 z=51.3mm、垫片中点 78.0mm、闭合轴 xy 角约 9°。

### 14.3 高度根因（结论）
- 标定平面（白桌面）在基座系约 28.9mm；器械实际放在**绿色本子**上，
  本子比白桌面高约 **22mm**（用户确认；同关节角 FK 与现场照片一致：
  夹爪指尖正好落在器械上）。
- **视觉给出的抓取点 z 落在标定平面高度（约 0.023m），比器械实际低约 22mm**，
  所以按视觉 z 规划会多下探 2cm，压桌/触底，且夹爪夹在桌面高度而非器械上。
- 修正：`core/grasp_pipeline.py` 新增
  `REAL_WORK_SURFACE_OFFSET_M = 0.022`（环境变量
  `REAL_WORK_SURFACE_OFFSET_MM` 可覆盖），真机抓取高度改为
  `real_table_height_at(x,y) + 22mm`；下降触底守卫改为工作面 −3mm。
  标定后垫底目标=工作面+4mm，末端 z≈140mm，与示教 136–138mm 相差约 4mm。

### 14.4 对中/开口
- 视觉抓取点 x,y 与示教 B 的垫片中点相差 2.4mm（对中基本正确）。
- 闭合轴与器械轴夹角约 5°，在 20° 阈值内。
- 器械宽度实测：止血钳 10.0mm、另一把 13.9mm（示教夹爪开度）；预张开=宽+20mm 仍偏大，
  可考虑收紧到 +10mm，待真机验证后再调。

### 14.5 下一步
1. `GRASP_LOW_PROBE=1` 跑一次（只下降到规划高度、不闭合），确认垫底在绿本子面
   上方约 4mm、对中 ≤10mm。
2. 再跑完整抓取（顺序：手术刀 → 止血钳 → 组织镊）。
3. 放置步骤按白桌面高度（比抓取低 22mm），与用户描述一致。

---

## 15. 软件收尾与真机待复核项（2026-12-04 晚）

本节把“能纯软件做完的”和“必须上真机才能验证的”分开记录，避免把未验证项写成已完成。

### 15.1 已由软件完成

1. **仓库规范化**：版本库移除了 376 个 `real_data/` 现场二进制文件（图片 / npy / npz /
   夜间日志），`.gitignore` 统一排除 `real_data/` 与标定中间产物；根 README 重写为
   下载即用结构；docs 内因目录迁移产生的坏链全部修复；提交基线 `663b100`。
2. **识别低光兜底**：`core/perception.py` 在真机识别前检查亮度 / 对比度，偏低时打印
   明确告警；`PERCEPTION_AUTO_CLAHE=1` 可开启 CLAHE 低光增强（默认关闭，不改变
   历史基线）。阈值 `PERCEPTION_DARK_MEAN=45`、`PERCEPTION_LOW_CONTRAST_STD=18`。
3. **监控台跟随模式联调**：`--selftest --no-real --no-cam` 通过；临时假广播（8766）
   推送 state + JPEG 后，`--follow-ws` 显示「已连接（跟随）」且相机 1 出现
   `FAKE CAM 108`，证据 `logs/monitor_selftest.png`。
4. **本地 CI**：110 个 `.py` 语法、169 单测、pyflakes、标定自检 5/5 全绿。

### 15.2 必须上真机复核（软件无法替代）

1. **工作面高度（卡尺复核）**
   - 用卡尺量绿色本子厚度（多点取平均），把毫米值写入
     `REAL_WORK_SURFACE_OFFSET_MM`（当前默认 22mm 是估计值）。
   - 复核后先跑 `GRASP_LOW_PROBE=1`：只下降到规划高度、不闭合，确认垫底在
     工作面之上约 4mm、对中 ≤10mm。
   - 视觉 z 比真机低 2~3cm 的现象需同时核对深度与桌面平面标定。

2. **止血钳（J5 限位 / 可达性）**
   - 根因是 J5 上限 75°（真机实际约 71.8°），器械 x > 233mm 时竖直抬升无解。
   - 已验证的软件兜底是“允许转腕”抬升（`grasp_pipeline` 多高度 + 翻转候选），
     但**真机成功率未验证**。
   - 现场步骤：把止血钳向基座方向挪 10~30mm（或调整摆放角度）→ 先跑
     `analyze_reachability.py` 离线扫描余量 → 再单把抓取；失败立即回零。

3. **组织镊（补自动 run 日志）**
   - 目前只有人工抓取记录，没有自动 `demo_grasp` / `night_campaign` 的完整 run 日志。
   - 现场步骤：`TARGET_TOOL=forceps`、`SEG_SOURCE=net`（forceps 走 net 分割），
     单把抓取一次并保留 `real_data/logs/run_*.log`；确认识别、下降、闭合、抬升
     四个阶段都有记录后再纳入三工具演示。

4. **抬升策略成功率**
   - 对 x > 233mm 的点位，分别跑“竖直抬升”和“允许转腕”各 3 次，记录
     `PURE_PHYSICAL / FAIL_IK / FAIL_NO_LIFT`，成功率达到演示要求后再默认开启转腕。

5. **力反馈阈值**
   - 无 F/T，仅夹爪扭矩 + 开度；扭矩噪声 ±0.2 N·m，当前阈值
     `PIPER_TOUCH_TORQUE_NM=0.10`。现场用同一把器械空夹 / 实夹各 5 次，
     记录 `torque_peak` 与 `grip_open_final`，确认阈值不会把“夹空”误判为“夹住”。

6. **抓取后总线复核**
   - 每次真机抓取结束、回零、释放 CAN 后，再跑 `can_scan`：`err=0x0`、
     `joint_jump<1°`、`motion=0`，并确认无残留 Python 进程占用适配器。






