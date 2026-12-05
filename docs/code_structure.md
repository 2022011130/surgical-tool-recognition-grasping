# 项目代码结构说明

> 本文描述当前活跃代码、启动方式和证据边界。完整文件清单见 [FILES.md](FILES.md)，参数见 [CONFIG.md](CONFIG.md)。核心路径保持为 `demo_grasp.py`、`core/`、`scripts/`、`launch/`、`tests/`。

## 1. 活跃代码与职责分层

项目同时保留两条执行路径：

- **UR5 + Robotiq 85/140 仿真**：三类手术器械的 RGB-D 感知、抓取、纯物理验收，以及监督学习/模仿学习实验。
- **PiPER + RealSense 真实端工具链**：CAN 驱动与数字孪生、真实 RGB-D、采集/标注/离线推理/实时识别、标定和监控。代码与历史实测存在，不等于当前现场已经完成标定或真机抓取验收。

```text
pybullet_ur5_robotiq/
├─ demo_grasp.py          共用抓取主流程与验收
├─ core/                  感知、网络、机器人、后端、安全、语言、策略、UI、日志
├─ scripts/
│  ├─ sim/                仿真采集、训练、评估、诊断、示教与视频
│  ├─ real/               RealSense、真实数据、离线标定、监控和 PiPER 工具
│  └─ launcher_hub.py     LauncherHub 统一控制中心
├─ launch/                Windows 启动器
├─ tests/test_smoke.py    unittest 与仓库布局契约
├─ config/                camera.json / calibration.json / tools.json
├─ urdf/ + meshes/        UR5、Robotiq、PiPER 模型资源
├─ docs/                  当前文档、历史交接、事故与专项修复证据
├─ data/ + real_data/     权重、数据集、示教、真实快照与真机日志
└─ logs/ + videos/        回归/审计日志与演示视频
```

### 1.1 主运行链路

```text
可选文本指令
  └─ core/vla.py → 结构化 intent
       └─ core/grasp_language.py / core/open_vocab.py → 抓取条件或文本指代

RGB-D 输入
  ├─ 仿真：PyBullet 渲染
  └─ 真实：core/camera.py RealSenseSource（RGB + 米制深度，深度对齐彩色）
       ↓
core/perception.py
  ├─ color / net / net-color
  ├─ core/seg_net.py
  └─ query 或 open-vocab → core/open_vocab.py（不可用则回退）
       ↓ 类别、掩码、位置、长轴、尺寸、失败标签
抓取参数
  ├─ core/grasp_net.py：候选质量/角度/宽度 + 标定先验
  └─ 感知/几何规则路径
       ↓
执行与验收（demo_grasp.py）
  ├─ 规则原语，或 core/policy.py + core/imitation.py 的 BC rollout
  ├─ core/robot.py + core/grasp_api.py：模型、IK、关节和夹爪
  ├─ core/backend.py
  │    ├─ SimBackend → PyBullet 物理与接触反馈
  │    └─ RealBackend → core/piper_driver.py / piper_can.py → PiPER CAN + 数字孪生
  ├─ core/safety.py / force_sensor.py / force_control.py：安全门、F/T 抽象、力控与滑移逻辑
  └─ 闭合、抬升、掉落实验收；core/run_logger.py 可写阶段级 JSONL
```

`ARM_BACKEND=real` 对应 **PiPER CAN 真机后端**，不表示已有 UR5 RTDE/ROS 真机后端。`RealForceSensor` 是 reader 注入接口；仿真接触力与真实六维 F/T 不能混称。

### 1.2 训练与评测链路

```text
仿真监督学习
  scripts/sim/collect_grasp_data.py → train_grasp_net.py → data/grasp_net/
  scripts/sim/collect_seg_data.py   → train_seg_net.py   → data/seg_net/
  calibrate_grasp_quality.py → 抓取质量表；eval_* / diag_* / grasp_seed_sweep.py → 仿真评测

模仿学习
  collect_demos.py → data/demos/
    → train_bc.py（absolute / relative / task / grasp）→ data/policies/
    → eval_policy.py：同 seed、同器械分别运行 rule 与 BC
  dagger.py：规则专家重标注策略访问状态并聚合重训

真实数据与离线验证
  collect_real_data.py → annotate_real.py → eval_real_seg.py
  本地 RGB-D → offline_infer.py / infer_seg.py
  离线点对或点云 → calib_camera_extrinsics.py / calib_table_plane.py / calib_base_alignment.py
```

`config/tools.json` 与 `core/tool_registry.py` 提供类别、几何、可抓段和权重路径；模型类别变更不能只改显示名称，还需保持训练数据、权重和注册表一致。

### 1.3 真机迁移与标定的离线验证（2026-11-29 新增）

不连真机、不开实时相机即可运行，为上真机提前排雷。

- **core/calibration_chain.py（识别点→基座坐标标定链）**：`CalibrationChain` 把外参（world<-camera）与基座对齐（world<-base）串成 `pixel_depth_to_base(pixels, depth)`，将识别点经 相机系→世界系→基座系 换算成抓取可用的基座坐标；自包含几何函数，复用三求解器参数。`from_dict` 读 config/calibration.json，未标定（null）即抛 ValueError，不假装可用。
- **core/calibration_check.py（标定 fail-closed 判据，2026-11-30 新增）**：检查 `_status=done`、相机外参 `det(R)=-1` 与重投影 RMSE≤3px/max≤8px、桌面残差≤2mm/倾角≤2°/内点≥0.8、基座 RMS≤2mm/max≤5mm。`demo_grasp` 真机入口在打开 CAN 前调用，未通过直接拒绝驱动（应急 `ALLOW_UNCALIBRATED=1` 降级）；`validate_piper_setup.py` 第 8 节同判据。配套 `scripts/real/check_calibration.py`（明细）与 `calib_selftest.py`（5 个合成自检）。
- **core/piper_sim.py（PiPER 迁移仿真验证）**：`PiperSim` 加载 urdf/piper.urdf 做 FK/IK/可达性与 UR5→PiPER 姿态重定向。**关键**：PyBullet `calculateInverseKinematics` 不强制关节限位（实测收窄 J1 到 ±20° 仍返回 180° 后向解），故自写"阻尼最小二乘 + 每步硬钳制物理限位 + 多种子"IK，保证解合法。
- **迁移结论（重要）**：UR5 的"高位接近(0.55)→竖直下降"轨迹**不能直接搬 PiPER**。可达率评估（UR5 桌面 4×4 网格、竖直朝下）：抓取位 z=0.17 可达 50%（远区 x≥0.55 不可达）；z=0.30/0.40 全不可达，因腕部 **J5±75°** 限制（原生 IK 显示高位需 J5=-90°~-134°）。真机须改**低接近位**或**倾斜接近**。
- **core/sensorless_grasp.py（无六维力抓取判定）**：真机未接 F/T 时力伺服拿不到 measured_n，本模块提供替代判据——`ContactFromOpening`（夹爪闭合被器械撑住时"实际开度 > 命令开度且≈器械宽度"，据此判接触/夹持，替代力信号）、`SensorlessSlipDetector`（器械漂移超阈或夹爪开度骤降=脱落闭拢，判滑移）。输入都是仿真/真机可得的量。补充：有力滑移检测也可直接复用 `force_control.SlipDetector` 只喂 drift。**状态**：模块 + `TestSensorlessGrasp`（7 项）已就绪；仿真对照（`scripts/sim/sensorless_ablation.py`，三器械各 3 次）实测：接触判定 **18/18=100%**、滑移检出 **9/9=100%**、抓空接触误报 **0%**、稳定保持滑移误报 **0/7=0%**。受控仿真下与力真值足够一致，可作真机无 F/T 时的兜底；真机仍需重新标定开度偏置并复验，不能当作真实抓取成功率或安全认证。
- **真实感知域适配的可离线边界（2026-11-29 核实）**：① 离线评估管线完整可用——`scripts/real/offline_infer.py` 用合成 RGB-D 冒烟通过，输出合法 JSON（camera_config/inputs/seg_source/tools），外参未标定时正确告警；200 个 `data/seg_net/` 权重 + `data/grasp_net/grasp_net.pt` 齐备，真机数据一到即可量化。② 类别注册表已可配置——`config/tools.json` + `core/tool_registry.py` 动态加载，新增器械改 json 即可，不必改 python。③ **当前无真实 RGB-D 快照**（`real_data/`、`data/real/` 均空），真实检出率/位置误差**无法离线量化**，须现场采集对准工作区的数据。④ 金属反光通道、分割域随机化：可离线写代码，但无真实数据验证、域随机化需重训（200 epoch numpy 网络），列为真机数据到位后的待办——未做无真实数据验证的改动，以免引入仿真回退。

- **scripts/real/real_dryrun.py（真机安全 dry-run 验收，2026-11-29 新增）**：全程离线空跑（内存替身 + CAN 禁止桩，不连硬件），把安全拦截项做成可空跑自测，真机到位先跑它再抓取。实测 **5/5 PASS**：软停/急停、末端 Z 预检（复用 `RealBackend._precheck_ee_z`）、工作区限位（关节限位复用驱动，XY/XYZ 为独立校验）、速度限制（复用驱动限速 + `SafetyMonitor`）、使能门控（复用 `RealBackend` 构造守卫，未使能拒绝）。**边界**：硬件急停制动帧、Cartesian 工作区是否接入真机链路、独立末端速度限幅，均未在真机验证。

## 2. 启动器与交互入口

| 入口 | 作用 |
|---|---|
| `python demo_grasp.py` / `run_demo.bat` | 仿真主程序；环境变量选择 GUI/DIRECT、目标和抓取来源。 |
| `launch/start_hub.bat` | 启动 `scripts/launcher_hub.py` 的 `LauncherHub`，统一打开各工具。 |
| `launch/start_sim_demo.bat` | 仿真 GUI。 |
| `launch/start_monitor.bat` | `monitor_app`：三路 RealSense 与 PiPER 状态监控；真机默认只读，硬件缺失可降级。 |
| `launch/start_real_detect.bat` | RealSense 纯视觉实时识别，不连接机械臂。 |
| `launch/start_collect_data.bat` | 自动真实 RGB-D 连拍。 |
| `launch/start_viewer.bat` | `rs_viewer` 多相机预览和快照。 |
| `launch/start_setup_check.bat` | PiPER 上电自检，默认 `VALIDATE_GRIPPER=0`。 |
| `launch/start_real_grasp.bat` | 设置 `REAL_GRASP_ENABLE`、`ROBOT_MODEL=piper`、`ARM_BACKEND=real` 等后进入真机主流程。 |

启动器只是路径和参数封装，不构成硬件操作授权。真机使能、运动、夹爪、零点/固件写入及实时采集必须单独确认现场状态、动作范围、停止链和断电位置。

## 3. 测试与结果口径

### 3.1 当前快速检查

| 检查 | 当前实测 | 证据 |
|---|---|---|
| `python -m unittest discover -s tests` | **216/216 通过**（含安全、布局、动态分割类别、6D 候选、合成手眼、语音融合、标定 fail-closed、PiPER 迁移、契约/配置等） | 2026-12-06 `python scripts/ci/check.py` |
| 全仓 Python 静态语法检查 | **115 个 .py** 语法编译 + pyflakes 全过（CI 口径，排除 `.venv`/`archive`/`docs`/`data`） | 2026-12-06 `python scripts/ci/check.py` |
| 快速端到端 / 安全 / 标定自检 | **3/3 PURE_PHYSICAL；5/5；3/3** | [端到端](../logs/repo_audit_20261129_004113/final_diag_e2e.log)、[安全](../logs/repo_audit_20261129_004113/final_diag_safety.log)、[标定](../logs/repo_audit_20261129_004113/final_calibration_selftests.log) |
| 无硬件监控台 / RealSense 离线入口 | **自检通过；`--help` 通过且未打开相机** | [监控台](../logs/repo_audit_20261129_004113/final_monitor_selftest.log)、[查看器](../logs/repo_audit_20261129_004113/final_rs_viewer_help.log) |
| `python -m core.calibration_chain`（标定链自测） | **PASS**：识别点→基座端到端误差 ~0（<1mm），未标定模板被正确拒绝 | 新增模块自测，单测 `TestCalibrationChain` 5 项 |
| `python -m core.piper_sim`（PiPER 迁移自测） | **PASS**：FK 物理零位误差 0.0006mm；带硬限位 IK 工作区点可达、2m 远点不可达 | 新增模块自测，单测 `TestPiperSim` 5 项 |

`tests/test_smoke.py` 还约束启动器目标、移动后的脚本位置、延迟硬件导入和交接文档本地链接。上述结果不代替长回归、实时相机或真机复测。

### 3.2 全量仿真结果（分时期、不可混写）

| 时期/管线 | 范围 | 结果 | 证据 |
|---|---|---|---|
| 2026-12-06 新离线栈集成 | seeds 0–19 × 三器械，perception 来源 | **59/60**（scalpel 20/20、hemostat 20/20、forceps 19/20）；仅 forceps seed14 `FAIL_SLIP`，与蓝布基线逐 seed 一致 | [本次 summary](../logs/sweep_integrated_20261206/summary.json) |
| 2026-12-06 安全开启冒烟 | 三器械 seed0，`SAFETY_ENABLE=1` | **3/3 PURE_PHYSICAL**；仅为安全路径冒烟 | [本次 summary](../logs/sweep_safety_on_final_20261206/summary.json) |
| 2026-11-29 perception 回退修复 | seeds 1–20 × 三器械，perception 来源 | **59/60**（scalpel 20/20、hemostat 19/20、forceps 20/20）；8 项回退恢复 7 项，仅 hemostat seed14 残留 | [本次 summary](../logs/sweep_perception_after_legacy/summary.json)、[差异说明](repo_audit_progress.md) |
| 2026-11-27 旧算法 perception 基线 | seeds 1–20 × 三器械，perception 来源 | **60/60**，不是当前算法复测结果 | [旧基线](../logs/sweep_openblas_full/summary.json) |
| 2026-11-28 forceps 专项后的 rule 参考 | seeds 0–19 × 三器械，规则管线 | **59/60** | [Spec](forceps_fix/spec.md)、[任务记录](forceps_fix/tasks.md) |
| 同一专项口径的 BC 参考 | seeds 0–19 × 三器械，BC 混合策略 | **53/60** | [Spec](forceps_fix/spec.md)、[任务记录](forceps_fix/tasks.md) |
| 2026-11-29 forceps 截断恢复 A/B（实验，默认 OFF） | forceps BC seeds 0–19，ON vs OFF | ON **17/20**（败 1/3/14）vs OFF **19/20**（败 1）；净负，未默认开启 | [Spec 第 7 节](forceps_fix/spec.md)、[A/B 日志](../logs/repo_audit_20261129_004113/ab_forceps_bc_0_19_recover_on.log) |
| 2026-11-29 出厂配置 scalpel/hemostat BC 复测 | seeds 0–19 × 两器械，BC 混合策略 | scalpel **18/20**（败 4/8）、hemostat **16/20**（败 1/4/7/13），与参考逐 seed 一致，零回退 | [复测日志](../logs/repo_audit_20261129_004113/ab_scalpel_hemostat_bc_0_19_shipped.log) |

各组数字来自不同时期、入口或 seed 范围：perception 不是 rule/BC 结果，历史 `60/60` 也不是当前算法版本的通过率；均不能外推为当前真机成功率。本次 rule/BC 逐 seed 复测及与专项参考的差异见 [整理进度](repo_audit_progress.md)。更早文档中的测试数和阶段结论同样只保留其历史口径。

## 4. 当前文档与真机边界

### 4.1 当前事实源

- [README.md](../README.md)：环境、仿真快速开始与常用命令。
- [HANDOFF.md](../HANDOFF.md)：当前短交接索引。
- [CONFIG.md](CONFIG.md)：环境变量和配置字段。
- [FILES.md](FILES.md)：逐文件职责。
- [real-robot/piper_real_robot_handoff.md](real-robot/piper_real_robot_handoff.md)：真机资料、实验室实拍、实测、安全边界与待确认项总账。
- [repo_audit_progress.md](repo_audit_progress.md)：本次整理和原始验证记录。

### 4.2 已有真实能力与当前待复核项

已有代码和工具包括：RealSense 三相机预览/快照、既有真实 RGB-D 数据与离线推理、PiPER CAN/真机脚本、`monitor_app`、`LauncherHub`、真实数据采集/标注/评测及离线标定算法。三台 RealSense 的 **SN 与历史实测内参**已保存在 [2026-11-25 快照](handoffs/2026-11-25_piper_snapshot.md)；当前待确认的是设备归属与外参，不能推翻这些历史记录。

当前真机闭环前仍需现场复核：

1. **随臂相机 → 具体从臂**的对应关系，以及相应 CAN/控制会话归属。
2. 各使用相机的**手眼/相机外参**；随臂相机不能套用固定世界外参或另一台相机的内参。
3. **桌面平面与基座/共享世界标定**及独立误差验证。
4. 机械臂、夹爪、相机、CAN、ArmRobot/驱动和配置参数的**当前状态**；历史快照不能替代本次复核。

`config/calibration.json` 记录的是本实验室工位的一次标定结果（`_status=done`），**换电脑/换工位必须重新标定**；离线标定入口和 `RealSenseSource` 的存在不等于任何机器的世界坐标都可信，也不等于真机自主抓取已验收。

## 5. 历史证据

| 文档 | 证据边界 |
|---|---|
| [2026-11-25 PiPER 快照](handoffs/2026-11-25_piper_snapshot.md) | 当时空载运动、夹爪阈值、三相机 SN/内参和代码状态；正文路径与“当前”均属于该日期。 |
| [2026-11-25 运行故障](incidents/2026-11-25_piper_runtime_fault.md) | CAN 反馈冲突、急停下坠和修复过程，仅作事故复盘。 |
| [Forceps Spec](forceps_fix/spec.md) / [任务记录](forceps_fix/tasks.md) | 专项修复及当时 rule/BC 矩阵。 |
| [真实识别方案](real-robot/real_tool_recognition_plan.md) / [改进与数据需求](improvement_plan_and_data_requirements.md) | 各自编写时期的分析和方案，不覆盖当前能力清单。 |
| `docs/assets/piper_real_robot_handoff/` | 厂商资料与实验室实拍附件。 |

## 6. 数据、日志与归档

| 分类 | 路径与边界 |
|---|---|
| 活跃权重与配置 | `data/grasp_net/`、`data/seg_net/`、`data/policies/`、`config/`。 |
| 仿真数据与示教 | `data/grasp_net_region*/`、`data/seg_net_b*/`、`data/demos/`、`data/demos_dagger/`、抓取质量表与 `data/fail_buffer/`。 |
| 真实数据 | `real_data/camera/<SN>/` 保存现有快照；采集器输出可写 `real_data/dataset/`。 |
| 运行与验证日志 | `real_data/logs/` 为真机日志；`logs/` 保存仿真回归、诊断、离线检查与仓库审计证据。 |
| 演示视频 | `videos/`；不作为 import 或启动路径。 |

## 7. 已知技术债（有意保留，避免无回归验证的大重构）

| 项 | 现状 | 拆分前置条件 |
|---|---|---|
| `demo_grasp.py::main()` | 已由约 1250 行降到约 490 行：抓取执行阶段（预测→趋近→下降→闭合→抬升→验收）拆到 `core/grasp_pipeline.py::run(host, st, ui, robot, init_pose, cmd)`。剩余主体是场景/机器人装配、键盘与 VLA 指令路由、主循环和收尾。 | stdout 是机读契约（`eval_policy.py`、`diag_e2e.py`、回归脚本按 `[验收结果]` 正则解析），迁到 logging 前必须先统一结构化输出；后续再拆指令路由仍须跑 perception 60 例 + rule/BC 各 60 例逐 seed 比对。 |
| `demo_grasp.py::_run_policy_rollout()` | 已拆到 `core/policy_rollout.py::run(host, robot, tools, init_pose)`，`demo_grasp` 只保留委托包装；宿主常量/helper 经 `host` 运行期读取，stdout 未改。 | 2026-11-29 拆分后守门通过：perception 59/60（仅 hemostat seed14）、rule 59/60（仅 hemostat seed0）、BC 53/60（forceps{1}、scalpel{4,8}、hemostat{1,4,7,13}），与拆分前基线逐 seed 一致，单测 161/161。 |
| `core/grasp_pipeline.py` | 抓取执行阶段独立模块；跨迭代状态放 `st`（SimpleNamespace），对话框/状态文字/约束清理放 `ui`，模块级配置与 helper 经 `host` 运行期读取。 | 2026-11-29 拆分后按同一组守门通过，失败 seed 与基线一致（见 `docs/results.md`）。 |
| 环境变量 | 117 个，集中在 `demo_grasp.py` 与 `core/`；已由 `TestRepoConsistency` 强制与 `docs/CONFIG.md` 同步。 | 收敛为 dataclass 配置对象需同步改全部脚本入口，收益在可读性、不改变行为，留待独立重构。 |
| 器械新增入口 | 类别/颜色/抓取段在 `config/tools.json`，仿真几何与物理在 `core/tool_model.py::TOOL_SPECS_B`；一致性由单测锁定。 | 将 `parts` 也移入注册表需要重训/重标定验证，属模型专项。 |

> 以上三项不影响当前正确性；在缺少逐 seed 全量回归窗口时，优先保持行为冻结，而不是做无法验证的结构调整。
