# 文件职责说明

> 以当前磁盘和代码为准。活跃入口、历史证据与数据产物分开记录；`scripts/sim/`、`scripts/real/` 按现有文件列示，不写固定数量。架构与数据流见 [code_structure.md](code_structure.md)，配置项见 [CONFIG.md](CONFIG.md)。

## 1. 活跃代码

### 1.1 根入口、模型与配置

| 路径 | 职责 |
|---|---|
| `demo_grasp.py` | 共用抓取主流程：场景/器械、RGB-D 感知、抓取点、IK、闭合、抬升、验收、示教与策略 rollout；由后端选择仿真或 PiPER 真机。 |
| `run_demo.bat` | Windows 仿真演示入口。 |
| `requirements.txt` | Python 依赖清单。 |
| `requirements-lock.txt` | 2026-11-29 `pybullet310` 环境的 pip freeze 锁定版本，用于复现成绩。 |
| `urdf/`、`meshes/` | UR5 + Robotiq 85/140、PiPER 及夹爪的模型和网格资源。 |
| `config/camera.json` | 相机内外参、分辨率与畸变配置；当前记录高杆 D435 `263322070776` 的实测彩色内参，外参不能据此视为已标定。 |
| `config/calibration.json` | 相机外参、桌面和基座对齐结果模板；当前 `_status=unfilled`。 |
| `config/tools.json` | 器械类别、几何、可抓段、颜色提示和权重路径注册表。 |

### 1.2 `core/` 库模块

| 文件 | 职责 |
|---|---|
| `config.py` | `SimConfig` 与 `SIM_*` 环境变量，集中管理仿真空间、运动和接触参数。 |
| `camera.py` | 相机配置、投影内参、去畸变、设备枚举及 `RealSenseSource`；真实输入统一为 RGB + 米制深度，并对齐深度到彩色。 |
| `perception.py` | 仿真/真实 RGB-D 感知：颜色、分割网络、混合或开放词汇来源，连通域、位姿估计、失败标签和域随机化。 |
| `seg_net.py` | RGB-D 分割网络、预处理、单模型/双权重推理与权重加载。 |
| `grasp_net.py` | 深度到抓取质量、角度和宽度的网络，候选生成、坐标转换及可选语言条件分支。 |
| `tool_model.py` | A/B 档器械几何、质量、质心、配色与 PyBullet 刚体创建。 |
| `tool_registry.py` | 加载并校验 `config/tools.json`，向感知、分割和语言模块提供统一类别信息。 |
| `robot.py` | PyBullet 机器人模型与关节控制：`UR5Robotiq85`、`UR5Robotiq140`、`Piper6DoF`。 |
| `grasp_api.py` | `GraspParam`、夹爪抽象及 Robotiq 85/140、PiPER 平行夹爪适配。 |
| `backend.py` | `ArmBackend` 执行接口；`SimBackend` 推进 PyBullet，`RealBackend` 经 PiPER CAN 执行并维护数字孪生。 |
| `piper_driver.py` | PiPER 真机运动/夹爪驱动：CAN 下发、限位、限速、反馈一致性、跟随误差、超时与停止处理。 |
| `piper_can.py` | PiPER CAN 总线打开与反馈帧解析；该模块本身只读反馈，不含运动发送接口。 |
| `safety.py` | 夹持力、外部接触、F/T、关节速度和末端高度安全门。 |
| `force_sensor.py` | 六维 `Wrench`、仿真接触力合成、空传感器及真实 F/T reader 注入接口。 |
| `force_control.py` | 夹持力伺服与滑移检测的纯数学实现。 |
| `grasp_language.py` | “抓中部/尾部/前端、轻夹/夹紧”等条件解析、抓取点约束和语义向量。 |
| `open_vocab.py` | 文本指代到候选掩码；规则后端及惰性 CLIP/Grounding DINO 后端，不可用时回退。 |
| `vla.py` | 自然语言到结构化 intent 的规则/可选 LLM 解析器；属于模块化语言入口，不是端到端 VLA 模型。 |
| `policy.py` | 统一 `Observation`、`Action`、`ActionChunk`、策略接口及规则策略适配。 |
| `imitation.py` | 示教幕录制/回放、数据集构建、BC 训练与 `BCPolicy`；支持关节、任务空间和混合抓取相位动作。 |
| `real_data.py` | 真实 RGB-D/掩码/位姿 `.npz` schema、校验与读写。 |
| `run_logger.py` | 可选阶段级 JSONL 日志，默认写入 `real_data/logs/`。 |
| `hud.py` | `real_detect`、`rs_viewer` 共用的 OpenCV HUD。 |
| `ui_theme.py` | `monitor_app`、`launcher_hub` 共用的 Tk 主题与控件样式。 |
| `__init__.py` | `core` 包标记。 |
| `contract.py` | `[验收结果]` / `[策略验收]` 的唯一输出出口，保持机读格式逐字节不变。 |
| `settings.py` | 抓取/BC 环境变量的统一读取与取值校验（`env_bool/float/int/list`）。 |

### 1.3 `scripts/sim/` 仿真入口

| 文件 | 职责 |
|---|---|
| `collect_grasp_data.py` | 采集深度图与抓取质量/角度/宽度标签。 |
| `collect_seg_data.py` | 采集域随机化 RGB-D 与逐像素分割标签。 |
| `calibrate_grasp_quality.py` | 通过仿真物理试抓生成抓取质量标定表。 |
| `train_grasp_net.py`、`train_seg_net.py` | 分别训练抓取网络与分割网络。 |
| `eval_grasp_net.py`、`eval_seg_net.py` | 分别评估抓取候选与分割/定位结果。 |
| `online_learn.py` | 查看失败样本缓冲并增量微调抓取网络。 |
| `collect_demos.py` | 用独立仿真进程采集成功示教幕。 |
| `train_bc.py` | 训练绝对/相对关节、任务空间或混合抓取相位 BC 策略。 |
| `dagger.py` | 规则专家重标注 BC 访问状态并聚合重训。 |
| `eval_policy.py` | 在相同 seed/器械下分别运行 rule 与 BC rollout，比较成功率和抬升。 |
| `diag_e2e.py` | 端到端子进程验收及结果分类统计。 |
| `diag_safety.py` | 安全层独立用例验收。 |
| `diag_deploy.py` | 部署视角下的感知缺检诊断。 |
| `grasp_seed_sweep.py` | 多种子/多器械并行回归，写出逐例日志与 `summary.json`，可与基线比较。 |
| `record_grasps.py` | DIRECT 模式批量录制仿真抓取视频。 |
| `aggregate_sweeps.py` | 汇总多轮 rule/perception/BC 结果：分器械成功率、Wilson 95% 区间与失败标签矩阵。 |

### 1.4 `scripts/real/` 真实数据、相机与 PiPER 工具

| 文件 | 职责 |
|---|---|
| `collect_real_data.py` | RealSense 交互/自动 RGB-D 采集，保存图像、深度和元数据。 |
| `annotate_real.py` | 伪标签加人工修正，导出分割训练 `.npz`。 |
| `eval_real_seg.py` | 真实数据 IoU、召回、混淆矩阵和失败案例评测。 |
| `infer_seg.py` | 单帧分割推理，导出叠加图和类别掩码。 |
| `offline_infer.py` | 本地 RGB-D 离线感知与可选抓取预测，不连接相机或机械臂。 |
| `real_detect.py` | RealSense 实时纯视觉识别，不连接机械臂、不下发臂动作。 |
| `rs_viewer.py` | RealSense 多相机彩色/深度预览与按 SN 保存 RGB-D 快照。 |
| `monitor_app.py` | 三路 RealSense 与 PiPER CAN 状态监控台，可嵌入 ArmRobotUA；真机默认只读，手动允许后才开放运动按钮。 |
| `calib_common.py` | 三个离线标定入口共用的点集读写、刚体变换和平面拟合。 |
| `calib_camera_extrinsics.py` | 由世界点、像素和可选深度求相机外参，支持合成 `--selftest`。 |
| `calib_table_plane.py` | 世界点云桌面平面拟合与桌高/残差输出，支持合成 `--selftest`。 |
| `calib_base_alignment.py` | 基座系与世界系刚体对齐及误差输出，支持合成 `--selftest`。 |
| `piper_can_monitor.py` | CAN 原始帧只读监听与统计，不发送数据。 |
| `piper_read_state.py` | PiPER 状态帧只读解析与周期打印，不发送数据。 |
| `validate_piper_setup.py` | 上电后的环境、CAN、关节、反馈和安全门自检；启动器默认禁用夹爪动作。 |
| `piper_enable.py` | 发送使能、失能或急停；失能可能使手臂自重下坠。 |
| `piper_home.py` | 带确认、状态检查和低速分步策略的真机归位，默认不发送夹爪命令。 |
| `piper_move_joint.py` | 真机单关节微动或回零的 `PiperDriver` 封装。 |
| `piper_smoke_test.py` | 真机驱动硬件冒烟：读状态并使 J6 小角度往返。 |
| `piper_gripper_calib.py` | 真机夹爪空载/持物扭矩与停位标定，只动夹爪。 |
| `piper_gripper_test.py` | 真机夹爪回零和开合测试，可写零点。 |
| `calc_piper_urdf_origins.py`、`calc_piper_urdf_origins_v2.py` | Modified DH 到 URDF joint origin 的离线几何计算。 |
| `validate_piper_dh.py` | 纯数学验证 Modified DH 零位正运动学。 |
| `test_piper_urdf.py`、`test_piper_urdf_v2.py` | PyBullet DIRECT 下核对 PiPER URDF、零位 FK 和关节换算，不连接真机。 |
| `test_piper_grasp.py` | PyBullet DIRECT 下运行 PiPER 仿真抓取测试；虽位于 `real/`，不是硬件脚本。 |

`scripts/launcher_hub.py` 见下一节；`scripts/__init__.py` 为包标记。`sim/`、`real/` 入口均注入项目根，可从仓库根直接运行对应 Python 路径。脚本存在不等于已在当前硬件验收；使能、运动、夹爪、零点/固件写入及实时相机操作均需单独现场确认。

### 1.5 `scripts/ci/` 本地守门

| 文件 | 职责 |
|---|---|
| `check.py` | 本地 CI：语法编译 + 单测 + pyflakes + 1 条 seed 纯物理 e2e；远程为 GitCode 镜像，不依赖 GitHub Actions。 |
| `clean_logs.py` | 按 `--keep-days` 清理 `logs/` 旧产物，默认支持 `--dry-run` 先看清单。 |

## 2. 启动器

| 路径 | 职责 |
|---|---|
| `scripts/launcher_hub.py` | `LauncherHub` 统一控制中心，以卡片启动监控、仿真、真机、采集和相机工具。 |
| `launch/start_hub.bat` | 启动 `LauncherHub`。 |
| `launch/start_sim_demo.bat` | 启动 PyBullet GUI 仿真演示。 |
| `launch/start_monitor.bat` | 启动 `monitor_app.py`，支持 `--no-real` / `--no-cam`。 |
| `launch/start_real_detect.bat` | 启动纯视觉实时识别，结果写入 `logs/real_detect/`。 |
| `launch/start_collect_data.bat` | 默认自动连拍真实 RGB-D，输出到 `real_data/dataset/collected/`。 |
| `launch/start_viewer.bat` | 启动多相机查看器。 |
| `launch/start_setup_check.bat` | 启动 PiPER 自检，并设 `VALIDATE_GRIPPER=0`。 |
| `launch/start_real_grasp.bat` | 设置 PiPER 真机后端与硬守卫后启动 `demo_grasp.py`；会进入真实硬件链路，不是仿真启动器。 |

## 3. 测试与验证证据

| 路径 | 当前职责/结果 |
|---|---|
| `tests/test_smoke.py` | 标准库 `unittest`：数学、感知、网络、机器人、安全、真实后端、开放词汇、模仿学习、标定及仓库布局/启动器/交接链接契约。 |
| `logs/repo_audit_20261129_final/unittest.log` | 当前实测 **160/160 通过**（新增 `TestRepoConsistency` 7 项：默认开关、启动器路径、CONFIG 覆盖、裁剪居中、限位/镜像几何、注册表一致性）。 |
| `logs/repo_audit_20261129_004113/final_static_compile.log` | 历史静态语法检查覆盖 **73 个 Python 文件**。当前全仓口径为 **161 个 .py**（见 `docs/code_structure.md`）。 |
| `logs/repo_audit_20261129_004113/final_diag_e2e.log` | 快速端到端 **3/3 PURE_PHYSICAL**。 |
| `logs/repo_audit_20261129_004113/final_diag_safety.log` | 安全验收 **5/5 通过**。 |
| `logs/repo_audit_20261129_004113/final_calibration_selftests.log` | 三个标定合成自检 **3/3 通过**。 |
| `logs/repo_audit_20261129_004113/perception_sweep/summary.json` | 当前 perception **52/60**；相对 2026-11-27 旧算法基线有 8 项 OK→FAIL，不能写成全部通过。 |

完整逐 seed 结果、差异归因边界与未测项见 [整理进度](repo_audit_progress.md)。端到端、多种子和真机脚本不因单元测试通过而自动视为已复测；历史回归结果只按当时命令、seed 和管线解读。

## 4. 当前文档

| 文档 | 用途 |
|---|---|
| [README.md](../README.md) | 环境、仿真快速开始和常用命令。 |
| [HANDOFF.md](../HANDOFF.md) | 当前短交接索引，指向事实源与历史证据。 |
| [CONFIG.md](CONFIG.md) | 环境变量与配置字段。 |
| [code_structure.md](code_structure.md) | 活跃架构、主链路和验证口径。 |
| [piper_real_robot_handoff.md](piper_real_robot_handoff.md) | PiPER、RealSense、实验室资料、实测记录、安全边界和现场缺口总账。 |
| [repo_audit_progress.md](repo_audit_progress.md) | 本次仓库整理的阶段和原始验证日志索引。 |

## 5. 历史证据与方案材料

| 文档 | 保留内容 |
|---|---|
| [2026-11-25 PiPER 状态快照](handoffs/2026-11-25_piper_snapshot.md) | 当时真机空载记录、夹爪阈值及三台 RealSense 的 SN/内参；不是当前状态或操作指南。 |
| [2026-11-25 运行故障记录](incidents/2026-11-25_piper_runtime_fault.md) | CAN 双反馈、急停下坠与修复证据，仅用于复盘。 |
| [Forceps 修复 Spec](forceps_fix/spec.md)、[任务记录](forceps_fix/tasks.md) | 专项修复、当时 rule/BC 回归矩阵及验收口径。 |
| [真实识别方案](real_tool_recognition_plan.md)、[改进与数据需求](improvement_plan_and_data_requirements.md) | 方案与当时问题分析；其中“现状”、数量和硬件描述属于各自编写时期。 |
| [阶段总结](summary_for_ppt.md)、[PPT 提纲](ppt_outline.md) | 汇报素材，不覆盖当前事实源。 |
| `docs/assets/piper_real_robot_handoff/` | 厂商资料文本与实验室实拍等证据附件。 |

## 6. 数据、日志与归档

| 路径 | 内容 |
|---|---|
| `data/grasp_net/`、`data/seg_net/` | 活跃抓取/分割权重。 |
| `data/grasp_net_region*/`、`data/seg_net_b*/` | 仿真抓取与分割训练数据。 |
| `data/grasp_quality_calib_*.json` | A/B 档仿真物理抓取质量标定表。 |
| `data/demos/`、`data/demos_dagger/`、`data/policies/` | 示教、DAgger 数据与 BC 策略权重。 |
| `data/models/` | 可选开放词汇模型等本地模型资源。 |
| `data/fail_buffer/` | 失败抓取样本缓冲，属于历史实验数据。 |
| `real_data/camera/<SN>/` | 已有 RealSense PNG、深度 `.npy` 与元数据快照；不再存放活跃脚本。 |
| `real_data/logs/` | 真机运行文本/JSONL 日志。 |
| `logs/` | 仿真回归、诊断图像、离线检查及本次仓库审计日志。 |
| `archive/` | 历史脚本、诊断、演示与旧产物，不属于活跃主链路。 |
| `trial_run/`、`videos/`、`汇报材料/` | 试验、视频和汇报归档。 |
