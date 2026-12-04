# 真机桌面监控台 + 安全抓取（下降过深/撞桌卡死）改造规格

- 日期：2026-12-04
- 现场：实验室演示（导师旁站），用户已重新拔插 USB-CAN
- 目标工具：止血钳 / 手术刀 / 镊子（本轮先单把止血钳验证）

## 1. 用户要求（原文要点）

1. 弃用网页 dashboard，用项目自带「真机监控台」在桌面显示**关节角度 + 相机视角**。
2. 上次下降过多：工具被撞飞；三号臂撞桌后无法下探，程序仍继续下探导致卡死。
3. 抓取状态中**不允许微调**；抓取失败**先回正**，再进入下一步。
4. 可多试几次真机抓取；失败直接回正；**暂时不做二次定位/二次抓取**。
5. 真机速度 6°/s，失败/无用进程及时杀死，不反复拔插。
6. 尝试几次不解决就暂停询问用户；结论写入 `docs/real-robot/overnight_2026-12-04.md`。

## 2. 已核实现状（本次只读扫描）

- `002B004A4648570220393831:0`：六轴 `[0,0,0,0,0,0]`，`ctrl_mode=CAN控制`，`arm_status=正常`，
  夹爪 60.4mm，`joint_jump=0.000`、`gripper_jump=0.200`（干净，可驱动）。
- `0041001B4648571220363032:0`：另一台臂（非本任务），**严禁下发任何指令**。
- 无残留 Python 进程；两路后台命令均已 `process_lost` 结束。
- 解释器：`%USERPROFILE%\Miniconda3\envs\pybullet310\python.exe`；
  `websockets 16.1.1`，`websockets.sync.client` 可用。
- 抓取进程 `demo_grasp` 已启用 `core/runtime_broadcast`（WS 8765）：
  - `kind=state`：`joints_deg / gripper_mm / gripper_torque_nm / arm_status`
  - `kind=camera`：`jpeg`（base64，RGB 320x240 上限）
  - `kind=perception`
- 监控台 `scripts/real/monitor_app.py` 用 `PiperDriver()` **独占 CAN**、`CameraWorker`
  **独占 RealSense**，与抓取进程无法同时运行。

## 3. 方案决策

### 3.1 桌面监控：监控台增加「跟随广播」模式

- 新增 `--follow-ws`（默认 `ws://127.0.0.1:8765/`）：
  - 不打开 CAN、不打开 RealSense，只订阅抓取进程的 WS；
  - `kind=state` → 现有 `_render_real()` 的关节/夹爪显示；
  - `kind=camera` → JPEG 解码后按 `fit_panel()` 显示在「相机 1」；
  - 连接断开设 1s 退避重连，状态显示「等待抓取进程广播」。
- 跟随模式下真机控制按钮/文本指令禁用（该进程没有 CAN 句柄）。
- 单独监控（不抓取）仍用原模式 `python scripts/real/monitor_app.py`（独占 CAN+相机）。
- 新增 `launch/start_monitor_follow.bat`，双击即 `monitor_app.py --follow-ws`。
- 不使用网页 dashboard。

### 3.2 下降过深：真机保守垫底下限 + 抓取中不微调

根因：
- 现管线只用 `table_height + PAD_TABLE_CLEARANCE(1.5mm)` 约束**垫底**，真机上
  1.5mm 余量太小；镜像 URDF 垫尺寸与真实夹爪有偏差时，实际垫底会更低 → 压桌。
- 下降途中做 x/y 残差修正、闭环 z 高度对齐（真机也执行）＝抓取中微调，违反要求，
  且撞桌时仍在修正下探。
- `RealBackend.snap_joints` 调 `move_joints(verify=True)`：每小步受阻会在原地
  ~10s 反复下发目标（顶桌），表现为"卡死还在下探"。

改动：
1. 真机垫底下限改为 `REAL_PAD_TABLE_CLEARANCE`（默认 `0.004`m，可用同名环境变量覆盖）：
   `pre_close_pad_z = max(pre_close_pad_z, table_height + clear + pad_half_h)`。
2. 真机**跳过**中途残差修正与闭环高度对齐（`if not BACKEND.is_real` 才执行）。
3. `snap_joints` 改 `verify=False`，由管线按步监测停顿；大偏差仍由
   `move_joints` 的跟随误差（`PIPER_FOLLOW_ERR_DEG`）兜底。

### 3.3 撞桌/受阻保护（真机下降逐段监测）

在 `core/grasp_pipeline.py` 两段下降循环里，每步调用本地守卫：
- 读 `BACKEND._last.joints`（驱动器每次 move 后已刷新）计算与上一步的最大关节变化；
- 连续 `REAL_DESCENT_STALL_STEPS`（默认 6）步变化 `< 0.02°` → 判定受阻：
  `raise RuntimeError("下降受阻：关节位置不再变化（疑似顶桌/卡死），已停止并准备回正")`；
- 同步用镜像 `get_gripper_pad_midpoint()` 计算垫底，低于
  `table_height + REAL_PAD_TABLE_CLEARANCE - 1.5mm` → 立即中止。
- 任何中止都抛异常 → `demo_grasp` 退出 → `night_campaign` 的 `home_arm()`
  （已存在）先回正，满足"失败先回正"。

### 3.4 抓前一次对齐判定（禁止抓取中微调）

下降结束、闭合前，真机上直接判定（不修正）：
- 对中误差 `xy_err > 0.010m` → 放弃本次并回正；
- 夹爪闭合方向与工具长轴的垂直偏差 `perpendicular_err > 20°` → 放弃本次并回正。
- 阈值可用 `REAL_PREGRASP_XY_TOL_M` / `REAL_PREGRASP_PERP_TOL_DEG` 覆盖。

### 3.5 速度与入口

- `REAL_ARM_SPEED_DEG_S=6.0` 已生效，不再调整。
- 演示入口仍为单把工具一轮：感知 → IK 预检 → 抓取 → 无论成败回正；
  关闭二次定位/二次抓取（`GRASP_RETRY_ON_DROP=0` 已设）。

## 4. 改动清单（精确到文件/函数）

| 文件 | 位置 | 改动 |
|---|---|---|
| `scripts/real/monitor_app.py` | 新增 `WsFollower(threading.Thread)` | 订阅 WS，state→`_WsState`；camera JPEG→BGR→`fit_panel`；断线重连 |
| 同上 | `MonitorApp.__init__` | `args.follow_ws` 时启动 `WsFollower`，跳过 `RealWorker`/`CameraWorker` |
| 同上 | `_real_motion` / `_on_arm_toggle` | 跟随模式直接拒绝真机运动命令并写日志 |
| 同上 | `main()` | 新增 `--follow-ws`、`--ws-url` |
| `launch/start_monitor_follow.bat` | 新增 | 以 `--follow-ws` 启动监控台 |
| `core/backend.py` | `RealBackend.snap_joints` | `move_joints(..., verify=False)` |
| `core/grasp_pipeline.py` | 高度段 L242-250 | 真机 `REAL_PAD_TABLE_CLEARANCE` 下限 |
| 同上 | 对中/对齐段 L281-324 | 真机跳过残差修正与高度对齐 |
| 同上 | 下降循环 L274-301 | 每步调用 `_real_descent_guard()`；受阻/触底即抛错 |
| 同上 | 下降诊断后 L362-385 | 真机也执行垫底触底保护（原仅仿真） |
| 同上 | 闭合前 L386 前 | 真机抓前对齐判定（xy/垂直偏差） |
| `docs/real-robot/overnight_2026-12-04.md` | 末尾新增 §13 | 记录根因、改动、验证结果 |

## 5. 验证方案

1. `py_compile`：`grasp_pipeline.py`、`backend.py`、`monitor_app.py`。
2. 监控台静态自检：`monitor_app.py --selftest --no-real`（不碰 CAN）。
3. 跟随模式联调（不动臂）：
   - 用内联 Python 起一个假广播（state+camera JPEG），
   - `monitor_app.py --follow-ws --no-real --no-cam` 检查关节文本与相机画面刷新。
4. 总线只读复核：`002B` 六轴≈0、`joint_jump≈0`；确认无残留进程后再开抓取。
5. 单把止血钳真机抓取（用户旁站）：
   - 日志必须出现真机垫底下限、无"高度对齐/对中修正"；
   - 若受阻，日志出现「下降受阻」且随后回正；
   - 无论成功/失败，结束姿态回零、CAN 可再次打开。
6. 抓取结束后复核 `can_scan`：无跳变、无错误码。

## 6. 风险与回退

- 镜像 FK 与真实几何存在数 mm 偏差：因此真机余量 4mm + 抓前判定阈值取 10mm/20°，
  不追求仿真级精度；宁可本轮放弃并回正。
- `verify=False` 后到位精度依赖 `settle`/跟随误差：速度 6°/s 下每步变化小，风险可控；
  若出现"没到位就下一步"，回退为 `verify=True` 并降低步数。
- WS 跟随模式仅供显示；急停仍以抓取进程/物理断电为准（监控台跟随模式下急停按钮
  只记录，不发送指令）——演示前需向用户说明。
