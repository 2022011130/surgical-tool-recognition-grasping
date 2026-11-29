# 项目交接说明（真机迁移 · PiPER）

> **历史快照，不是当前操作指南。** 当前入口见根目录 `HANDOFF.md`，最新真机总账见 `docs/piper_real_robot_handoff.md`。本文保留 2026-11-25 的三相机 SN/内参和真机空载实测；正文中的路径、待办与“当前状态”均属于该日期。

> 生成时间：2026-11-25。给接手的 AI/工程师看，读完这一份即可继续。
> 上一轮共 50 轮对话，本文是压缩后的状态快照。

---

## 1. 目标

把原本面向 **UR5 + Robotiq 85** 的 PyBullet 仿真抓取项目，迁移到真机
**AgileX PiPER 六轴臂 + 平行夹爪**，最终实现：相机看到桌上的手术器械 →
真机趋近 → 下探 → 力闭合夹住 → 抬升。同时保留原 UR5 仿真链路的可回归性。

---

## 2. 硬件与环境

| 项目 | 值 |
|---|---|
| 机械臂 | AgileX PiPER 6-DoF，CAN 2.0B 1 Mbps，DC 24V |
| 末端 | 平行夹爪，行程 **0→100mm**（实测 99.7mm 满行程，跟踪误差约 1.4mm） |
| 相机 | Intel RealSense D435 × 3，经 ORICO USB3 Hub 接入（Hub 必须接 DC 供电） |
| Python | `C:\Users\HP\Miniconda3\envs\pybullet310\python.exe` |
| 测试 | `python -m unittest discover -s tests`（**没有 pytest**） |
| 工作目录 | `d:\robot_project\pybullet_grasp\pybullet_ur5_robotiq` |

### 当前设备状态（交接时）

- 机械臂停在**零点**（全部关节 0°），六轴使能，电压约 23V，温度 34~35℃
- 夹爪停在约 **99.6mm 全开**
- 上次真机动作均为空载验证，无碰撞、无异常

### 三台相机（SN 与实测彩色内参，640×480）

| SN | fx | fy | cx | cy | depth fx |
|---|---|---|---|---|---|
| 262522072447 | 604.18 | 603.04 | 320.14 | 250.29 | 385.06 |
| **263322070776** | **605.35** | **604.22** | **320.76** | **248.40** | 389.23 |
| 263422075784 | 608.65 | 607.66 | 326.42 | 256.23 | 384.79 |

- 三台同时 30fps 取流正常，链路均为 USB 3.2，`depth_scale = 1.000 mm/unit`
- 彩色畸变系数全 0（`inverse_brown_conrady`，**不需要去畸变**）
- `cy≈248~256`，比图像中心 240 偏下 8~16px，**不能按中心假定**
- 已把 `263322070776` 的内参写进 `config/camera.json`
- **三台目前都没对准工作台**，需要人工摆位（见第 6 节）

---

## 3. 已完成

### 3.1 仿真（PiPER 模型）

- `urdf/piper.urdf`：6 轴限位改为真实 **URDF q 空间**范围；补齐夹爪几何
  （`gripper_base=7`、`gripper_left=8`、`gripper_right=9`，prismatic 0~0.05m）
- 纯仿真端到端验收通过：
  - 止血钳 seed7 → **PURE_PHYSICAL**，力闭合 True、打滑 False、滑移 0.04mm
  - 手术刀 seed3 → **PURE_PHYSICAL**，滑移 1.61mm、倾角 4.2°
- UR5 回归基线不变：止血钳 seed7 → PURE_PHYSICAL，滑移 0.51~0.82mm

### 3.2 真机验证（全部空载，均已原路回零）

| 验证项 | 结果 |
|---|---|
| 零点 → 收臂位姿 `[0,60,-120,0,30,0]` | 关节偏差 0.066°，末端与孪生差 **0.3mm** |
| 零点 → 趋近位姿（基座系 ee 410.9/166.9/170.0mm） | 关节 0.086°，位姿 **0.7mm / 0.03°** |
| 下探段（垫高 35mm → 22mm，ee z 120.7 → 107.8） | 关节 ≤0.126°，末端 ≤1.3mm |
| 最低点保持 2s | ee z 漂移 1.6mm（柔性沉降），`arm_status=0` |
| 夹爪回零 / 开合 / 行程 | 闭合 0.2mm，满行程 99.7mm |
| 夹爪力标定 | 见 4.3 |

**结论：DH 参数、关节符号、物理角↔URDF q 换算是正确的，孪生可直接用于真机规划。**

### 3.3 代码修复（本轮）

| 问题 | 修复 |
|---|---|
| 真机安全门被绕过 | `RealBackend` 每段运动后按「实际位移/耗时」回传关节速度给 `on_safety` |
| 下降段每个插值点阻塞（约 90s） | 新增 `snap_joints(refresh=False)`，跳过 0.25s 阻塞读，短保压 20ms |
| 双侧接触伪造 | `contact_sides` 返回 `None`；改用 `force_closure_real()`（扭矩 ≥0.30N·m 且开度 >1.5mm） |
| CAN 反馈中断盲走 | `_pump_checked` 连续 10 拍无帧即抛错并急停 |
| 真实内参污染仿真 | 仿真固定 `fov_y + 图像中心`；真实相机才用配置里的 `fx/fy/cx/cy` |
| 夹爪起点假定 0 | 读不到开度直接拒绝下发 |
| `estop()` 吞异常 | 失败会打印「请立即关闭 24V」 |
| `move_joints` 不校验到位 | 收尾校验 1.0°，超差报错 |
| 真机无接触明细 | `contact_detail` 输出扭矩/开度 |
| 真实图像用仿真掩码 | 新增 `set_robot_mask_source()`，未注册时不遮挡（不再用错的掩码） |
| BGR/RGB 错位 | `RealSenseSource` 内部 `cvtColor`，统一 RGB；**深度对齐到彩色**（`rs.align`） |
| 真机守卫只查一次 | 守卫下沉到 `RealBackend.__init__`，任何入口绕不过 |
| 初始姿态/重置只动孪生 | 新增 `move_arm_to_pose()`，真机走 `backend.move_joints` |
| 抬起/打滑检验绕过执行层 | 抬升/保持走 backend；器械位姿抽象为 `set_tool_tracker()`，无跟踪器时**判未验证失败**而不是假成功 |
| IK 顶腕部限位 | 新增 `flip_orn()`（绕工具轴翻转 180°，数值验证工具轴点积 1.0、开口轴 -1.0） |
| 真机自动重抓不可控 | 真机默认 `GRASP_RETRY_ON_DROP=0` |
| 真机日志只在 stdout | 真机启动自动落盘 `real_data/logs/run_*.log` |
| CAN 掉线 | `_send` 失败重开总线一次再重发，仍失败才急停（反馈中断仍直接急停） |
| 配置不能热重载 | 新增 `camera.reload()` / `perception.reload_camera()` |
| 多相机无法指定 | 新增 `camera.list_cameras()`，`RealSenseSource(serial=...)` 按 SN 绑定 |

**回归**：单测 29/29；仿真端到端与基线逐项一致（滑移 0.82mm、倾角 0.7°、
接触 左1/右4、法向力 13.64/13.67N、峰值角速度 3.0°/s）。

### 3.4 第二轮代码修复（2026-11-25 下午，真机安全 + 工程质量）

> 彻查全仓库后一次性修复，compileall 零错、单测 29/29 全绿。

**真机启动崩溃修复：**

| 问题 | 修复 | 文件 |
|---|---|---|
| `install_run_log()` 里用了 `sys.__stdout__` / `sys.stdout`，但 demo_grasp.py 顶部**没 import sys**，真机启动立刻 NameError | 加一行 `import sys` | `demo_grasp.py L18` |

**B 类 bug / 默认值修正：**

| 问题 | 修复 | 文件 |
|---|---|---|
| `descent_contact_debug(robot, tool_id, tool_type, origin, stage, step, state)` 签名里没有 `spec`，函数体却硬编码 `TOOL_SPECS[tool_type]` —— 隐式依赖模块级全局 | 显式加 `spec` 参数，函数体改用 `spec["parts"]`；两处调用点都在作用域内有 `tool_spec = TOOL_SPECS[tool_type]`，直接传 | `demo_grasp.py L473+` |
| `Piper6DoF.URDF_LIMIT = (-3.1416, 3.1416)` 定义了但从未被任何代码引用（实际限位走 PHYSICAL_LOWER/UPPER） | 删除死代码常量 | `core/robot.py` |
| `SEG_SOURCE = os.environ.get("SEG_SOURCE", "color")` —— 仿真默认 color 正确（B 档分割网络会混淆镊子/手术刀），但**真机默认也 color**，导致金属器械一律漏检 | 加 `_DEFAULT_SEG = "net" if ARM_BACKEND=real else "color"`，真机自动选 net | `core/perception.py L52` |
| `seg_net._width_from_state()` 找不到 e1.0.weight 时静默返回 DEFAULT_WIDTH=16 —— 自定义 w=32 权重会静默退回 16 通道，参数不匹配导致 load_state_dict 报错时信息不清楚 | 找不到时 `warnings.warn` 再回退，提示权重文件名/宽度可能不匹配 | `core/seg_net.py L44+` |

**C 类代码收敛 / 简化：**

| 问题 | 修复 | 文件 |
|---|---|---|
| 按键 G/R/V 三处判断都写 `ord('g') in keys and keys[ord('g')] & p.KEY_WAS_TRIGGERED or ord('G') ...` | 新增 `_key_triggered(char)` helper，6 行 → 1 行 | `demo_grasp.py L1192` |
| `grasp_constraint = None` 在**重置/主抓取前/主抓取兜底**三处散落清理 | 收敛为 `_clear_constraint()` helper（nonlocal grasp_constraint），三处各调一行 | `demo_grasp.py L1179` |
| `motor_temp = int.from_bytes(data[4:5], "big", signed=True)` 写法奇怪（1 字节还 from_bytes） | 加注释说明 0x80-0xFF 表示 -128~-1 过温负报警 | `core/piper_can.py L110` |

**D 类真机安全 + 抓取可靠性（硬防护级改进）：**

| 问题 | 修复 | 文件 |
|---|---|---|
| 真机 `move_joints` / `snap_joints` / `hold_step` **没有任何末端高度检查**——如果程序算出的关节角对应末端在桌面以下，命令会直接发到真机 | RealBackend 新增 `check_ee_on_move`（默认 True）+ `ee_z_lower`（读 SAFETY_Z_MIN=0.02m）+ `_ee_z_from_deg`（孪生 FK）+ `_precheck_ee_z`（低于下限抛 RuntimeError）。三个真机运动入口（`_exec` / `snap_joints` / `hold_step`）全部加预检；hold_step 目标关节角全程不变，只预检第一次 | `core/backend.py L209-L340` |
| `force_closure_real()` 只看**单次瞬时扭矩**——空夹敲桌面、扫过金属面、夹爪合到底都可能产生 >0.30 N·m 的尖峰，被误判成"夹住了" | 改为**有状态累计判定**：内部用 `_closure_stable_since[robot_id]` 存第一次满足瞬时条件的时间戳，当前 tick 满足则累计稳定时长，不满足则清零；返回 True 当且仅当"瞬时条件 + 稳定 ≥ 30ms"。主抓取+重试两套闭合循环全部加 `_reset_closure_stable(robot)` 清零 + 每 5 tick 喂一次判定 | `demo_grasp.py L450-L605` |

### 3.5 新增文件

**真机实操工具（启动入口统一在 `launch/`）：**

| 文件 | 用途 | 启动方式 |
|---|---|---|
| `real_data/rs_viewer.py` + `launch/start_viewer.bat` | 三相机实时预览（`q`/`Esc` 关，`d` 切彩色/深度，`s` 存快照） | 双击 `launch/start_viewer.bat` |
| `real_data/validate_piper_setup.py` | 真机开自检（7 项：环境变量守卫 → CAN 连通 → 六轴使能 → 夹爪开度 → 反馈帧频率 → 安全门开关 → 起始姿态） | `launch/start_setup_check.bat` |
| `launch/start_setup_check.bat` | 一键跑开自检（自动设 `REAL_GRASP_ENABLE=1`、`ROBOT_MODEL=piper`） | 双击 bat |
| `launch/start_real_grasp.bat` | **真机实操一键启动**（设好所有真机环境变量 → 启动 `demo_grasp.py` → 弹输入对话框支持中文自然语言指令） | 双击 bat |
| `camera/<SN>/` | 三台 RealSense 相机的快照存档 | `rs_viewer.py` 存 |
| `logs/run_*.jsonl` | 阶段级 JSON 日志（`GRASP_JSON_LOG=1` 启用） | 自动生成 |

**文本指令层（`core/vla.py`，已接入 `demo_grasp.py` 的 InputDialog）：**

对话框支持中文自然语言，规则 parser 零依赖立即可用；设 `VLA_PARSER=llm` 可启用 LLM 复杂指令：

| 输入示例 | 解析结果 |
|---|---|
| "抓取手术刀" / "手术刀" / "scalpel" | 抓手术刀 |
| "抓取止血钳" / "钳" / "hemostat" | 抓止血钳 |
| "抓取镊子" / "镊" / "forceps" | 抓镊子 |
| "抓取手术刀3次" | + `count=3` |
| "重置" / "reset" | 重置场景 |
| "停止" / "stop" / "急停" | 真机 `backend.estop()` |
| "列出工具" / "list" | 打印当前已识别器械 |

**库模块（不移动，保持 `from core import xxx` 链路）：**

| 文件 | 用途 |
|---|---|
| `core/vla.py` | VLA 指令解析（规则 parser + 可选 LLM） |
| `core/run_logger.py` | 阶段级 JSON 日志基础设施（`RunLogger` 类） |

**scripts/ 目录：**
- `scripts/real/validate_piper_setup.py` 保留为薄 wrapper（`runpy` 执行 `real_data/validate_piper_setup.py`）
- 标定 / 采集 / 检测 / 离线推理 / PiPER 调试脚本已统一迁到 `scripts/real/`，仿真脚本在 `scripts/sim/`

---

## 4. 关键参数与约定

### 4.1 关节角换算

物理角 → URDF q：`q = 物理角 + DH_offset`

| 关节 | offset |
|---|---|
| J1 | 0 |
| J2 | -172.22° |
| J3 | -102.78° |
| J4~J6 | 0 |

URDF q 限位（`urdf/piper.urdf` 里写的值）：
J1 ±2.687、J2 [-3.006, 0.398]、J3 [-4.848, -1.794]、
J4 [-1.745, 1.955]、J5 ±1.309、J6 ±2.967。

物理限位：J1 ±154°、J2 0~195°、J3 -175~0°、J4 -100~112°、J5 ±75°、J6 ±170°。

### 4.2 抓取姿态

`Piper6DoF.grasp_orn(roll, pitch, yaw)` 返回 **`[π, 0, yaw]`**。
含义：世界系工具轴 `(0,0,-1)`，开口轴 `(sin yaw, -cos yaw, 0)`。
符号必须是 `+yaw`（曾经的 `-yaw` 会让开口轴与器械长轴不垂直，夹歪并穿透）。

### 4.3 夹爪阈值（实测标定）

| 参数 | 值 | 依据 |
|---|---|---|
| `GRIP_TOUCH_TORQUE_NM` | 0.30 | 空载自由闭合 p99 0.19 / max 0.225 |
| `GRIP_TORQUE_LIMIT_NM` | 0.65 | 夹 9mm 塑料笔满力峰值 0.53 |
| `GRASP_EFFORT_NM` | 0.50 | effort 0.3 已能夹住 9mm 杆；小于 0.3 推不动手指 |

- 空载扭矩 p50 0.096、p90 0.149、p99 0.189、max 0.225
- **静态保压时扭矩回落到 0.001~0.008**（目标=当前开度就不出力），
  所以接触判断必须在"持续下压"过程中做，不能松手后判
- 环境变量可覆盖：`PIPER_TOUCH_TORQUE_NM` / `PIPER_TORQUE_LIMIT_NM` / `PIPER_GRASP_EFFORT_NM`

### 4.4 其他

- `SIM_APPROACH_HEIGHT`：UR5 0.55 / PiPER **0.32**
- `SIM_LIFT_HEIGHT`：UR5 0.45 / PiPER **0.28**（受 J5 ±75° 限制）
- `PiperGripper.max_opening = 0.10`（100mm，**实测正确**，不是 bug）

---

## 5. 没有做完的（按阻塞关系）

### 5.1 阻塞真机端到端

| # | 缺口 | 现状 |
|---|---|---|
| A0 | **相机未对准工作台**（当前最大瓶颈） | 三台都没摆位 |
| A1 | **基座↔世界坐标对齐** | 目前假设基座在 `(0.15, 0.5, TABLE_HEIGHT)`，真机物理世界里完全错位 |
| A2 | **相机外参（R,t）** | `perception.set_extrinsics()` 已就绪，但没有数值。计划用机械臂自身当标定物：走 4~6 个已知位姿，取指尖 3D + 像素做 SVD |
| A3 | **桌面平面标定** | 真机 `TABLE_HEIGHT` 仍是仿真值 0.15m；真实桌面高度未知，直接影响下探高度 |
| A4 | **器械位姿跟踪**（真机打滑检测） | `set_tool_tracker(fn)` 钩子已留，未实现；无跟踪器时**抬升打滑无法检测**，只能靠视觉重拍 |
| A5 | **真实感知未接通** | `perception.set_source()` 已验证可用；但 `detect_tools()` 的阈值、ROI、深度门限全部基于仿真图像统计，真实光照下需要重调 |
| A6 | **真机抓取力未验证** | effort 0.5 能否抬住金属器械未知（金属摩擦系数更高，应该更稳） |

### 5.2 硬件限制（不是 bug，只能接受或绕开）

| # | 项 | 原因 | 应对 |
|---|---|---|---|
| H1 | 夹爪零位设置 0xAE 固件不生效 | 机械零位稳定在 0.2mm | 已降级为可忽略，不影响使用 |
| H2 | 左右侧接触分辨 | 夹爪只有一个驱动电机，没有分侧传感 | 单侧夹住、夹到桌面、手指顶机械限位可能被判成功——靠 30ms 稳定判定已大幅缓解，但非万能 |
| H3 | 没有硬件急停按钮 | 唯一物理手段是关 24V | 软件急停走 CAN（0x150 [01]），但 CAN 掉线时失效 |
| H4 | CAN 反馈帧频率未知 | 官方手册没给反馈速率 | 驱动层按 100Hz pump，10 拍盲等超时是经验值，现场可能需要调 |

### 5.3 代码遗留 / 待增强

| # | 项 | 优先级 | 说明 |
|---|---|---|---|
| D1 | 驱动层加 `stop_gripper()` 软停原语 | 中 | 目前夹爪要停只有关 effort 或等扭矩限幅——闭合过程中硬停会让夹爪夹着物体保持高扭矩 |
| D2 | 基座自动标定脚本 | 中 | 引导用户摆 4~6 个末端已知位姿 → SVD 解基座 pose → 写回 config，省掉手摆+量尺寸 |
| D3 | 抓取主流程抽到 `core/grasp_flow.py` | 低 | demo_grasp.py 现在 1766 行，UI + 抓取 + 重置 + 验收全耦合，抽出后 demo 只负责 UI |
| D4 | 阶段级 JSON 日志 | 低 | 每阶段输出结构化 JSON（时间戳、IK 耗时、闭合张数、打滑漂移），回归对比时 grep 一下就有表格 |
| D5 | 梯形速度曲线插值 | 低 | 真机 `move_joints` 用线性插值（起始加速度无穷大），梯形曲线更符合物理、减少伺服冲击 |

### 5.4 能力限制（不是缺陷）

- J5 ±75° → 垫片抬升上限约 0.30m
- 器械 yaw≈0°（±10° 窗口）需 J6=180° 超 ±170°；已有 `flip_orn()` 兜底
- 真机 5°/s 限速，一次完整抓取节拍较长

---

## 6. 需要用户做的物理动作

1. 把 `263322070776` 镜头朝下对准工作台，画面里同时看到：机械臂底座、夹爪、放器械的桌面区域
2. 确认 ORICO Hub 的 DC 电源适配器已插到插座
3. 桌上放一把器械（或先用塑料笔替代，链路完全一样）

---

## 7. 真机安全规程（用户明确要求，必须遵守）

> 用户原话：「你要更新什么，你提前跟我说一下，是要动 tare 里的代码，还是运行什么程序，
> 如果要动真实的机械臂的话，你先跟我说一下，并且给我一个强制暂停的按钮，我怕损坏机械臂」

固定流程：

1. 先做**孪生预演**，算出关节角与限位余量
2. 真机末端 Z **< SAFETY_Z_MIN（默认 0.02m）会被 RealBackend._precheck_ee_z 自动拦截**——命令还没发出去就抛 RuntimeError
3. 说明**动作内容 + 急停方式**，再动手
4. 限速 **3~5°/s**、100Hz 下发、跟随误差 >3° 自动急停、硬超时
5. 对比 CAN 回报位姿与孪生 FK
6. **原路返回零点**

急停手段：

- 软件：`Ctrl+C`（驱动会发 `0x150 [01]` 急停）
- 物理：直接关 24V 电源
- 注意：运动期间**不要打开上位机**，会抢占 USB-CAN

真机安全门清单（3 层守卫）：

| 层 | 守卫 | 触发 |
|---|---|---|
| 1 | `REAL_GRASP_ENABLE=1` | `RealBackend.__init__` 缺失直接抛，绕不过 |
| 2 | `_precheck_ee_z` 预检末端 Z | 每次 `_exec`/`snap_joints`/首次 `hold_step` 调用 |
| 3 | `on_safety` 关节速度回传 | 每段运动后"位移/耗时"近似 |
| 4 | 30ms 稳定接触判定 | 防止瞬时扭矩尖峰被误判 |

---

## 8. 常用命令

```powershell
# 单测
& "C:\Users\HP\Miniconda3\envs\pybullet310\python.exe" -m unittest discover -s tests

# 无头仿真端到端（止血钳 seed7）
$env:AUTO_GRASP="1"; $env:DEMO_DIRECT="1"; $env:GRASP_SEED="7"; $env:GRASP_ALLOW_CONSTRAINT="0"
& "C:\Users\HP\Miniconda3\envs\pybullet310\python.exe" -u demo_grasp.py

# 三相机预览
d:\robot_project\pybullet_grasp\pybullet_ur5_robotiq\launch\start_viewer.bat

# 真机（必须先设置所有守卫）
$env:ARM_BACKEND="real"; $env:ROBOT_MODEL="piper"; $env:REAL_GRASP_ENABLE="1"
```

---

## 9. 已知坑（踩过的）

1. **PyBullet IK** 的 `lowerLimits/upperLimits/jointRanges/restPoses` 必须覆盖**全部**关节，只传 6 个会退化
2. **Bullet 会把超出 URDF limit 的关节顶回去**：曾因 J3 限位写成 ±π 导致整臂下坠 70mm
3. `getLinkState()[0]` 返回的是 **link CoM**；PiPER 指垫 CoM 各向内偏 6mm，所以「垫距」读数比真实内表面大 12mm（仅影响诊断显示）
4. 夹爪静态保压扭矩≈0，接触判断必须在运动中做
5. `cmd.exe` 不认 LF 换行的 `.bat`，必须 CRLF（`real_data/start_viewer.bat` 已修）
6. `.bat` 双击窗口一闪而过时，先看文件换行再怀疑 Python 路径

---

## 10. 建议的下一步顺序

1. **相机对准工作台**（用户物理动作，当前最大瓶颈）→ 确认视野覆盖：机械臂底座 + 夹爪 + 桌面放器械区域
2. 用 `real_data/rs_viewer.py` 拍一帧，存快照到 `real_data/camera/<SN>/`
3. **基座↔世界坐标对齐**（A1）：量一下机械臂底座中心到桌面两个已知点的物理距离 + 相机画面像素，解 4 点约束写回 `config/camera.json` 里新的 base_offset 字段
4. **相机外参标定**（A2）：用机械臂自身当标定物走 4~6 个已知位姿（机械臂末端有已知世界坐标），取指尖 + 像素做 SVD → `perception.set_extrinsics(R, t)`
5. **桌面平面拟合**（A3）：相机拍桌面 → 深度图拟合平面 → 更新真机 `TABLE_HEIGHT`
6. **用塑料笔跑第一次真机端到端**（A6 抓取力验证）—— 整条链路第一次同时走真实感知 + 真机运动 + 力闭合
7. 通过后再换手术器械 → **A5 真实光照阈值调参**（金属反光/深度空洞可能打碎分割掩膜）
8. 最后补 D 类增强：`stop_gripper()` 软停、基座自动标定脚本、阶段级 JSON 日志
