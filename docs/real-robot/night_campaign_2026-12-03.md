# 通宵自主抓取调试记录（2026-12-03 夜）

> 用户离床休息，授权整夜自主调试真机。目标：对放在绿色本子上的**止血钳 / 手术刀 / 组织镊**
> 各做**多轮试抓取**，把识别、抓取、夹爪力（扭矩/开度）都测出来，所有成功/失败/调参全部留档。
> 真实机械臂与相机整夜不断电。

---

## 0. 硬件与坐标（整夜固定）

| 项 | 值 |
|---|---|
| 目标臂（唯一驱动） | USB-CAN `002B004A4648570220393831:0`（1/3 号臂） |
| 严禁驱动 | `0041001B4648571220363032`（2/4 号臂，不在视野） |
| 相机 | RealSense D435 SN `263322070776` |
| 世界系 | PiPER 基座系，`+z` 向上 |
| 工作面 | 绿色本子重标定：`table_height ≈ -0.00107 m`，倾斜 0.67°（已备份原棋盘格标定至 `real_data/calib/backup_pre_demo_greenpad/`） |
| 安全 | fail-closed：低速 1°/s、无自动重试、无约束兜底；`GRASP_ALLOW_CONSTRAINT=0`、`GRASP_RETRY_ON_DROP=0` |

PiPER 物理关节限位（`urdf_q_to_physical` 后）：J0[-154,154] J1[0,195] J2[-175,0] J3[-100,112] J4[-75,75] J5[-170,170]。

---

## 1. 此前未记录的背景与交接（补档）

### 1.1 现场状态交接
- 目标臂已由 `scripts/real/piper_home.py` 回正到 `[0,0,0,0,0,0]`，夹爪 39.4mm，`motion=0 err=0`，无 `real_data/ESTOP`。
- 工作面从棋盘格纸面改为**绿色本子**并重新拟合桌面平面（见上）。长期标定目标（恢复棋盘格独立标定）暂时搁置，先跑通演示流程。

### 1.2 已完成的代码/脚本改动（本轮，此前未写档）

1. **`core/piper_driver.py`** — 到位与超时容忍改为环境变量可配：
   - `SETTLE_TOL_DEG = PIPER_SETTLE_TOL_DEG`（原硬编码 1.0°）
   - `PIPER_MOVE_TIMEOUT_MAX_S`：`>0` 时在 `move_joints` 内封顶 `timeout = min(timeout, MOVE_TIMEOUT_MAX_S)`。
   - 原因：130° 趋近在 1°/s 下行程+稳定需 ~130s，原封顶 150s 太接近，导致中途被切（停在 J2=106° vs 目标 ~130°），判“运动超时”。

2. **`core/open_vocab.py`** — 修复多工具检测串扰：
   - `OPEN_VOCAB_ALL_CLASSES=1` 时，GDINO 用**区分性多短语**一次性检测三类（scalpel=深色柄+刀片；hemostat=双指环+带齿杆；forceps=细长无环镊），并设 `want_key=None`。
   - 原来单 query 每类都返回同一个主导物体，完全串扰。
   - 阈值 0.25 时：scalpel ~0.60（100%）、hemostat ~0.39（100%）、forceps **0%**。

3. **组织镊（forceps）必须用 `SEG_SOURCE=net`**：
   - GDINO-tiny 对细长组织镊在阈值 0.10~0.35 间**始终不出框**。
   - `seg_net` 稳定检出（conf ~0.85，100%/帧），但会标软标签 `FAIL_LENGTH_ABNORMAL`（感知长度 ~70mm，掩码截断，工具仍返回）。
   - 同场景下 net **不**检出 hemostat/scalpel，所以**每工具必须指定感知源**：hemostat/scalpel→open-vocab，forceps→net。

4. **止血钳抓取点钳杆修正** `PERCEPTION_HEMOSTAT_DOUBLE_SHAFT=1`：把抓取点从宽指环质心沿长轴偏移 ~22–32mm 到钳杆上（方向随 yaw 自动取号）。

5. **趋近高度是绝对末端 z**：管线日志打印 `target=(x,y,0.130)` 即 `SIM_APPROACH_HEIGHT` 为**绝对 EE z**，不是 `gz+offset`。`night_ik_check.py` 按绝对高度求解。

6. **`scripts/real/night_perception.py`**（新建）：纯相机、不碰 CAN。多帧扫三类，输出 `perception_<tool>.json` + 叠加 PNG + `perception_all.json` 到 `$NIGHT_DIR/perception/`。

7. **`scripts/real/night_ik_check.py`**（新建）：sim-only IK 预检。读 `$PERCEPTION_JSON` 目标均值位姿，在 `$APPROACH_HEIGHT`（绝对）求两 flip 解，打印 `IK_RESULT_JSON {...}`，exit 0=ok / 2=无解 / 3=余量不足。

8. **`scripts/real/piper_home.py`** 默认 `channel=0` 曾驱动错误臂 → 已改为读 `PIPER_CAN_CHANNEL` 环境变量。非 tty 下会 `input()` 卡住，需 `yes | python piper_home.py` 喂确认。

### 1.3 可达性扫掠（绝对趋近高 h）
- 止血钳钳杆修正目标 `(0.340,-0.282)`：h=0.12 余量 14°，0.13 ~12°，0.16 7°，0.18 3°，≥0.20 无解。
- 组织镊 `(0.346,-0.282, yaw -89°)`：h=0.12 余量 13°，0.13 ~10°，0.16 6°，0.18 3°，≥0.20 无解。
- 手术刀 `(0.242,-0.266)`：余量充足。
- 选定基线 `SIM_APPROACH_HEIGHT=0.13` 对三者都安全；失败把工具推远后用 0.16/0.18 兜底。

### 1.4 已解决的错误清单（不再重复）
- `piper_home.py` EOFError（非 tty）→ 喂 `yes`。
- open-vocab 单 query 串扰 → 多短语 `OPEN_VOCAB_ALL_CLASSES`。
- forceps 对 open-vocab 不可见 → `SEG_SOURCE=net`。
- `night_ik_check.py` TypeError（存了 float 又下标）→ 存完整 joint-state 元组。
- `night_perception.py` 嵌套 f-string SyntaxError → 改 `%` 打印。
- 趋近运动超时 → `PIPER_MOVE_TIMEOUT_MAX_S` 提到 240。
- 感知单帧漏检（hemostat 阈值 0.30=83%）→ 降到 **0.25**（100%）。
- 速度显示误导：`速度 5.0°/s` 是驱动默认上限，实际运动速度是 `REAL_ARM_SPEED_DEG_S=1.0`。

---

## 2. 今晚里程碑：首次真机全流程跑通

### 2.1 修复 `real_table_height_at` NameError
- 第二轮真实抓取（`run_20261203_223059`）趋近**成功走完**，进入阶段 2 下降时崩溃：
  `NameError: name 'camera' is not defined`（`demo_grasp.py:real_table_height_at` 调用了未导入的 `camera`）。
- 修复：在函数内 `from core import camera`。崩溃发生在下降前，臂安全停在趋近位，回正。

### 2.2 首次端到端完成（趋近→下降→闭合→抬升）
`real_data/logs/run_20261203_224459.log`，止血钳：
- 识别：hemostat 分数 0.399，钳杆修正 -25mm，目标 `(0.364,-0.312,0.036)`。
- 趋近 `target=(0.364,-0.312,0.130)` 完成；下降到垫位，对中误差 0.9mm。
- 闭合：夹爪开度 28mm → 5.1mm 走完，但**扭矩始终无稳态上升**（基线 ~0.08，最高瞬时 0.39，从未稳定 ≥30ms 达 0.30 阈值），`过盈 = -9.1mm`（垫距 17.1mm > 工具宽 8mm）。
- 抬升：相对漂移 23.5mm，感知长度偏短 74mm → 判 `FAIL_SLIP`。
- **结论：手指根本没碰到工具，闭在了空气里**。XY 对中良好（0.9mm），问题在 Z 向——手指闭合位置高于工具。

### 2.3 后续尝试被工具位移阻塞
下一轮（`SIM_PAD_CLEARANCE` 降到 0、`PIPER_TOUCH_TORQUE_NM` 降到 0.18）趋近 IK 直接无解：上一轮的失败抓取把止血钳从 `(0.364,-0.312)` 推到了 `(0.378,-0.332)`（外移 ~5cm），0.13m 高度够不到。
→ 证明**失败抓取会碰移工具**，通宵编排必须：(a) 多高度 IK 兜底，(b) 连续失败达上限即停该工具（避免越推越远）。

---

## 3. 通宵编排器

文件：[scripts/real/night_campaign.py](../../scripts/real/night_campaign.py)

每轮 / 每工具：
1. `night_perception.py` 感知预检 → 要求 `detection_rate ≥ 0.8` 且 xy 位置标准差 ≤ 6mm，否则记 `NO_DETECT`/`PERC_UNSTABLE`，**不运动**。
2. `night_ik_check.py` 在高度 `[0.13, 0.16, 0.18]` 上多高度预检 → 选余量最大且 ≥2° 的高度；全失败记 `IK_FAIL`，不运动。
3. `demo_grasp.py` 真机抓取子进程（超时 600s，per-tool 感知源与参数）。
4. `can_scan` 只读核对（`err=0 motion=0`）+ `piper_home.py` 回正。
5. 解析最新 `run_*.log`：`[验收结果]`、闭合段扭矩峰/均值、最终开度、滑移量。
6. 追加一行到现场日志表（见第 4 节）。

**安全停机**：`real_data/ESTOP` 存在 / CAN err≠0 / 同工具连续失败 ≥3 / 总尝试 ≥24 → 停。

**失败自适应（保守，不提速不放宽限位）**：
- `FAIL_SLIP` → 下轮 `PIPER_TOUCH_TORQUE_NM −0.03`（下限 0.10）、`SIM_PAD_CLEARANCE −0.001`（下限 0.0）。
- `NO_DETECT` → 下轮 `OPEN_VOCAB_MIN_SCORE −0.02`（下限 0.22）。
- 每工具：成功 3 次或失败 6 次即停该工具。

**力测量口径**：真机无力/六维传感器，夹爪力由驱动反馈的**夹爪扭矩（N·m）**与**开度（mm）**表征。每次抓取记录闭合段扭矩峰值、均值与最终开度；夹住 9mm 杆的标定参考（`core/backend.py`）：effort 0.3→峰 0.32 N·m，effort 0.5→峰 0.53 N·m，停位 8.0–8.2mm。

---

### 3.1 首轮编排运行（tag 20261203_231230）观察与修正

首轮实跑暴露 4 个问题，均已修正：

1. **子进程清理挂死**：`demo_grasp.py` 在打印 `[验收结果]`/`[退出]` 后卡在收尾（占住 CAN/相机），
   导致父进程阻塞、回正无法执行。改为 `Popen` + 输出落盘 + 看门狗：出现终止标记后超过
   `NIGHT_TERMINAL_GRACE_S`（20s）即强制结束，再回正。
2. **垫底余量过高（空夹根因）**：`SIM_PAD_CLEARANCE=0.003` 加上 IK 残差后，实际垫底在工具上
   表面之上约 0.7mm，夹爪从工具上方闭合（开度 28→5.1mm 无扭矩、`过盈=-9.1mm`）。
   默认改为 **0.001**，`FAIL_SLIP` 继续下调至 0。
3. **止血钳抓取点被推出可达域**：钳杆修正实测 −25/−32/−47mm，而该工具已被推到
   `(0.378,−0.310)`，向 −y 再走 45mm 即 `y≈−0.355`，各高度均无 IK。两处修正：
   - `demo_grasp.py` 增加 `PERCEPTION_SHAFT_MAX_M`（默认 0.12 不改变行为），止血钳设 **0.03**；
   - `night_ik_check.py` 支持 `IK_AXIS_OFFSETS_M`：对沿长轴多偏移点都要求可达，取最小余量。
   实测：偏移 0/−30mm 时，h=0.10 余量 3.06°（可用），h≥0.12 无解 → 止血钳应走 **h=0.10**。
   （垫底≈接近高度−25mm，0.10m 时垫底仍高于桌面约 43mm，安全。）
4. **预检失败被误当成运动失败**：原来 IK_FAIL/NO_DETECT 也计入「连续 3 次即跳过」。改为
   预检失败单独计 `TOOL_MAX_PREMC_FAIL=4`，只有真正运动后的失败才计入连续失败上限。
5. **组织镊单一感知源**：`net` 本轮 5 帧 0 检出。改为 forceps 预检依次尝试 `net` → `open-vocab`，
   取先通过者，并让实抓沿用该源。

> 另注：首轮编排运行未产生任何运动失败样本表行（首条即趋近 IK 无解、无运动），已确认
> 失败抓取会把止血钳推远（0.364,−0.312 → 0.378,−0.310），故收紧运动失败上限。

## 4. 现场逐次日志（实时追加）

实时表由编排器写入：`real_data/night/<tag>/night_campaign_log.md`（每次抓取追加一行）与同目录 `.jsonl`。
当前 tag / 目录以编排器启动时刻为准，运行后可在该表查看全部尝试。

| 时间 | 工具 | 轮 | 趋近高(m) | 检出阈值 | torque阈 | clearance | 检出率 | xyσ(mm) | IK余量(°) | 结果 | 扭矩峰(N·m) | 最终开度(mm) | 日志 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

> 本表为模板，实际逐次记录见 `real_data/night/<tag>/night_campaign_log.md`。

---

## 5. 待用户晨起确认
- 是否有工具被推到视野外 / 工作区外（连续 IK_FAIL 的工具需人工复位）。
- 绿色本子是否被夹爪戳变形（影响 z 标定）。
- 若出现 `SUCCESS`，复核抬升后工具确实离地、无滑移。

---

## 6. 凌晨阻塞：002B 总线双臂反馈 ID 冲突（硬阻塞，需用户晨起处理）

**结论先行**：通宵抓取在凌晨被一个**硬件总线问题**硬阻塞，已主动 fail-closed 停机；臂经相机目视确认**物理安全、未碰撞、无下垂**。问题不在抓取算法，而在 `002B` 这条 CAN 总线上有**两台控制器**用**相同的反馈 CAN ID** 同时广播，导致驱动读到的关节反馈在两台臂之间反复跳变，`core/piper_driver.py` 的安全检查（`_check_feedback`，关节逐帧跳变 >5° 即中止）正确地拒绝了一切运动。命令帧 ID 同样共享，因此**任何运动指令都会同时下达到两台臂**，软件无法安全隔离，必须做物理总线隔离。

### 6.1 时间线（本节，~00:10–00:40）

1. 开机后目标臂 `002B` 反馈干净（单台广播），`[-45.3, 118.7, -77.4, 0, 49.2, 58.0]`，`ctrl_mode=1` 全使能。运行 `piper_enable.py --action enable` 确认六轴使能位 `[1,1,1,1,1,1]`、最大漂移 0°。
2. 运行 `piper_home.py` 回正：在第一步「J4/J5/J6 回零」即失败，`rc=5 跟随误差 3.00° 超限`。但紧接的只读 `can_scan` 显示目标臂关节**完全没变**（仍在原位）——说明驱动读到的反馈不是目标臂的真实位置。
3. 写 `test_small_move.py` 想做单关节微移诊断：`enable()` 内部 `read()` 直接抛 `关节反馈逐帧跳变 117.8°（J2）`。目标臂 J2=118.7°，另一台臂 J2=0°，117.8° 正是两者之差 → **确认总线混入了第二台臂的反馈帧**。
4. 此后目标臂控制器进入 `ctrl_mode=0`（待机）、全 `motor_status=0x00`（未使能），且第二台节点持续广播。

### 6.2 证据（全部只读，未发运动指令）

诊断脚本位于现场目录 `real_data/diagnostics/2026-12-03_post_failure/`（该目录为本地现场数据，不入库）：

- **`bus_cluster.py`**（10s 被动采样）：002B 上出现 **6 种混合姿态**，每种各约 2000 帧。根因是两台臂各自用 3 帧（0x2A5=J1J2、0x2A6=J3J4、0x2A7=J5J6）广播，帧在总线上交错，`PiperState` 拼成混合值。两台臂的真实姿态大致为：
  - 臂 X ≈ `[-45, 133, -103, -1, 75, 58]`（与目标臂原姿态 J1/J6 一致，疑似目标臂使能丢失后下垂/停位）
  - 臂 Y ≈ `[-32, 190, -173, -100, 63, 82]`（第二台节点）
  - `joint_jump=99.48°`（J4），远高于 5° 中止阈值。
- **`bus_device_discriminator.py`**：夹爪（0x2A8）出现**两组不同开度** 39mm / 40mm，扭矩分别约 −0.07 N·m / +0.26 N·m → **两台带夹爪的臂**；状态帧（0x2A1）两组（一组 `motion=0`，一组 `motion=1`）；驱动状态 0x261–0x266 的 `byte5` 全为 `0x00` → 两台臂当前都**未使能**。
- 等待 60s 后复扫，`joint_jump` 仍为 99.48° → 污染**持续存在**，不是瞬态。
- **相机目视**：`real_data/diagnostics/2026-12-03_post_failure/arm_snapshot.png`（本地现场数据，间隔数分钟拍两张完全一致）：目标臂悬停在绿色本子上方，工具（组织镊、剪刀状器械在本子上，手术刀在桌面）在位，**无碰撞、无下垂**。

> 注意：`0041`（2/4 号臂）在自己独立的适配器/总线上，反馈始终干净 `[3.8, 0, -5.3, ...]`，**未被触碰**。冲突发生在 `002B` 这条总线内部（目标臂 + 一台未知第二节点）。

### 6.3 为什么是硬阻塞（软件无法绕开）

PiPER 协议的**反馈帧 ID（0x2A1–0x2A8）与命令帧 ID（0x155/0x156/0x157 关节、0x471 使能）都不带设备地址**，两台臂共享同一组 ID。后果：

- 读反馈：`PiperState` 无法区分某帧来自哪台臂 → 跳变 → 驱动中止（这是正确的安全行为）。
- 发命令：CAN 是广播介质，任何处于「CAN 控制模式 + 使能」的节点都会执行 → 同时动两台臂 → 有碰撞风险。

软件能做的只有「检测到跳变就停机」（已加，见 6.4），不能把两台臂在软件上分开。**必须物理隔离**：把第二台节点从 `002B` 总线拔下 / 断电，或为两台臂分配不同 CAN ID 基址（需厂方工具）。

### 6.4 已完成的代码修复（为总线隔离后立即恢复运行做准备）

[scripts/real/night_campaign.py](../../scripts/real/night_campaign.py)（`py_compile` 通过）：

1. **看门狗根因 bug 修复**（导致 run2 子进程挂死 600s 的真因）：原代码 `lf.seek(0, SEEK_END)` 后立即 `lf.read()`，文件指针已在 EOF，`tail` 恒为 `""`，终止标记 `[验收结果]`/`[退出]` 从未被检测到。新增 `read_tail()` 正确读末尾，并**同时监测子进程 stdout 文件**（`grasp_stdout_<tool>_r<n>.log`，`PYTHONUNBUFFERED=1` 保证即刷，最可靠）与 `run_*.log`。
2. **`home` 失败必须终止整场**：原 `break` 只跳出内层 `for tool`，外层 `while` 因 `progressed=True` 继续跑感知轮（run2 就是这样空转）。加顶层 `halt` 标志，`home` 失败 / CAN 异常 / 总线跳变 → `halt=True` 并退出 `while`。
3. **异常后恢复使能**：新增 `recover_arm()`（调 `piper_enable.py --action enable`，只发配置帧不发运动）。`home` 失败时先 `recover_arm()` 再重试 `home` 一次，仍失败才停机——解决软件急停禁用关节后 `home` 直接 `rc=4/5` 的问题。
4. **总线冲突快速停机**：`can_status()` 现解析 `can_scan` 输出的 `joint=...` 跳变值；`joint_jump > 5°` 即判「同总线第二台臂反馈 ID 冲突」立即 `halt`，不再在 `motion=1` 上死等。

### 6.5 当前停机状态（用户晨起前）

- 目标臂 `002B`：控制器处于待机/未使能（受总线污染影响，状态读数不可全信），但**相机目视确认物理姿态稳定、未碰撞、未下垂**，留在绿色本子上方的悬停位。
- `0041`（2/4 号臂）：未驱动，反馈干净。
- 未再发任何运动指令；通宵编排器**未启动**（启动即会因总线跳变安全停机，无意义）。

### 6.6 用户晨起恢复步骤（按序）

1. **物理隔离 002B 总线上的第二台节点**：找到接在 `002B` 适配器这条 CAN 线上的第二台机械臂/设备，**拔下其 CAN 或断电**（目标臂 `002B` 保持上电）。若不确定哪台是第二节点，可观察：隔离后 `python can_scan.py` 应只显示 `002B` 一组干净关节、`joint_jump < 1°`。
2. 隔离后只读核对：`can_scan` 显示 `002B` 的 `err=0x0`、`joint_jump` 很小、关节为单一稳定值。
3. 恢复目标臂使能并回正：`piper_enable.py --action enable --channel 002B004A4648570220393831:0 --yes` → `piper_home.py`（喂 `yes`，设 `PIPER_CAN_CHANNEL`）。
4. 复位工作区工具到绿色本子中央（止血钳/手术刀可能已被推偏；组织镊 net 夜间 0 检出，晨起也需检查光照/ROI）。
5. 启动编排器（`dangerouslyDisableSandbox: true`，`NIGHT_MAX_ATTEMPTS=24` 等），逐次记录会写入新 tag 的 `real_data/night/<tag>/night_campaign_log.md`。

> 若无法物理隔离第二节点，则今晚的抓取目标只能暂停，待厂方为两台臂分配独立 CAN ID 基址后再恢复。

### 6.7 附带：组织镊感知夜间诊断（相机只读，不碰臂）

趁总线阻塞无法运动，用 `night_perception.py`（`REAL_GRASP_ENABLE=0`）复查了感知，结论：

- **open-vocab**（阈值 0.25，`OPEN_VOCAB_ALL_CLASSES=1`）：`scalpel` 100% 检出但 5 帧里有 1 帧位置跳到 `(0.310,−0.407)`（偏离主检出 51mm）→ `xy_std≈51mm`，会被编排器判 `PERC_UNSTABLE`；`hemostat` 100% 检出且稳定（`xy_std≈0.26mm`，位姿 `(0.297,−0.307)`）。scalpel 的离群帧疑似**机械臂本体在视野内**造成的误检。
- **forceps**：`net` 与 `open-vocab` **均 0 检出**。`net` 只产出面积 24–102px 的碎片（全部因 `<120px` 被跳过），且从不出现 `cls=forceps`；`open-vocab` 完全无框。结合相机快照（机械臂占据前景、部分遮挡工作区），怀疑是**臂遮挡 + 夜间光照**导致组织镊分割失效。此前（臂在他位、白天光照）`net` 曾以 conf~0.85 稳定检出。
- 相机快照：`real_data/night/debug_forceps/perception/raw_frame.png` 与 `real_data/diagnostics/2026-12-03_post_failure/arm_snapshot.png`。
- 晨起建议：臂回正移出视野、恢复光照后，先单独跑 `night_perception.py` 确认 forceps 被 `net` 检出（若仍不行，检查 ROI / 深度 z 范围 / 工具是否被推到视野外），再启动编排器。
