# PiPER 真机完整启动操作指南（二次上机版）

> **读者**：操作机械臂的同学（现场负责人 + 操作者各 1 人）
> **前提**：仓库代码已全部就位（本次改动已合入）、相机位置已调好、CAN 适配器已插、D435 已接 USB3
> **耗时**：标定 2~3h（首次），之后启动 demo_grasp 约 5 分钟
> **参考**：核对清单见 [preflight_checklist.md](preflight_checklist.md)，标定 SOP 底层细节见 [calibration/real_calibration.md](../calibration/real_calibration.md)

---

## 0. 物理安全（**进入现场前**，任何人不能跳过）

> 这是**操作机械臂之前**必须由现场负责人逐项确认的环节，和代码/脚本无关。

| # | 确认项 | 状态 | 备注 |
|---|--------|------|------|
| 1 | 物理急停按钮**能触达**（伸手可及，无遮挡） | ☐ | 按下后机械臂断电 |
| 2 | 24V 电源线**能拔**（知道断电方式） | ☐ | 硬兜底 |
| 3 | 工作空间**清场**（桌面无杂物、手/身体不进机械臂活动范围） | ☐ | 机械臂摆动半径内无人 |
| 4 | 机械臂当前姿态**离物理限位 > 3°** | ☐ | 手动挪到中间位；demo_grasp 启动后 healthcheck 第 6 步会复核 |
| 5 | 夹持力上限已由现场负责人签字确认 | ☐ | 默认 6N；不能随意加大 |
| 6 | 操作者身旁有第二人（急停监护人） | ☐ | 单人不行 |
| 7 | 机械臂空载（无器械、无夹具） | ☐ | 标定和自检阶段必须空载 |

---

## 1. 准备工作（真机电脑上）

### 1.1 Python 环境

```powershell
# 仓库 README 写的 Python 3.10+；conda 虚拟环境已配好直接用
python --version   # 应输出 Python 3.10.x 或以上
```

### 1.2 pip 依赖（新增 **websockets**，上次没有）

```powershell
# 一次性装齐；healthcheck.py 第 4 步会单独扫 websockets
pip install numpy scipy opencv-python python-can pyrealsense2 websockets pybullet
```

> 真机电脑如果没装 RealSense 驱动：D435 插上 USB3 后设备管理器应该能看到；`python scripts/real/rs_viewer.py` 能看到画面就 OK。healthcheck 第 3 步会验证。

### 1.3 代码版本

```powershell
# 如果仓库在真机电脑上是 git clone 的：
git pull
git log --oneline -5          # 确认有 "runtime_broadcast" / "calibration_check" / "piper_driver STABLE" 等关键字
# 如果是拷过去的：跳过，只要文件都在就行
```

### 1.4 网络

- 真机电脑和**你操作的手机/另一台电脑**在**同一局域网**（Wi-Fi 或有线）
- 真机电脑的 IPv4 记下（`ipconfig` → IPv4）：**____________**（后面填）

---

## 2. 一键预检（真机电脑上，PowerShell 7+）

```powershell
cd D:\robot_project\pybullet_grasp\pybullet_ur5_robotiq    # 你的路径

# 完整版（需要 CAN + 相机已插）
.\scripts\real\preflight.ps1

# 如果 CAN/相机还没插好，先跑离线版（只查依赖和标定门禁）
.\scripts\real\preflight.ps1 -SkipCalib
```

输出类似：
```
[1/4] Python 依赖检查
  ✅ numpy
  ✅ scipy
  ❌ websockets     ← 如果看到这个，去补装 pip install websockets
...
[3/4] 真机硬件自检  ← 这步会打开 CAN 和 RealSense
  ✓ CAN 适配器枚举    ok
  ✓ 关节反馈完整      ok
  ✓ RealSense 打开+取帧  ok
  ✓ 夹爪空载开合       ok (80→10→80mm)
  ✓ 当前关节距限位边界 ok
  ✓ websockets 包     ok
  ❌ 标定门禁         fail errors=3  ← 大概率（第二次上机还没标定）
[4/4] 启动命令速查
```

退出码 `0` = 全过；非零 = 有阻塞项，按 ❌ 逐条修。

> **重要**：healthcheck.py 默认**不动机械臂**。只有显式传 `--with-motion` 才会做极小幅度自检。夹爪 dry-run 空载开合是安全的（speed=0.5，空载），但如果夹爪空载 10mm 时顶到法兰，那是机械零位标定问题，现场负责人确认是否跳过。

---

## 3. 标定闭环（标定 FAIL 才需要）

`preflight.ps1` 标红 `❌ 标定门禁` 说明 `config/calibration.json` 里三份标定**有残差超限或未填**。
跑下面这个一键脚本（**全程只读 CAN 反馈 + 相机取流，不发运动指令**）：

```powershell
# Phase 0→4 依次交互执行（每个阶段开始会问"准备好了吗？"）
.\scripts\real\run_calibration.ps1

# 只跑离线预检（无硬件也能跑；第 1 步）
.\scripts\real\run_calibration.ps1 -Phase 0

# 只跑相机外参（相机插好后开始）
.\scripts\real\run_calibration.ps1 -Phase 1

# 标定失败对照 → calibration/calibration_failure_guide.md
```

### Phase 流程（和脚本输出对齐）

| Phase | 内容 | 谁来做 | 耗时 | 产出物 |
|-------|------|--------|------|--------|
| **0** | 标定数学自检（合成数据） + 真机 dry-run + 当前标定状态 | 机器 | 1min | 终端输出 |
| **1** | 相机外参：交互采集 12-20 组世界坐标 ↔ 像素点 → 求解 | 机器交互 + 人手托标定点 | 30-60min | `real_data/calib/cam_pts.npz` + `config/calib_camera.json` |
| **2** | 桌面平面：框选桌面 ROI → 连拍 → 反投影世界系 → 平面拟合 | 机器交互 | 10-20min | `real_data/calib/table.npz` + `config/calib_table.json` |
| **3** | 基座对齐：机械臂手拖到 ≥10 个点位（脚本只读 CAN 不发运动）→ 相机看标记物 → 求解 | 人手拖臂 + 机器交互 | 30-60min | `real_data/calib/base_world.npz` + `config/calib_base.json` |
| **4** | 人工把 Phase 1-3 结果抄进 `config/calibration.json`（改 `_status=done`）→ 门禁校验 → setup 自检 → 健康检查 | 人手动改文件 + 机器验收 | 5-10min | 全部 PASS |

### Phase 1-3 模式说明（收集模板 → 人工执行 → 机器裁定）

- **模板收集**：脚本打开相机，等你点 / 输入 / 按键
- **人工执行**：你手拖机械臂 / 托标记物到指定位置 / 在窗口点击
- **机器裁定**：Python 求解器输出残差 / 行列式 / RMSE

不要调阈值放行。标红 = 回去重采，不是调小阈值。

### Phase 4 收尾（**必须手动**）

`run_calibration.ps1` 只跑命令行求解器，**不会自动合并三份 JSON 进 calibration.json**。
这一步必须人手动做：

```
1. 打开 config/calibration.json（VS Code 或记事本）
2. 把 Phase 1 的 calib_camera.json 内容 → 拷进 camera_extrinsics 字段
3. 把 Phase 2 的 calib_table.json 内容 → 拷进 table 字段
4. 把 Phase 3 的 calib_base.json 内容 → 拷进 base_alignment 字段
5. 改 "_status": "unfilled"  →  "_status": "done"
6. 跑门禁复核：
   python scripts/real/check_calibration.py    # 期望全 ✅ PASS
   python scripts/real/validate_piper_setup.py # 真机 setup 自检（连 CAN，默认不做危险运动）
   .\scripts\real\preflight.ps1                # 再过一次完整预检
```

---

## 4. 启动 demo_grasp（终端 A，真机电脑上）

```powershell
# 重要：每个环境变量显式设一次，注释说明作用
$env:REAL_GRASP_ENABLE = "1"      # 🔴 安全门：没有这个=真机入口 RuntimeError 拒绝驱动
$env:ARM_BACKEND        = "real"  # real = 用 PiPER CAN 后端（不是仿真）
$env:ROBOT_MODEL        = "piper" # 加载 PiPER URDF + DH 偏移
$env:REAL_CAMERA        = "1"     # 真机视觉走 RealSense（不是合成渲染）
# 下面这些默认就是对的，显式写上便于日志溯源
$env:BROADCAST_STATE    = "1"     # 运行时广播器默认开；0 关
$env:BROADCAST_PORT     = "8765"  # WebSocket 端口；dashboard 和小程序连这个

python demo_grasp.py
```

**启动成功标志（看终端输出）**：
```
[broadcast] WebSocket ws://192.168.x.x:8765/ 已启动  ← 广播器 OK
[真机启动] 当前关节(°) = [ ... ]
[真机启动] arm_status=0 READY
[真机启动] 夹爪开度 = xx mm  扭矩 = 0.xx N·m
[真机启动] 视觉识别到: ['scalpel', 'forceps']  ← 相机对准工作台且有器械时
（或：视觉暂未识别到器械 — 正常，放一个上去就有了）
```

**启动后行为**：demo_grasp 会自动起 PyBullet GUI 孪生臂窗口（渲染和物理引擎跑在后台，不影响真机运动）。真机主循环每 10 帧 tick 一次广播器。

### 真机成功判据说明

默认 `REAL_TOOL_TRACKER=vision`（不需要改）：
- 抓取前：相机识别器械世界坐标
- 抬升后：相机重识别同一器械的世界坐标 z 上升 + x/y 差 < 5cm = **确认抬起**
- 跟踪不到 → **UNVERIFIED**（不算成功也不算失败；不回流 online_learn 失败集）

**首次抓取必须走规则链路**（不要直接上 BC）：
```powershell
# 如果要显式指定
$env:GRASP_SOURCE = "perception"   # 或 geometry-rule
python demo_grasp.py
```

---

## 5. 启动 dashboard（终端 B，真机电脑上）

```powershell
python scripts/real/dashboard.py
# 启动成功：
# [dashboard] HTTP 已启动  http://192.168.x.x:8899/
# [dashboard] 期望订阅 WebSocket  ws://192.168.x.x:8765/
```

然后浏览器（**任何同局域网设备**，真机电脑自己也行）打开：
```
http://192.168.x.x:8899/        # 把 x.x 换成真机电脑的 IPv4
```

页面实时显示：
- 顶部：`WebSocket 已连接` 徽章 + 相机帧徽章 + 识别数徽章（全部绿=活）
- 左栏：6 轴关节限位条（实时填充 + 超限位红警告）+ 夹爪开度 mm + arm_status + 末端 Z + 标定门禁 + 订阅数
- 右栏：RealSense 相机画面 + 识别到的器械列表（类别名 + 位置 + 置信度）

### 故障快速判读

| 现象 | 说明 | 处理 |
|------|------|------|
| 顶部 `WebSocket 断开` / `WebSocket 错误` | 前端自动拼错端口（已修复）或 demo_grasp 广播器没起 | 确认 demo_grasp 终端有 `[broadcast] WebSocket ... 已启动`；刷新浏览器 |
| 相机画面全黑 / `等待相机帧` 常驻 | demo_grasp 没起 REAL_CAMERA=1 或 RealSense 被其他程序占用 | 关 rs_viewer / 其他采集程序；确认 `REAL_CAMERA=1` |
| 关节条全灰 | CAN 反馈没通 | healthcheck 第 2 步验证 |
| 识别列表空 | 工作台没有器械 / 相机没对准 | 放一个器械到相机视野中心 |

---

## 6. 小程序连接（手机上）

> 小程序构建产物已在 `miniapp/piper-monitor/dist/`（真机电脑上 `npm run build:h5` 后生成）。

### 路径 A：H5 网页预览（最快）
真机电脑上：
```powershell
cd miniapp/piper-monitor
npm install          # 只第一次
npm run build:h5     # 生成 dist/h5
# 用任意 HTTP 服务起一下，比如：
python -m http.server 5555 --directory dist/h5
```
手机浏览器打开 `http://真机电脑IP:5555/` → 设置 tab → 填 `ws://真机电脑IP:8765` → 连接 → 切监控 tab

### 路径 B：微信小程序
1. 真机电脑上 `npm run build:weapp` → 产物在 `dist/`
2. 微信开发者工具 → 导入项目 → 选 `dist/` 目录
3. 真机调试 → 手机扫码

### 小程序功能
| tab | 功能 |
|-----|------|
| **监控** | 连接胶囊 + 相机画面 + 夹爪仪表盘 + 末端 Z/ARM READY/订阅数 + 6 轴关节条 + 识别列表 |
| **设置** | WebSocket 地址持久化 + 一键连接/断开/重置 + 真机环境变量速查 + 5 步使用说明 |

---

## 7. 首次抓取操作

demo_grasp 启动后，PyBullet GUI 窗口在真机电脑屏幕上。
你也可以直接在真机终端看输出。

```powershell
# 键盘操作（在 PyBullet GUI 窗口上按）：
1 / 2 / 3          # 选器械类型
G                  # 抓取！
R                  # 重置场景
V                  # 恢复默认视角

# 或直接等自动（首次上机建议手动触发，避免自动链路）
# AUTO_GRASP=1 会自动启动后 60 帧触发，真机不建议
```

### 首次抓取 checklist

| 步骤 | 操作 | 期望结果 |
|------|------|---------|
| 1 | 确认器械摆在桌面 | dashboard 识别栏能看到器械（或 UNVERIFIED 也 OK） |
| 2 | 按 1 选器械类型 | 终端显示 `已选择：手术刀` |
| 3 | 按 G 抓取 | 机械臂抬起移动 → 下去 → 夹爪闭合 → 抬升 → 终端打印抓取结果 |
| 4 | 看 dashboard | 夹爪 mm 变小（闭合）→ 末端 Z 上升（抬升）→ 识别栏器械消失（已抓走） |
| 5 | 安全兜底 | 全程 watch dashboard，末端 Z 不低于 2cm |

### 抓取结果解读

| stdout 输出 | 含义 |
|-------------|------|
| `[验收结果] seed=...: PURE_PHYSICAL` | 物理引擎确认抬起（仿真）；真机换成 UNVERIFIED 看视觉跟踪 |
| `[验收结果] ...: PARTIAL_CONTACT / CONTACT_ONLY` | 只接触没抬起，继续优化姿态 |
| `[验收结果] ...: DROP / MISS` | 掉了 / 没碰到 |
| UNVERIFIED | 视觉跟踪不到器械；不算成功也不算失败，记录在 `real_data/` |

---

## 8. 退出与安全收尾

### 正常退出

在 demo_grasp 终端按 `Ctrl+C`：
```
[退出] ...
[broadcast] WebSocket 关闭
```

### 异常情况

| 场景 | 处理 |
|------|------|
| **机械臂摆动逼近限位** | 按物理急停按钮 → 断电 → 检查当前姿态 → 手动挪开 → 重新上电 |
| **夹爪夹着器械扯不动** | 按物理急停 → 不要硬掰夹爪（里面有弹簧 + 齿轮）→ 断电后小心拆下器械 |
| **CAN 反馈中断** | demo_grasp 会自己停发指令（safety_gate 兜底）→ 重启程序 |
| **RealSense 报错** | 拔掉重插 USB3 → `python scripts/real/rs_viewer.py` 确认恢复 |

### 数据存档（每次上机后）

```powershell
# 跑一遍完整预检，把 JSON 存档
.\scripts\real\preflight.ps1
# 拷贝 logs/healthcheck.json + logs/healthcheck.json 到上机记录文件夹
# 真机 demo_grasp 自己会把每次抓取的日志/图片存进 real_data/
```

---

## 9. 故障快速对照表（真机现场版）

| # | 现象 | 快速定位命令 | 修复 |
|---|------|-------------|------|
| 1 | `pip install websockets` 报找不到源 | `pip install websockets -i https://pypi.tuna.tsinghua.edu.cn/simple` | 换清华源 |
| 2 | healthcheck 第 2 步 `❌ CAN 适配器枚举` | USB-CAN 拔掉重插 → 设备管理器看驱动 → `pip install python-can` | 驱动/硬件问题 |
| 3 | healthcheck 第 2 步 `arm_status=非零` | 现场按机械臂电源按钮使能，或另开终端 `python scripts/real/piper_enable.py` | 未使能/报警 |
| 4 | healthcheck 第 3 步 `❌ RealSense` | 拔掉 USB3 → 设备管理器看 → `pip install pyrealsense2` | 驱动/USB 口 |
| 5 | healthcheck 第 5 步 `❌ 夹爪 10mm 顶法兰` | 检查夹爪零位标定（`scripts/real/piper_gripper_calib.py`）；临时跳过 `--skip-gripper` | 机械零位问题 |
| 6 | `check_calibration.py` 报残差超限 | 回标定 Phase 对应步骤重采（不要调阈值放行） | 数据质量问题 |
| 7 | demo_grasp `RuntimeError: 真机入口 fail-closed` | **标定门禁没通过**。要么跑完整标定闭环，要么应急 `ALLOW_UNCALIBRATED=1`（⚠️ 会打印大红色警告） | 标定门禁 |
| 8 | dashboard 顶部永远 `WebSocket 断开` | 确认 demo_grasp 终端有 `[broadcast] WebSocket ... 已启动`；刷新浏览器；检查防火墙 | 广播器未起 / 端口被挡 |
| 9 | dashboard 关节条全灰 | `healthcheck` 第 2 步验证 CAN → 真机没起 demo_grasp 或 CAN 断了 | CAN 通信 |
| 10 | 小程序连不上 | 确认真机电脑防火墙放 8765：`netsh advfirewall firewall add rule name="PiPER-WS" dir=in action=allow protocol=TCP localport=8765` | 防火墙 |

---

## 10. 关键文件速查

| 文件 | 做什么 | 什么时候改 |
|------|--------|----------|
| `config/calibration.json` | 三份标定结果 + `_status` | 标定闭环后手动填 |
| `config/camera.json` | RealSense 内参（fx/fy/cx/cy + D435 默认畸变） | 相机换镜头/换位置后重标定 |
| `core/piper_driver.py` L55 `SETTLE_STABLE=3` | 运动到位稳定帧数（默认 3） | 真机反馈抖动更严重时调大 |
| `core/runtime_broadcast.py` | WebSocket 广播器 | 广播频率/压缩参数（BROADCAST_* 环境变量） |
| `scripts/real/healthcheck.py` | 7 项预检 | 新增预检项 |
| `scripts/real/run_calibration.ps1` | 标定 Phase 0→4 一键脚本 | 新采集脚本加 Phase |
| `scripts/real/dashboard.py` | 本地 Web 可视化 | 新 UI 需求 |
| `miniapp/piper-monitor/` | 小程序源码 | 新功能 |
