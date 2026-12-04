# 2026-11-30：运行时广播器 + 标定门禁 + 运动稳定判定 — 真机闭环

> **目标**：两次真机上机前，把标定 fail-closed、运动到位稳定判定、运行时 WebSocket 广播、
> 本地 dashboard、小程序监控这五个改动落地，确保第二次上机有数据、有门禁、有观测。
>
> **CI 结果**：95 文件语法、167 单测、pyflakes 0 警告、标定数学自检 5/5、
> e2e scalpel seed0 → PURE_PHYSICAL。总耗时 48.5s。

---

## 1. 标定 fail-closed 门禁

### 改动文件
- `core/calibration_check.py`（新增）
- `demo_grasp.py`（真机入口 + 门禁调用）
- `scripts/real/check_calibration.py`（命令行入口）
- `scripts/real/calib_selftest.py`（合成数据自检）
- `scripts/real/validate_piper_setup.py`（setup 自检接入门禁）

### 调用链
```
demo_grasp.py main()
  → ARM_BACKEND=real 分支
    → calibration_check.check_calibration_file()
      → 读取 config/calibration.json
      → _status=done? / det(R)=-1? / RMSE≤3px? / 桌面≤2mm? / 基座≤2mm?
      → 返回 {ok, errors: []}
    → ok=false → RuntimeError("真机入口 fail-closed：标定未通过")
    → ALLOW_UNCALIBRATED=1 → 打印警告、降级继续（仅应急）
```

### 判据（`calibration_check.py`）
| 字段 | 阈值 |
|------|------|
| `_status` | 必须 `"done"` |
| `camera_extrinsics.reprojection_rmse_px` | ≤ 3.0 |
| `camera_extrinsics.reprojection_max_px` | ≤ 8.0 |
| `det(R)` | ≈ -1（左手系；允许 ±0.05） |
| `table.residual_rms_mm` | ≤ 2.0 |
| `table.tilt_deg` | ≤ 2.0 |
| `table.inlier_ratio` | ≥ 0.80 |
| `base_alignment.rms_mm` | ≤ 2.0 |
| `base_alignment.max_mm` | ≤ 5.0 |
| `det(R)` | ≈ +1（右手系；允许 ±0.05） |

### 运行影响
- **默认行为变化**：之前真机入口是 fail-open（标定未通过也允许驱动）。现在 fail-closed，未标定真机直接 RuntimeError。
- **仿真零影响**：fail-closed 只在 `ARM_BACKEND=real` 分支生效，仿真路径完全不碰。
- **降级路径**：`ALLOW_UNCALIBRATED=1` 是唯一降级开关，会打印大红色警告，但**不建议留到正式上机**。

### 为什么上次没做
第一次上机是样机验证（"能动就行"）。第二次有明确相机位置，要求可复现的抓取成功率，门禁必须开。

---

## 2. 运动到位稳定计数（防单次抖动误判）

### 改动文件
- `core/piper_driver.py`

### 改动点
原逻辑："单次读 state，误差 < SETTLE_TOL_DEG(1°) → 到位"
```python
# 原代码（已删除）
state = self.read(timeout=0.5)
if not self._within_tolerance(target_q, state.joints, self.SETTLE_TOL_DEG):
    raise PiperError(f"settle error after hold")
```

新逻辑：**连续 PIPER_SETTLE_STABLE=3 帧全在 1° 内才算到位**
```python
stable_count = 0
for _ in range(200):   # 最多等 200×20ms = 4s
    state = self.read(0.05)
    if self._within_tolerance(target_q, state.joints, self.SETTLE_TOL_DEG):
        stable_count += 1
        if stable_count >= self.SETTLE_STABLE:
            break
    else:
        stable_count = 0
    time.sleep(self.STEP_HOLD)
```

### 经验来源
experience 2220976 同问题：PiPER CAN 反馈偶发抖动（某一帧关节角跳变 2-3° 又拉回来），导致单次判读误判到位/失败。真机上表现为"有时到位、有时莫名失败"，难复现。

### 运行影响
- 运动收尾多等 20-60ms（几乎可忽略）
- 仿真路径零影响（PiPER 仿真 CAN 反馈无抖动）
- `PIPER_SETTLE_STABLE` 可调（默认 3；设 1 恢复旧行为）

---

## 3. 运行时 WebSocket 广播器

### 改动文件
- `core/runtime_broadcast.py`（新增）
- `demo_grasp.py`（真机分支启动 + 主循环 tick）
- `docs/CONFIG.md`（新增 BROADCAST_* 环境变量）

### 调用链
```
demo_grasp.py main() — 真机分支
  → start_real_camera()
  → runtime_broadcast.start(port=8765)    # 独立线程起 WebSocket

demo_grasp.py 主循环每 10 帧
  → BACKEND.driver.read()
  → runtime_broadcast.broadcast.state(state, info=...)     # 5Hz 限流
  → real_cam.grab() → broadcast.camera(rgb)                # 3Hz 限流 + JPEG 320×240
  → perception.detect_tools() → broadcast.perception(...)   # 2Hz 限流

finally 块
  → runtime_broadcast.stop()
```

### 协议设计
三类帧独立限流，JSON WebSocket（单端口多类型），下游 dashboard / 小程序按 type 分发处理。

| type | 频率 | 单帧大小 | 内容 |
|------|------|---------|------|
| `state` | 5Hz | ~500B | 6 轴关节 + 夹爪 mm/torque + arm_status + 末端 Z + 标定门禁 + 订阅数 |
| `camera` | 3Hz | ~15KB | JPEG base64（320×240 quality 60） |
| `perception` | 2Hz | ~1KB | 器械 tag + score + world_xyz |

### 依赖
```powershell
pip install websockets   # healthcheck 第 4 步会提示
```

### 可选/开关
- `BROADCAST_STATE=0` 关广播器（主循环里整个 try 块跳过）
- `BROADCAST_PORT` / `BROADCAST_STATE_HZ` / `BROADCAST_CAMERA_HZ` / `BROADCAST_PERCEPTION_HZ` / `BROADCAST_JPEG_*` 可调

### 为什么选 WebSocket
- 订阅端（dashboard + 小程序）双向复用同一连接、低延迟
- 比 HTTP 轮询更适合高频相机帧（15KB/帧 × 3Hz = 45KB/s 单向，百兆网卡稳）
- 独立线程，主循环只调 `set_state()`，不等待订阅者，零阻塞

---

## 4. 本地 Web Dashboard

### 改动文件
- `scripts/real/dashboard.py`（新增）

### 启动
```powershell
python scripts/real/dashboard.py
# → http://<本机IP>:8899/
```

### 架构
HTTP 8899 静态页面 + 浏览器内原生 WebSocket 直连 8765（零后端代码，不做代理）。

### 功能
- 6 轴关节限位条（实时填充 + 超限位红警告）
- 夹爪开度仪表盘（mm + 扭矩）
- 相机画面（base64 JPEG → `<img src>`）
- 末端 Z 安全红线（2cm，低于变红）
- 识别器械列表
- 连接状态 + 标定门禁标签 + 订阅数

---

## 5. 小程序 piper-monitor

### 位置
`miniapp/piper-monitor/`（完整 Taro 4.1.9 项目，42 文件）

### 启动（真机电脑上）
```powershell
cd miniapp/piper-monitor
npm install
npm run build:h5        # 最快预览
npm run build:weapp     # 导入微信开发者工具
```

### 页面
| tab | 功能 |
|-----|------|
| **监控** | 连接胶囊 + 相机画面 + 夹爪仪表盘 + 末端 Z/ARM READY/订阅数 + 6 轴关节条 + 识别列表 |
| **设置** | WebSocket 地址持久化 + 连接/断开/重置 + 真机环境变量速查 + 5 步使用说明 |

### WebSocket 客户端（`services/ws.ts`）
- 单例 + 发布订阅模式
- 自动重连 5 次（递增延迟）
- URL 本地持久化
- 死数据检测：>2s 无新帧自动 stale

---

## 6. 真机一键脚本

| 脚本 | 作用 | 运行条件 |
|------|------|---------|
| `scripts/real/preflight.ps1` | 上机前一键预检（依赖+标定+健康检查+启动速查） | 有硬件时全跑；缺硬件跑 `-SkipCalib` |
| `scripts/real/run_calibration.ps1` | 标定 Phase 0→4 闭环（交互） | 需要相机 + CAN + 现场操作者 |

---

## 运行影响总结

| 维度 | 之前 | 之后 | 影响范围 |
|------|------|------|---------|
| 真机入口 | fail-open | **fail-closed**（除非 `ALLOW_UNCALIBRATED=1`） | 真机路径；仿真零影响 |
| 运动到位判定 | 单次判读 | **3 帧稳定**（默认） | 真机路径；仿真零影响 |
| 运行时数据 | 只能看终端打印 | **WebSocket 8765 + dashboard + 小程序** | 真机模式；仿真可选 |
| 真机成功判据 | UNVERIFIED（无视觉跟踪） | **默认 vision 跟踪**（REAL_TOOL_TRACKER=vision） | 真机路径 |
| 环境变量 | ~12 个 | +8 个 BROADCAST_* / PIPER_SETTLE_STABLE / PIPER_CHANNEL / REAL_SERIAL | CONFIG.md 已同步 |

---

## 符号锚定（全部来自仓库真实路径）

| 符号 | 路径 |
|------|------|
| `calibration_check.check_calibration_file()` | `core/calibration_check.py` |
| `PiperDriver.SETTLE_STABLE` | `core/piper_driver.py` L55 |
| `runtime_broadcast.start()` | `core/runtime_broadcast.py` |
| `runtime_broadcast.broadcast.state()` | `core/runtime_broadcast.py` |
| `RuntimeBroadcast.start` → demo_grasp 真机分支 | `demo_grasp.py` L2023-2030 |
| 主循环广播 tick | `demo_grasp.py` L2162-2184 |
| 6 轴关节限位条组件 `JointBar` | `miniapp/piper-monitor/src/components/JointBar/` |
| WebSocket 客户端单例 `piperWs` | `miniapp/piper-monitor/src/services/ws.ts` |
| dashboard 入口 | `scripts/real/dashboard.py` |
| healthcheck 7 项 | `scripts/real/healthcheck.py` |
| 标定一键脚本 | `scripts/real/run_calibration.ps1` |
| 预检脚本 | `scripts/real/preflight.ps1` |

---

## 经验教训

1. **真机入口必须 fail-closed**——第一次上机用 fail-open 是"能动就行"的样机验证心态，但第二次需要可复现成功率，门禁必须焊死。经验 2019445 提到过"用户要求生产文档时要先冻结边界"，这次门禁就是边界。
2. **运动到位判定不能靠单次读**——经验 2220976 同问题，PiPER CAN 反馈偶发抖动，必须稳定计数。
3. **WebSocket 比 HTTP 轮询更适合高频帧**——相机帧 15KB×3Hz=45KB/s，WebSocket 双向复用单连接，零阻塞下游。
4. **先冻结命令行再写脚本**——经验 2256438 提到"先以代码为真源冻结接口"，标定脚本里所有真实命令都来自已读源码，不是文档臆造。
5. **文档要锚定真实符号**——经验 2243701 提到"文档中所有符号必须锚定到仓库可见位置"，这篇改动日志每个改动点都给了真实路径。
