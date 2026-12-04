# 运行时广播器 + 可视化 + 小程序架构

> 真机模式启动后，demo_grasp 会自动在 **8765** 端口启动 WebSocket 广播器。
> 三类数据帧独立限流，订阅端（dashboard / 小程序）按需订阅。

---

## 整体架构

```
┌─────────────────────┐        WebSocket        ┌─────────────────────┐
│   demo_grasp.py     │  ───── 8765 / WebSocket ─────▶  订阅端        │
│   (真机/仿真)       │                          │                     │
│                     │                          │ ┌───────────────┐  │
│  RuntimeBroadcast   │  ┌─── state (5Hz)        │ │ dashboard.py  │  │
│  (core/runtime_     │  │    关节/夹爪/扭矩/     │ │ (HTTP 8899)   │  │
│   broadcast.py)     │  │    ARM状态/末端Z/     │ │   本地Web页面 │  │
│                     │  │    标定门禁/订阅数    │ └───────────────┘  │
│                     │  │                       │                     │
│                     │  ├── camera (3Hz)        │ ┌───────────────┐  │
│                     │  │    RealSense RGB       │ │ miniapp/     │  │
│                     │  │    JPEG base64 320×240│ │ piper-monitor │  │
│                     │  │                       │ │  Taro 4.1.9  │  │
│                     │  └── perception (2Hz)    │ │  小程序/H5    │  │
│                     │       器械类型/置信度/    │ └───────────────┘  │
│                     │       世界坐标           │                     │
└─────────────────────┘                          └─────────────────────┘
```

---

## 广播器配置

所有参数环境变量可调（见 [CONFIG.md](../CONFIG.md)）：

| 变量 | 默认 | 作用 |
|------|------|------|
| `BROADCAST_STATE` | `1` | 开关（`0` 关） |
| `BROADCAST_PORT` | `8765` | WebSocket 端口 |
| `BROADCAST_STATE_HZ` | `5` | 状态帧率 |
| `BROADCAST_CAMERA_HZ` | `3` | 相机帧率 |
| `BROADCAST_PERCEPTION_HZ` | `2` | 识别帧率 |
| `BROADCAST_JPEG_QUALITY` | `60` | JPEG 质量 |
| `BROADCAST_CAMERA_MAX_W` | `320` | 降采样宽度 |
| `BROADCAST_CAMERA_MAX_H` | `240` | 降采样高度 |

依赖：`pip install websockets`（healthcheck 会提醒）

---

## WebSocket 协议（JSON）

**`state` 帧**（5Hz）：
```json
{
  "type": "state",
  "data": {
    "joints": [0.1, -23.4, ..., null],   // 6 轴关节角（度）
    "gripper_mm": 45.2,                  // 夹爪开度（mm）
    "gripper_torque": 0.08,              // 夹爪扭矩（N·m，可选）
    "arm_status": 0,                     // ARM 状态码（0=READY）
    "ts_ms": 1732950000000
  },
  "info": {
    "ee_z_m": 0.182,                     // 末端 Z（米）
    "subscribers": 2,                    // 当前订阅数
    "calib_status": "done"               // 标定门禁：done / errors=3
  }
}
```

**`camera` 帧**（3Hz）：
```json
{
  "type": "camera",
  "data": "<base64 JPEG 无 data 前缀>",   // 约 15KB/帧
  "width": 320,
  "height": 240
}
```

**`perception` 帧**（2Hz）：
```json
{
  "type": "perception",
  "data": [
    {"tag": "scalpel", "score": 0.94, "pos_xyz": [0.52, 0.31, 0.15]}
  ],
  "ts_ms": 1732950000000
}
```

---

## 订阅端 1：dashboard.py（本地 Web）

```powershell
python scripts/real/dashboard.py
# → http://<本机器IP>:8899/
```

功能：
- 6 轴关节限位条（实时填充 + 超限位红警告）
- 夹爪开度仪表盘（mm + 百分比 + 扭矩）
- RealSense 相机画面（自动订阅 camera 帧，base64 → `<img src="data:image/jpeg;base64,...">`）
- 末端 Z 安全红线（默认 2cm，低于变红）
- 当前识别到的器械列表
- 连接状态 + 标定门禁标签 + 订阅数

架构：HTTP 8899 静态页面 + 浏览器内原生 WebSocket 直连 8765（不做代理，零后端代码）。

---

## 订阅端 2：piper-monitor（小程序）

位置：[miniapp/piper-monitor/](../../miniapp/piper-monitor)

```powershell
# 真机电脑上构建（需要 Node.js 18+）
cd miniapp/piper-monitor
npm install
npm run build:h5       # H5 网页预览（最快）
npm run build:weapp    # 微信小程序（导入开发者工具）
```

两个 tabBar 页面：
1. **实时监控** — 连接状态胶囊 + 相机画面 + 夹爪仪表盘 + 末端 Z/ARM READY/订阅数 + 6 轴关节条 + 识别列表
2. **连接设置** — 填入真机电脑 IP（`ws://192.168.x.x:8765`）+ 一键连接/断开 + 真机环境变量速查

WebSocket 客户端特性：
- 单例（`services/ws.ts`），自动重连 5 次、每次递增延迟
- URL 本地持久化（下次打开自动填）
- 订阅模式：页面 `useEffect` 里 `subscribe()`，返回取消函数；`useDidHide` 里 `disconnect()`
- 死数据检测：超过 2s 没新帧自动标 stale

---

## 真机启动后订阅流程

```
1. 真机电脑：demo_grasp.py 启动 → BROADCAST_STATE=1 → 自动 start(8765)
2. 真机电脑：healthcheck 第 4 步 ✓ websockets 已安装
3. 真机电脑：python scripts/real/dashboard.py → 浏览器 http://<IP>:8899
4. 手机：连同一局域网 → 小程序填 ws://<IP>:8765 → 连接
5. demo_grasp 主循环每 10 帧 tick → state/camera/perception 各限流推送
6. dashboard / 小程序实时渲染
```

## 故障排查

| 现象 | 可能原因 | 处理 |
|------|---------|------|
| dashboard 白屏 | `websockets` 没装 | `pip install websockets` |
| 小程序连不上 | 真机电脑防火墙挡 8765 / IP 填错 | `netstat -ano \| findstr 8765` 确认监听；临时 `netsh advfirewall firewall add rule name="PiPER-WS" dir=in action=allow protocol=TCP localport=8765` |
| 画面卡死 | demo_grasp 没发广播 / `BROADCAST_STATE=0` | 检查环境变量；看 demo_grasp 终端 `[广播]` 日志 |
| 相机帧全黑 | 相机没启动 / RealSense 被其他程序占用 | 关 rs_viewer / 其他采集程序；healthcheck 第 3 步验证 |
