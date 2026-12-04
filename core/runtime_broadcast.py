# -*- coding: utf-8 -*-
"""真机运行时状态广播：WebSocket 推机械臂+相机+识别数据帧，供可视化页面/小程序订阅。

设计原则：
  - **可选**：不影响真机主流程；未开可视化时广播器零成本；
  - **轻量**：相机帧用 JPEG base64（默认降采样到 320×240、质量 60），
    单帧约 15KB，百兆网卡上可稳定 5~10 FPS；
  - **线程安全**：广播器独立线程，驱动层只调 set_state() / set_camera() /
    set_perception()，不等待订阅者；
  - **后端无关**：仿真/真机通用；仿真模式推孪生 + 合成相机帧。

启动（真机模式）：
    import core.runtime_broadcast as rb
    rb.start(port=8765)
    # 主循环里每帧：rb.broadcast.state(driver.read(), ...)
    # 关闭：rb.stop()

订阅：
    ws://<host>:8765/state   JSON 帧（见 STATE_FIELDS）
"""
import json
import os
import socket
import threading
import time

import numpy as np

_HAS_WEBSOCKETS = False
try:
    import websockets.sync.server as ws_server
    _HAS_WEBSOCKETS = True
except ImportError:
    pass

# 帧压缩参数（环境变量可调）
JPEG_QUALITY = int(os.environ.get("BROADCAST_JPEG_QUALITY", "60"))
CAMERA_MAX_W = int(os.environ.get("BROADCAST_CAMERA_MAX_W", "320"))
CAMERA_MAX_H = int(os.environ.get("BROADCAST_CAMERA_MAX_H", "240"))

# 广播间隔（秒，推太密订阅端可能炸；真机 CAN 反馈 ~100Hz，抽稀到 5Hz 足够观察）
STATE_INTERVAL = 1.0 / float(os.environ.get("BROADCAST_STATE_HZ", "5"))
CAMERA_INTERVAL = 1.0 / float(os.environ.get("BROADCAST_CAMERA_HZ", "3"))


def _encode_jpeg(rgb, max_w=CAMERA_MAX_W, max_h=CAMERA_MAX_H, quality=JPEG_QUALITY):
    """RGB uint8 HxWx3 -> 降采样 -> JPEG base64；失败返回 None。"""
    if rgb is None or not isinstance(rgb, np.ndarray):
        return None
    import cv2
    h, w = rgb.shape[:2]
    scale = min(max_w / max(1, w), max_h / max(1, h), 1.0)
    if scale < 1.0:
        rgb = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))))
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return None
    import base64
    return base64.b64encode(buf).decode("ascii")


def _host_ipv4():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


class RuntimeBroadcast(object):
    """单例式广播器；start()/stop() 控制生命周期，broadcast 属性给主循环调用。"""

    def __init__(self, host="0.0.0.0", port=8765):
        self.host = host
        self.port = port
        self._subs = set()
        self._lock = threading.Lock()
        self._server = None
        self._thread = None
        self._stop_evt = threading.Event()

        # 最新一帧缓存（订阅者随时拿最新的，不堆积）
        self._cache_state = None
        self._cache_camera = None
        self._cache_perception = None
        self._ts_state = 0.0
        self._ts_camera = 0.0

    # ---- 启动/停止 ----
    def start(self):
        if self._server is not None:
            return
        if not _HAS_WEBSOCKETS:
            print("[broadcast] websockets 未安装，跳过。pip install websockets")
            return
        self._stop_evt.clear()
        self._server = ws_server.serve(self._handler, self.host, self.port)
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        daemon=True, name="runtime_broadcast")
        self._thread.start()
        print(f"[broadcast] WebSocket ws://{_host_ipv4()}:{self.port} 已启动"
              f"（真机/仿真通用；无订阅者时零额外开销）")

    def stop(self):
        self._stop_evt.set()
        if self._server is not None:
            try:
                self._server.shutdown()
            except Exception:
                pass
            self._server = None
        self._thread = None

    def _handler(self, ws):
        with self._lock:
            self._subs.add(ws)
        print(f"[broadcast] 订阅者 +1（共 {len(self._subs)}）")
        try:
            for msg in ws:     # keepalive，忽略订阅者发来的任何消息
                pass
        except Exception:
            pass
        finally:
            with self._lock:
                self._subs.discard(ws)
            print(f"[broadcast] 订阅者 -1（剩 {len(self._subs)}）")

    # ---- 主循环调用的更新方法 ----
    def state(self, state, arm_status=None, info=None):
        """主循环每帧调用：推一帧机械臂状态（超过 STATE_INTERVAL 才实际推）。"""
        now = time.time()
        if now - self._ts_state < STATE_INTERVAL:
            return
        self._ts_state = now
        payload = {"ts": now, "kind": "state"}
        if state is not None:
            payload["joints_deg"] = list(state.joints) if state.joints else None
            payload["gripper_mm"] = getattr(state, "gripper_mm", None)
            payload["gripper_torque_nm"] = getattr(state, "gripper_torque", None)
        if arm_status is not None:
            payload["arm_status"] = int(arm_status)
        if info:
            payload.update(info)
        self._cache_state = payload
        self._send(payload)

    def camera(self, rgb):
        """主循环每帧调用：推一帧相机画面（超过 CAMERA_INTERVAL 才实际推）。"""
        now = time.time()
        if now - self._ts_camera < CAMERA_INTERVAL:
            return
        self._ts_camera = now
        payload = {"ts": now, "kind": "camera",
                   "jpeg": _encode_jpeg(rgb),
                   "w": int(rgb.shape[1]) if rgb is not None else None,
                   "h": int(rgb.shape[0]) if rgb is not None else None}
        self._cache_camera = payload
        self._send(payload)

    def perception(self, det_result):
        """识别结果（detect_tools() 的返回 dict）。"""
        payload = {"ts": time.time(), "kind": "perception",
                   "data": det_result}
        self._cache_perception = payload
        self._send(payload)

    def _send(self, payload):
        if not self._subs:
            return
        msg = json.dumps(payload, ensure_ascii=False, default=str)
        with self._lock:
            subs = list(self._subs)
        for ws in subs:
            try:
                ws.send(msg)
            except Exception:
                pass   # 订阅者断了让 handler 清理


# 单例（供 demo_grasp 等模块 import 后 start/stop）
_broadcaster = None


def get_broadcaster(host="0.0.0.0", port=8765):
    global _broadcaster
    if _broadcaster is None:
        _broadcaster = RuntimeBroadcast(host=host, port=port)
    return _broadcaster


def start(host="0.0.0.0", port=8765, enabled=None):
    """启动广播器；enabled 默认看 BROADCAST_STATE 环境变量（真机模式自动开）。"""
    if enabled is None:
        enabled = os.environ.get("BROADCAST_STATE", "1") != "0"
    if not enabled:
        return None
    b = get_broadcaster(host, port)
    b.start()
    return b


def stop():
    global _broadcaster
    if _broadcaster is not None:
        _broadcaster.stop()
        _broadcaster = None
