#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""手术器械抓取监控台（桌面小程序）

一个窗口集成：
  * 真实机械臂数据（PiPER CAN 只读监控：关节/末端/夹爪/温度/状态码）
  * 三路 RealSense 真实相机画面（未连接时显示占位，插上自动出现）
  * 真机控制：回 Home / 夹爪开合 / 急停（默认只读，需手动允许运动）

安全约定：
  * 真机上电默认**只读监控**，不发送任何运动指令；
  * 勾选「允许真机运动」后才激活运动按钮（内部才调 enable）；
  * 「急停」始终可点：立即发 estop 并中止正在执行的运动。

用法：
  python scripts/real/monitor_app.py                 # 完整启动（硬件缺失自动降级）
  python scripts/real/monitor_app.py --selftest      # 跑 4 秒存 logs/monitor_selftest.png 后退出
  python scripts/real/monitor_app.py --no-real       # 不连真机
  python scripts/real/monitor_app.py --no-cam        # 不开相机
"""
import argparse
import base64
import ctypes
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from ctypes import wintypes

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk

from core import ui_theme as T
from core import camera as camcfg
from core import estop as estop_flag

PANEL_W, PANEL_H = 400, 300
UI_TICK_MS = 40
# 每个相机面板最小的重绘间隔：Tk 解析 PPM 很贵（400x300 约 360KB/帧），
# 即使相机 15fps，界面也只按 10fps 刷，明显降低 CPU 占用。
CAM_UI_MIN_DT = 0.10


def fit_panel(bgr):
    """等比缩放到面板大小并补黑边（不同分辨率相机混合显示不变形）。"""
    ih, iw = bgr.shape[:2]
    s = min(PANEL_W / float(iw), PANEL_H / float(ih))
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    r = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    if nw == PANEL_W and nh == PANEL_H:
        return r
    top, bottom = (PANEL_H - nh) // 2, PANEL_H - nh - (PANEL_H - nh) // 2
    left, right = (PANEL_W - nw) // 2, PANEL_W - nw - (PANEL_W - nw) // 2
    return cv2.copyMakeBorder(r, top, bottom, left, right,
                              cv2.BORDER_CONSTANT, value=(18, 18, 18))


# ----------------------------------------------------------------------
# 通用工具
# ----------------------------------------------------------------------
def to_ppm(bgr):
    """BGR ndarray -> PPM bytes（tk.PhotoImage 可直接加载，免 PIL 依赖）。"""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return b"P6 %d %d 255 " % (w, h) + rgb.tobytes()


def placeholder(text, sub=""):
    img = np.full((PANEL_H, PANEL_W, 3), (21, 17, 15), np.uint8)

    def _center(s, y, scale, color, thick=1):
        tw = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]
        cv2.putText(img, s, ((PANEL_W - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thick, cv2.LINE_AA)

    _center(text, PANEL_H // 2 - 2, 0.8, (120, 114, 107), 2)
    if sub:
        _center(sub, PANEL_H // 2 + 30, 0.5, (90, 84, 79), 1)
    return img


def put_latest(q, item):
    """队列只保留最新一帧，避免 UI 消费不及时导致延迟累积。"""
    try:
        q.put_nowait(item)
    except queue.Full:
        try:
            q.get_nowait()
        except queue.Empty:
            pass
        try:
            q.put_nowait(item)
        except queue.Full:
            pass


# ----------------------------------------------------------------------
# 真机后端（独立线程：只读监控 + 串行执行运动命令）
# ----------------------------------------------------------------------
class RealWorker(threading.Thread):
    def __init__(self, out_q, cmd_q, stop_flag):
        super().__init__(daemon=True)
        self.out_q = out_q
        self.cmd_q = cmd_q
        self.stop_flag = stop_flag
        self.driver = None

    def _log(self, text):
        put_latest(self.out_q, ("real_log", text))

    def run(self):
        from core.piper_driver import PiperDriver

        while True:
            # ---- 连接（失败则周期重试）----
            try:
                self.driver = PiperDriver()
                # 面板上的停止按钮 或 桌面急停按钮（文件标志）都会触发软停
                self.driver.stop_check = (
                    lambda: self.stop_flag.is_set() or estop_flag.requested())
                self.driver.open()
                put_latest(self.out_q, ("real_status", "已连接"))
                self._log("真机已连接（只读监控，未使能）")
            except Exception:
                put_latest(self.out_q, ("real_status", "未连接"))
                self.driver = None
                time.sleep(3.0)
                continue

            # ---- 监控 + 命令循环 ----
            last_read = 0.0
            try:
                while True:
                    # 运动命令（串行执行，总线独占）
                    try:
                        cmd, arg = self.cmd_q.get_nowait()
                    except queue.Empty:
                        cmd = None
                    if cmd:
                        self._exec(cmd, arg)

                    now = time.time()
                    if now - last_read >= 0.12:
                        last_read = now
                        st = self.driver.read()
                        put_latest(self.out_q, ("real_state", st))
                    time.sleep(0.01)
            except Exception as exc:
                self._log(f"真机通信中断: {exc}")
                put_latest(self.out_q, ("real_status", "通信中断"))
                try:
                    self.driver.close()
                except Exception:
                    pass
                self.driver = None
                time.sleep(3.0)

    def _exec(self, cmd, arg):
        d = self.driver
        try:
            if cmd == "enable":
                d.enable()
                self._log("真机已使能，可执行运动")
            elif cmd == "home":
                self._log("回 Home 中...")
                d.go_home()
                self._log("已回 Home")
            elif cmd == "open":
                d.gripper_open()
            elif cmd == "close":
                d.gripper_close()
            elif cmd == "clear_estop":
                d.clear_estop()
                self._log("已清除急停")
        except Exception as exc:
            self._log(f"运动命令失败({cmd}): {exc}")


# ----------------------------------------------------------------------
# 相机后端（独立线程：枚举多机，未连接则周期重试）
# ----------------------------------------------------------------------
class CameraWorker(threading.Thread):
    def __init__(self, out_q, sns, fps=15, main_sn=None):
        super().__init__(daemon=True)
        self.out_q = out_q
        self.sns = sns
        self.main_sn = main_sn
        # 多路同时流时 30fps 会把 USB/CPU/Tk 渲染压满，表现为画面很卡；
        # 默认降到 15fps，够看清位姿，又能让多路同时保持流畅。
        self.fps = max(5, min(30, int(fps)))
        # 颜色校正：REAL_CAMERA_COLOR_CORRECT=0 可关闭（默认开）
        self._color_correct = os.environ.get(
            "REAL_CAMERA_COLOR_CORRECT", "1") not in ("0", "false", "False", "")
        self._gains = {}

    def _estimate_gain(self, pipe):
        """用前几帧估计该相机的色彩校正增益（white-patch，保持亮度）。"""
        try:
            gs = []
            for _ in range(3):
                f = pipe.wait_for_frames(2000).get_color_frame()
                if f:
                    gs.append(camcfg.estimate_color_gain(
                        np.asanyarray(f.get_data())))
            if gs:
                return [float(np.mean([g[i] for g in gs])) for i in range(3)]
        except Exception:
            pass
        return None

    # RealSense 枚举在设备拔插/驱动异常时会阻塞在 C 调用里（而且不让出 GIL），
    # 在主进程调用会把整个 Tk 窗口卡成“未响应”。放到子进程 + 超时。
    # 结果用临时文件回传：pythonw.exe 下子进程的 stdout 可能为空，
    # 只靠 stdout 会稳定误报“未发现相机”。
    _ENUM_CODE = (
        "import json, os, sys\n"
        "p = sys.argv[1]\n"
        "data = []\n"
        "try:\n"
        "    import pyrealsense2 as rs\n"
        "    data = [d.get_info(rs.camera_info.serial_number)\n"
        "            for d in rs.context().query_devices()]\n"
        "except Exception as exc:\n"
        "    try:\n"
        "        open(p + '.err', 'w', encoding='utf-8').write(\n"
        "            type(exc).__name__ + ': ' + str(exc))\n"
        "    except Exception:\n"
        "        pass\n"
        "try:\n"
        "    open(p, 'w', encoding='utf-8').write(json.dumps(data))\n"
        "except Exception:\n"
        "    pass\n"
        # 枚举完成后直接退出，跳过 SDK 析构：设备拔插过时析构可能永久卡住。
        "os._exit(0)\n"
    )

    def _serials(self):
        """枚举序列号。返回 (sns, timed_out)。

        子进程把结果写到临时文件，不依赖 stdout（pythonw 下 stdout 可能为空）。
        """
        fd, path = tempfile.mkstemp(prefix="rs_enum_", suffix=".json")
        os.close(fd)
        py = sys.executable
        if py and py.lower().endswith("pythonw.exe"):
            cand = py[:-len("pythonw.exe")] + "python.exe"
            if os.path.exists(cand):
                py = cand
        timed_out = False
        try:
            subprocess.run([py, "-c", self._ENUM_CODE, path],
                           capture_output=True, text=True, timeout=6)
        except subprocess.TimeoutExpired:
            timed_out = True
        except Exception as exc:
            print(f"[相机] 枚举子进程启动失败: {type(exc).__name__}: {exc}")
        data = []
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = []
        err_path = path + ".err"
        if not data and not timed_out:
            try:
                with open(err_path, encoding="utf-8") as f:
                    print(f"[相机] 枚举子进程返回空: {f.read().strip()}")
            except OSError:
                print(f"[相机] 枚举子进程返回空（解释器 {py}）")
        for p in (path, err_path):
            try:
                os.remove(p)
            except OSError:
                pass
        return [str(s) for s in data], timed_out

    def run(self):
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            print(f"[相机] 导入 pyrealsense2 失败: {exc}（解释器 {sys.executable}）")
            put_latest(self.out_q, (
                "cam_status",
                f"缺少 pyrealsense2（{os.path.basename(sys.executable)}）"))
            return
        while True:
            pipes = {}
            try:
                put_latest(self.out_q, ("cam_status", "枚举中…"))
                serials, timed_out = self._serials()
                if not serials:
                    put_latest(self.out_q, (
                        "cam_status",
                        "枚举超时（USB 未就绪，请重新插拔相机）"
                        if timed_out else "未发现相机"))
                    time.sleep(5.0 if timed_out else 2.0)
                    continue
                for sn in serials:
                    if self.sns and sn not in self.sns:
                        continue
                    try:
                        cfg = rs.config()
                        cfg.enable_device(sn)
                        # 主相机 640x480；腕部辅助相机用 424x240（数据量约 1/3），
                        # 实测三路同开可从 8fps 提升到 10~12fps，明显更流畅。
                        if not self.main_sn or sn == self.main_sn:
                            w, h = 640, 480
                        else:
                            w, h = 424, 240
                        cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8,
                                          self.fps)
                        pipe = rs.pipeline()
                        pipe.start(cfg)
                        pipes[sn] = pipe
                        if self._color_correct:
                            self._gains[sn] = self._estimate_gain(pipe)
                    except Exception:
                        continue
                if not pipes:
                    time.sleep(2.0)
                    continue
                put_latest(self.out_q, ("cam_status", f"{len(pipes)} 台在线"))
                fails = {}
                while pipes:
                    for sn, pipe in list(pipes.items()):
                        try:
                            fs = pipe.wait_for_frames(500)
                            frame = fs.get_color_frame()
                            if not frame:
                                continue
                            raw = np.asanyarray(frame.get_data())
                            gain = self._gains.get(sn)
                            if gain is not None:
                                raw = camcfg.apply_color_gain(raw, gain)
                            bgr = fit_panel(raw)
                            put_latest(self.out_q, (sn, bgr))
                            fails[sn] = 0
                        except Exception:
                            # 相机被拔掉/占线时 wait_for_frames 会一直超时，
                            # 单路反复失败不能拖累其它相机：连续 5 次就重建整组。
                            fails[sn] = fails.get(sn, 0) + 1
                            if fails[sn] >= 5:
                                raise
            except Exception:
                time.sleep(2.0)
            finally:
                for pipe in pipes.values():
                    try:
                        pipe.stop()
                    except Exception:
                        pass
                time.sleep(1.0)


# ----------------------------------------------------------------------
# 跟随模式（订阅抓取进程的 runtime_broadcast，不占用 CAN / 相机）
# ----------------------------------------------------------------------
class _WsState(object):
    """把 WS state 帧包装成与 PiperState 同名的只读字段，供 _render_real 使用。"""

    def __init__(self, d):
        self.joints = d.get("joints_deg") or [None] * 6
        self.pose = None
        self.gripper_mm = d.get("gripper_mm")
        self.gripper_torque = d.get("gripper_torque_nm")
        self.arm_status = d.get("arm_status")
        self.motion_status = None
        self.err_code = None
        self.motor_temp = None
        self.feedback_frames = 0


class WsFollower(threading.Thread):
    """订阅 ws://127.0.0.1:8765/，只显示关节 + 相机，不碰硬件。"""

    def __init__(self, real_q, cam_q, url="ws://127.0.0.1:8765/"):
        super().__init__(daemon=True)
        self.real_q = real_q
        self.cam_q = cam_q
        self.url = url

    def run(self):
        from websockets.sync.client import connect
        while True:
            try:
                with connect(self.url, open_timeout=2, close_timeout=1) as ws:
                    put_latest(self.real_q, ("real_status", "已连接（跟随）"))
                    put_latest(self.cam_q, ("cam_status", "跟随抓取进程"))
                    for raw in ws:
                        try:
                            msg = json.loads(raw)
                        except Exception:
                            continue
                        kind = msg.get("kind")
                        if kind == "state":
                            put_latest(self.real_q, ("real_state", _WsState(msg)))
                        elif kind == "camera":
                            bgr = self._decode(msg.get("jpeg"))
                            if bgr is not None:
                                put_latest(self.cam_q, ("cam1", fit_panel(bgr)))
            except Exception:
                put_latest(self.real_q, ("real_status", "等待抓取进程广播"))
                put_latest(self.cam_q, ("cam_status", "等待抓取进程广播"))
            time.sleep(1.0)

    @staticmethod
    def _decode(b64):
        if not b64:
            return None
        try:
            buf = np.frombuffer(base64.b64decode(b64), np.uint8)
            return cv2.imdecode(buf, cv2.IMREAD_COLOR)
        except Exception:
            return None


# ----------------------------------------------------------------------
# ArmRobotUA 官方上位机嵌入（Win32 SetParent，不修改官方程序）
# ----------------------------------------------------------------------
class ArmRobotEmbed(object):
    """把 ArmRobotUA 主窗口嵌入到选项卡容器中。

    原理：启动 exe -> 按 PID 枚举其主窗口 -> SetParent 到 Tk Frame 的 HWND，
    并改为 WS_CHILD 去掉标题栏。支持一键弹出为独立窗口、重新嵌入、关闭。
    """

    GWL_STYLE = -16
    WS_CHILD = 0x40000000
    WS_VISIBLE = 0x10000000
    WS_OVERLAPPEDWINDOW = 0x00CF0000
    SWP_NOZORDER = 0x0004
    SWP_FRAMECHANGED = 0x0020
    SWP_SHOWWINDOW = 0x0040
    SW_SHOW = 5

    def __init__(self, parent, exe_path, log):
        self.exe_path = exe_path
        self.log = log
        self.proc = None
        self.hwnd = None
        self.embedded = False

        bar = tk.Frame(parent, bg=T.BG_DARK)
        bar.pack(fill="x", padx=6, pady=6)
        for text, fn in [("启动并嵌入", self.start_embed),
                         ("启动独立窗口", self.start_detached),
                         ("重新嵌入", self.reattach),
                         ("弹出为独立窗口", self.detach),
                         ("关闭软件", self.close_app)]:
            T.make_button(bar, text, command=fn, kind="ghost").pack(side="left", padx=3)
        self.status_var = tk.StringVar(value="未启动")
        tk.Label(bar, textvariable=self.status_var, bg=T.BG_DARK, fg=T.AMBER,
                 font=("Microsoft YaHei", 9, "bold")).pack(side="left", padx=12)

        self.container = tk.Frame(parent, bg="black")
        self.container.pack(fill="both", expand=True, padx=6, pady=6)
        self.hint = tk.Label(self.container,
                             text="点击「启动并嵌入」把 ArmRobotUA 装进这里\n"
                                  "嵌入后监控台的三路相机在另一选项卡继续运行\n"
                                  f"程序路径: {exe_path}",
                             bg="black", fg=T.FG_DIM, justify="left")
        self.hint.pack(expand=True)
        self.container.bind("<Configure>", self._on_resize)

    # ---------------- 状态 ----------------
    def _set_status(self, text):
        self.container.after(0, lambda: self.status_var.set(text))

    def _ui_log(self, text):
        self.container.after(0, lambda: self.log(text))

    # ---------------- 启动 ----------------
    def start_embed(self):
        self._launch(embed=True)

    def start_detached(self):
        self._launch(embed=False)

    def _launch(self, embed):
        import subprocess
        if self.proc is not None and self.proc.poll() is None:
            self._ui_log("ArmRobotUA 已在运行")
            if embed:
                self.reattach()
            return
        if not os.path.isfile(self.exe_path):
            self._set_status("程序不存在")
            self._ui_log(f"找不到 ArmRobotUA: {self.exe_path}")
            return
        try:
            self.proc = subprocess.Popen([self.exe_path])
        except Exception as exc:
            self._ui_log(f"ArmRobotUA 启动失败: {exc}")
            return
        self._set_status("启动中...")
        self._ui_log(f"ArmRobotUA 已启动 (pid={self.proc.pid})")
        self._ui_log("注意：若 ArmRobotUA 用 CAN 连接真机，请给监控台加 --no-real，"
                     "避免两个程序同时占用 CAN 总线")
        if embed:
            threading.Thread(target=self._embed_worker, daemon=True).start()

    def _embed_worker(self):
        hwnd = self._wait_main_window(self.proc.pid, timeout=25.0)
        if hwnd is None:
            self._set_status("已启动（未找到主窗口，保持独立）")
            self._ui_log("未找到 ArmRobotUA 主窗口，保持独立窗口模式")
            return
        self.hwnd = hwnd
        time.sleep(1.0)          # 等 Qt 完成自绘，降低重父级闪烁
        self._embed()

    def _wait_main_window(self, pid, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout:
            wins = self._windows_of_pid(pid)
            if wins:
                return max(wins, key=self._window_area)
            time.sleep(0.5)
        return None

    # ---------------- Win32 ----------------
    @staticmethod
    def _u32():
        return ctypes.WinDLL("user32", use_last_error=True)

    @staticmethod
    def _set_style(hwnd, style):
        u32 = ArmRobotEmbed._u32()
        fn = getattr(u32, "SetWindowLongPtrW", None)
        if fn is not None:
            fn.restype = ctypes.c_ssize_t
            fn.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
        else:
            fn = u32.SetWindowLongW
            fn.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
        fn(hwnd, ArmRobotEmbed.GWL_STYLE, style)

    @staticmethod
    def _windows_of_pid(pid):
        u32 = ArmRobotEmbed._u32()
        found = []
        WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        @WNDENUMPROC
        def cb(hwnd, _lparam):
            if not u32.IsWindowVisible(hwnd):
                return True
            owner = wintypes.DWORD()
            u32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
            if owner.value == pid:
                found.append(hwnd)
            return True

        u32.EnumWindows(cb, 0)
        return found

    @staticmethod
    def _window_area(hwnd):
        rect = wintypes.RECT()
        ArmRobotEmbed._u32().GetWindowRect(hwnd, ctypes.byref(rect))
        return max(0, rect.right - rect.left) * max(0, rect.bottom - rect.top)

    def _embed(self):
        if self.hwnd is None:
            return
        try:
            u32 = self._u32()
            self.container.update_idletasks()
            cid = self.container.winfo_id()
            u32.SetParent(self.hwnd, cid)
            self._set_style(self.hwnd, self.WS_CHILD | self.WS_VISIBLE)
            w = max(self.container.winfo_width(), 400)
            h = max(self.container.winfo_height(), 300)
            u32.SetWindowPos(self.hwnd, 0, 0, 0, w, h,
                             self.SWP_NOZORDER | self.SWP_FRAMECHANGED | self.SWP_SHOWWINDOW)
            u32.MoveWindow(self.hwnd, 0, 0, w, h, True)
            u32.ShowWindow(self.hwnd, self.SW_SHOW)
            u32.UpdateWindow(self.hwnd)
            self.embedded = True
            self.container.after(0, self.hint.pack_forget)
            self._set_status("已嵌入")
            self._ui_log("ArmRobotUA 已嵌入监控台")
        except Exception as exc:
            self._set_status("嵌入失败（独立窗口运行）")
            self._ui_log(f"嵌入失败: {exc}，软件仍以独立窗口运行")

    def reattach(self):
        if self.hwnd is None and self.proc is not None and self.proc.poll() is None:
            threading.Thread(target=self._embed_worker, daemon=True).start()
            return
        self._embed()

    def detach(self):
        if self.hwnd is None:
            return
        try:
            u32 = self._u32()
            u32.SetParent(self.hwnd, 0)
            self._set_style(self.hwnd, self.WS_OVERLAPPEDWINDOW | self.WS_VISIBLE)
            u32.SetWindowPos(self.hwnd, 0, 80, 80, 1180, 800, self.SWP_NOZORDER)
            self.embedded = False
            self._set_status("独立窗口")
            self.container.after(0, lambda: self.hint.pack(expand=True))
        except Exception as exc:
            self._ui_log(f"弹出失败: {exc}")

    def _on_resize(self, event):
        if self.embedded and self.hwnd is not None:
            try:
                self._u32().MoveWindow(self.hwnd, 0, 0,
                                       max(event.width, 50), max(event.height, 50), True)
            except Exception:
                pass

    def close_app(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
            except Exception:
                pass
        self.proc = None
        self.hwnd = None
        self.embedded = False
        self._set_status("未启动")
        self.container.after(0, lambda: self.hint.pack(expand=True))

    def shutdown(self):
        """监控台退出时：只结束由我们启动的官方软件进程。"""
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
            except Exception:
                pass


COMMAND_HELP = [
    "---- 自然语言指令（运动类需先勾选「允许真机运动」）----",
    "抓取手术刀 / 拿止血钳 / 夹取镊子   识别抓取意图（监控台不执行）",
    "暂停 / 停止 / 急停 / 刹车          停止（按急停处理）",
    "回 Home / 回零 / 回原点            机械臂回 Home",
    "开夹爪 / 松爪   合夹爪 / 关爪      夹爪开合",
    "解除急停 / 取消急停                解除急停",
    "继续 / 恢复                        解除急停并恢复运行",
    "使能 / 上电   失能 / 下电          使能开关",
    "帮助 / help                        显示本帮助",
]


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------
class MonitorApp(object):
    def __init__(self, args):
        self.args = args
        self.stop_flag = threading.Event()
        self.real_out, self.real_cmd = queue.Queue(8), queue.Queue()
        self.cam_out = queue.Queue(8)
        self.photos = {}
        self._cam_map = {}
        self._last_draw = {}
        self._last_real_draw = 0.0
        self.real_worker = None
        self.follow = bool(getattr(args, "follow_ws", False))

        self.root = tk.Tk()
        self.root.title("手术器械抓取监控台")
        T.apply_root_theme(self.root)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self._build_statusbar()
        # 选项卡：监控台（三相机+机械臂数据） / ArmRobotUA 官方软件（窗口嵌入）
        self.notebook = ttk.Notebook(self.root)
        self.page_main = tk.Frame(self.notebook, bg=T.BG_DARK)
        self.page_arm = tk.Frame(self.notebook, bg=T.BG_DARK)
        self.notebook.add(self.page_main, text="  监控台  ")
        self.notebook.add(self.page_arm, text="  ArmRobotUA 官方软件  ")
        self.notebook.pack(fill="both", expand=True)

        self._build_toolbar(self.page_main)
        self._build_panels(self.page_main)
        self._build_side(self.page_main)
        self.arm_embed = ArmRobotEmbed(self.page_arm, args.arm_exe, self.log)
        if args.arm_app:
            self.root.after(500, self.arm_embed.start_embed)

        if self.follow:
            # 跟随模式：抓取进程独占 CAN/相机，这里只订阅它的广播
            self.mode_label.configure(text="● 跟随广播（只读）", fg=T.GREEN)
            self.arm_check.configure(state="disabled")
            # 跟随模式仍允许「解除急停」：删除 real_data/ESTOP 标志
            self.real_buttons[3].configure(state="normal")
            self.log(f"跟随广播：{args.ws_url}")
            WsFollower(self.real_out, self.cam_out, args.ws_url).start()
        else:
            if not args.no_real:
                self.real_worker = RealWorker(self.real_out, self.real_cmd, self.stop_flag)
                self.real_worker.start()
            if not args.no_cam:
                if args.sn:
                    want = {s.strip() for s in args.sn.split(",") if s.strip()}
                    self.log(f"相机过滤：{', '.join(sorted(want))}")
                else:
                    # 默认显示全部相机：主相机（config 记录）640x480，
                    # 其余腕部相机自动降为 424x240，降低带宽占用
                    want = set()
                CameraWorker(self.cam_out, want, fps=args.fps,
                             main_sn=camcfg.configured_serial()).start()

        # 默认按内容尺寸居中显示（不铺满全屏，避免四周大片留白）
        self.root.update_idletasks()
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        w = min(self.root.winfo_reqwidth(), max(1024, sw - 40))
        h = min(self.root.winfo_reqheight(), max(640, sh - 80))
        self.root.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 2)}")

        self.root.after(UI_TICK_MS, self._tick)
        if args.selftest:
            self.root.after(4000, self._selftest)

    # ---------------- UI 构建 ----------------
    def _build_toolbar(self, parent):
        bar = tk.Frame(parent, bg=T.BG_DARKEST)
        bar.pack(fill="x")
        left = tk.Frame(bar, bg=T.BG_DARKEST)
        left.pack(side="left", padx=18, pady=10)
        T.make_label(left, "手术器械抓取 · 监控台", fg="white", bg=T.BG_DARKEST,
                     font=T.FONT_HERO).pack(anchor="w")
        T.make_label(left, "RealSense 实时画面  ·  真机数据只读监控",
                     fg=T.FG_MUTED, bg=T.BG_DARKEST, font=T.FONT_UI).pack(anchor="w")

        right = tk.Frame(bar, bg=T.BG_DARKEST)
        right.pack(side="right", padx=16)
        self.cam_pill = self._pill(right, "相机 · 等待", T.AMBER)
        self.real_pill = self._pill(right, "真机 · 未连接", T.AMBER)
        T.make_button(right, "真机急停", kind="danger", command=self.estop,
                      padx=14, pady=6).pack(side="left", padx=(8, 0))

        tk.Frame(parent, bg=T.BORDER, height=1).pack(fill="x")

    def _pill(self, parent, text, color):
        """右侧状态胶囊（圆点 + 文案）。"""
        lbl = tk.Label(parent, text="● " + text, fg=color, bg=T.BG_PANEL,
                       font=T.FONT_BTN, padx=12, pady=6,
                       highlightthickness=1, highlightbackground=T.BORDER)
        lbl.pack(side="left", padx=6)
        return lbl

    def _build_panels(self, parent):
        main = tk.Frame(parent, bg=T.BG_DARK)
        main.pack(side="left", fill="both", expand=True, padx=(10, 4), pady=10)
        for c in range(2):
            main.columnconfigure(c, weight=1)
        for r in range(2):
            main.rowconfigure(r, weight=1)

        self.video = {}
        self.cam_title_labels = {}
        self.cam_state_labels = {}

        for i, (key, title) in enumerate([("cam1", "相机 1"), ("cam2", "相机 2"),
                                          ("cam3", "相机 3")]):
            card = T.card(main)
            card.grid(row=i // 2, column=i % 2, padx=6, pady=6, sticky="nsew")
            head = tk.Frame(card, bg=T.BG_PANEL)
            head.pack(fill="x", padx=10, pady=(8, 4))
            ttl = T.make_label(head, title, fg=T.FG_MAIN, bg=T.BG_PANEL,
                               font=("Microsoft YaHei", 10, "bold"))
            ttl.pack(side="left")
            state = T.make_label(head, "等待连接", fg=T.AMBER, bg=T.BG_PANEL,
                                 font=T.FONT_UI)
            state.pack(side="right")
            self.cam_title_labels[key] = ttl
            self.cam_state_labels[key] = state
            lbl = tk.Label(card, bg="#0b0d10", bd=0)
            lbl.pack(padx=8, pady=(0, 8), expand=True)
            self.video[key] = lbl
            self._set_panel(key, placeholder(f"CAMERA {i + 1}", "waiting for RealSense ..."))

        # 第四格：真实机械臂数据
        arm_card = T.card(main)
        arm_card.grid(row=1, column=1, padx=6, pady=6, sticky="nsew")
        head = tk.Frame(arm_card, bg=T.BG_PANEL)
        head.pack(fill="x", padx=10, pady=(8, 4))
        T.make_label(head, "真实机械臂 · PiPER", fg=T.FG_MAIN, bg=T.BG_PANEL,
                     font=("Microsoft YaHei", 10, "bold")).pack(side="left")
        self.real_status = T.make_label(head, "未连接", fg=T.AMBER, bg=T.BG_PANEL,
                                        font=T.FONT_UI)
        self.real_status.pack(side="right")
        self.real_text = tk.Text(arm_card, width=20, height=14, bg=T.BG_INPUT, fg=T.FG_MAIN,
                                 font=T.FONT_MONO, state="disabled", relief="flat",
                                 highlightthickness=0, padx=10, pady=8)
        self.real_text.pack(fill="both", expand=True, padx=8, pady=(0, 8))

    def _build_side(self, parent):
        side = tk.Frame(parent, bg=T.BG_DARK, width=360)
        side.pack(side="right", fill="y", padx=(4, 10), pady=10)
        side.pack_propagate(False)

        # ---- 真机控制 ----
        ctl = T.card(side, "真机控制")
        ctl.pack(fill="x", pady=(0, 10))
        self.mode_label = T.make_label(ctl, "● 只读监控", fg=T.AMBER, bg=T.BG_PANEL,
                                       font=T.FONT_BTN, anchor="w")
        self.mode_label.pack(fill="x", padx=12, pady=(0, 4))
        self.arm_var = tk.BooleanVar(value=False)
        self.arm_check = tk.Checkbutton(
            ctl, text="允许真机运动（确认周边安全）", variable=self.arm_var,
            command=self._on_arm_toggle, bg=T.BG_PANEL, fg=T.RED,
            selectcolor=T.BG_INPUT, activebackground=T.BG_PANEL,
            activeforeground=T.RED, font=T.FONT_UI, anchor="w")
        self.arm_check.pack(fill="x", padx=10, pady=(2, 6))
        grid = tk.Frame(ctl, bg=T.BG_PANEL)
        grid.pack(fill="x", padx=8, pady=(0, 10))
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)
        self.real_buttons = []
        for i, (text, cmd) in enumerate([("回 Home", "home"), ("夹爪开", "open"),
                                         ("夹爪合", "close"), ("解除急停", "clear_estop")]):
            b = T.make_button(grid, text, state="disabled",
                              command=lambda c=cmd: self._control(c))
            b.grid(row=i // 2, column=i % 2, sticky="ew", padx=3, pady=3)
            self.real_buttons.append(b)

        # ---- 文本指令 ----
        cmdbox = T.card(side, "文本指令")
        cmdbox.pack(fill="x", pady=(0, 10))
        row = tk.Frame(cmdbox, bg=T.BG_PANEL)
        row.pack(fill="x", padx=8, pady=8)
        self.cmd_entry = T.make_entry(row, width=20, justify="left",
                                      font=("Consolas", 10))
        self.cmd_entry.pack(side="left", fill="x", expand=True)
        self.cmd_entry.bind("<Return>", self._on_text_command)
        T.make_button(row, "执行", kind="primary",
                      command=lambda: self._on_text_command()).pack(side="left", padx=(6, 0))

        self.intent_label = T.make_label(cmdbox, "识别 → 待命", fg=T.FG_DIM,
                                         bg=T.BG_PANEL, font=T.FONT_UI, anchor="w")
        self.intent_label.pack(fill="x", padx=12, pady=(0, 2))

        chips = tk.Frame(cmdbox, bg=T.BG_PANEL)
        chips.pack(fill="x", padx=10, pady=(2, 6))
        for txt in ("抓取手术刀", "暂停", "回 Home", "开夹爪"):
            T.make_button(chips, txt, kind="ghost",
                          command=lambda t=txt: self._quick(t)).pack(side="left", padx=2)
        T.make_label(cmdbox, "支持口语化：抓取手术刀 / 暂停 / 急停 / 回零 / 开夹爪",
                     fg=T.FG_DIM, bg=T.BG_PANEL,
                     font=("Microsoft YaHei", 8)).pack(anchor="w", padx=12, pady=(0, 8))

        # ---- 日志 ----
        logbox = T.card(side, "日志")
        logbox.pack(fill="both", expand=True)
        self.log_text = tk.Text(logbox, width=20, height=8, bg=T.BG_INPUT, fg=T.FG_MUTED,
                                font=("Consolas", 9), state="disabled", relief="flat",
                                highlightthickness=0, padx=8, pady=6)
        self.log_text.pack(fill="both", expand=True, padx=8, pady=(0, 8))

    def _build_statusbar(self):
        self.status = T.make_label(self.root, "就绪", fg=T.FG_MUTED, bg=T.BG_DARKEST,
                                   anchor="w", padx=10, pady=3)
        self.status.pack(fill="x", side="bottom")

    # ---------------- 文本指令 ----------------
    def _on_text_command(self, event=None):
        text = self.cmd_entry.get().strip()
        self.cmd_entry.delete(0, "end")
        if text:
            self.log(f"> {text}")
            self.exec_command(text)

    def exec_command(self, text):
        from core import vla
        intent = vla.parse_command(text)
        action = intent.get("action")
        desc = vla.describe(intent)
        try:
            if action == "stop":
                self.estop()
                self._set_intent(desc)
            elif action == "clear_estop":
                self._control("clear_estop")
                self._set_intent(desc)
            elif action == "resume":
                self.stop_flag.clear()
                self.real_cmd.put(("clear_estop", None))
                self._set_intent(desc)
                self.log("已恢复运行（解除急停）")
            elif action == "enable":
                self.arm_var.set(True)
                self._on_arm_toggle()
                self._set_intent(desc)
            elif action == "disable":
                self.arm_var.set(False)
                self._on_arm_toggle()
                self._set_intent(desc)
            elif action == "home":
                self._real_motion(("home", None))
                self._set_intent(desc)
            elif action == "open":
                self._real_motion(("open", None))
                self._set_intent(desc)
            elif action == "close":
                self._real_motion(("close", None))
                self._set_intent(desc)
            elif action == "help":
                for line in COMMAND_HELP:
                    self.log(line)
                self._set_intent(desc)
            elif action == "grasp":
                self._set_intent(desc)
                self.log(f"已识别抓取意图（{desc}）。监控台不执行抓取，请到「真机抓取」运行。")
            elif action in ("reset", "list"):
                self._set_intent(desc)
                self.log(f"已识别「{desc}」，监控台不执行该动作。")
            else:
                self._set_intent(desc, ok=False)
                self.log(f"未识别：{text}   可试试「抓取手术刀」「暂停」「急停」「回Home」")
        except Exception as exc:
            self.log(f"指令执行失败: {exc}")

    def _quick(self, text):
        self.log(f"> {text}")
        self.exec_command(text)

    def _set_intent(self, desc, ok=True):
        if hasattr(self, "intent_label"):
            self.intent_label.configure(text=f"识别 → {desc}",
                                        fg=T.GREEN if ok else T.AMBER)

    def _control(self, cmd):
        """按钮入口：跟随模式下只允许清除急停标志（写/删 ESTOP 文件）。"""
        if self.follow:
            if cmd == "clear_estop":
                estop_flag.clear()
                self.log("已清除急停标志（确认现场安全）")
            else:
                self.log("跟随模式只读，不能控制真机")
            return
        self.real_cmd.put((cmd, None))

    def _real_motion(self, cmd):
        if self.follow:
            self.log("已拒绝：跟随模式没有 CAN 控制权，请到抓取进程操作")
            return
        if not self.arm_var.get():
            self.log("已拒绝：真机运动需先勾选「允许真机运动」（或输入 enable）")
            return
        self.real_cmd.put(cmd)

    def _on_arm_toggle(self):
        if self.follow:
            self.arm_var.set(False)
            self.log("跟随模式只读，不能使能真机")
            return
        enabled = self.arm_var.get()
        if enabled:
            self.real_cmd.put(("enable", None))
        for b in self.real_buttons:
            b.configure(state="normal" if enabled else "disabled")
        if hasattr(self, "mode_label"):
            self.mode_label.configure(text="● 已允许运动" if enabled else "● 只读监控",
                                      fg=T.GREEN if enabled else T.AMBER)

    def estop(self):
        if self.follow:
            # 抓取进程独占 CAN，但会在每个插值周期轮询 real_data/ESTOP（20Hz）。
            # 写标志文件即可让抓取进程在 50ms 内软停，与谁持有 CAN 无关。
            estop_flag.request("监控台跟随模式急停")
            self.log("!! 已写入急停标志，抓取进程将在 50ms 内软停 !!")
            return
        self.stop_flag.set()
        # estop 必须立即发出，不能排在阻塞的运动命令之后
        if self.real_worker is not None and self.real_worker.driver is not None:
            try:
                self.real_worker.driver.estop()
            except Exception:
                pass
        self.log("!! 真机急停已触发 !!")
        self.root.after(3000, self.stop_flag.clear)

    def log(self, text):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", time.strftime("[%H:%M:%S] ") + text + "\n")
        # 日志 Text 无上限会越写越慢：超过 400 行就砍掉前一半
        try:
            if int(self.log_text.index("end-1c").split(".")[0]) > 400:
                self.log_text.delete("1.0", "200.0")
        except Exception:
            pass
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _set_panel(self, key, bgr):
        ppm = to_ppm(bgr)
        img = tk.PhotoImage(data=ppm)
        self.video[key].configure(image=img)
        self.photos[key] = img
        self._last_frames = getattr(self, "_last_frames", {})
        self._last_frames[key] = bgr

    # ---------------- 周期刷新 ----------------
    def _tick(self):
        # 相机：先取每个 SN 的最新一帧（丢掉同 tick 内的中间帧），
        # 再按 CAM_UI_MIN_DT 限速重绘，避免 Tk 被 PPM 解码压满。
        cam_status = None
        latest = {}
        while True:
            try:
                kind, val = self.cam_out.get_nowait()
            except queue.Empty:
                break
            if kind == "cam_status":
                cam_status = val
            else:
                latest[kind] = val
        if cam_status is not None:
            self.status.configure(text=f"相机: {cam_status}")
            self.cam_pill.configure(text=f"● 相机 · {cam_status}", fg=T.GREEN)
        now = time.time()
        for sn, bgr in latest.items():
            if sn not in self._cam_map and len(self._cam_map) < 3:
                self._cam_map[sn] = f"cam{len(self._cam_map) + 1}"
            slot = self._cam_map.get(sn)
            if not slot:
                continue
            if now - self._last_draw.get(slot, 0.0) < CAM_UI_MIN_DT:
                continue
            self._last_draw[slot] = now
            self._set_panel(slot, bgr)
            if slot in self.cam_title_labels:
                self.cam_title_labels[slot].configure(text=f"相机 {slot[-1]} · {sn}")
                self.cam_state_labels[slot].configure(text="在线", fg=T.GREEN)

        real_state = None
        while True:
            try:
                kind, val = self.real_out.get_nowait()
            except queue.Empty:
                break
            if kind == "real_status":
                ok = val.startswith("已连接")
                self.real_status.configure(text=val, fg=T.GREEN if ok else T.AMBER)
                self.real_pill.configure(text=f"● 真机 · {'已连接' if ok else '未连接'}",
                                         fg=T.GREEN if ok else T.AMBER)
            elif kind == "real_log":
                self.log(val)
            elif kind == "real_state":
                real_state = val
        # 机械臂文本同样限速刷新（5Hz），避免 Text 反复删改造成闪烁与卡顿
        if real_state is not None and now - self._last_real_draw >= 0.2:
            self._last_real_draw = now
            self._render_real(real_state)

        self.root.after(UI_TICK_MS, self._tick)

    def _render_real(self, st):
        def fmt(v, nd=1):
            return "  --  " if v is None else f"{v:6.{nd}f}"
        lines = ["关节角(deg): " + " ".join(fmt(j) for j in st.joints)]
        if st.pose and st.pose[0] is not None:
            lines.append(f"末端 XYZ(mm): {fmt(st.pose[0])} {fmt(st.pose[1])} {fmt(st.pose[2])}")
            lines.append(f"末端 RPY(deg): {fmt(st.pose[3])} {fmt(st.pose[4])} {fmt(st.pose[5])}")
        lines.append(f"夹爪: {fmt(st.gripper_mm)} mm   扭矩: {fmt(st.gripper_torque, 2)} N·m")
        lines.append(f"状态: arm={st.arm_status} motion={st.motion_status} err={st.err_code}")
        if st.motor_temp and st.motor_temp[0] is not None:
            lines.append("电机温度(℃): " + " ".join(fmt(t, 0) for t in st.motor_temp))
        lines.append(f"反馈帧: {st.feedback_frames}")
        self.real_text.configure(state="normal")
        self.real_text.delete("1.0", "end")
        self.real_text.insert("1.0", "\n".join(lines))
        self.real_text.configure(state="disabled")

    # ---------------- 自测 / 退出 ----------------
    def _selftest(self):
        os.makedirs(os.path.join(_ROOT, "logs"), exist_ok=True)
        tiles = []
        for key in ("cam1", "cam2", "cam3"):
            frame = getattr(self, "_last_frames", {}).get(key)
            if frame is None:
                frame = placeholder(key.upper(), "no data")
            tiles.append(frame)
        top = np.hstack([tiles[0], tiles[1]])
        bottom = np.hstack([tiles[2], placeholder("ARM DATA", "see live text")])
        out = os.path.join(_ROOT, "logs", "monitor_selftest.png")
        cv2.imwrite(out, np.vstack([top, bottom]))
        print(f"[selftest] 已保存 {out}")
        print(f"[selftest] 真机状态: {self.real_status.cget('text')}")
        self.on_close()

    def on_close(self):
        self.stop_flag.set()
        self.arm_embed.shutdown()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    ap = argparse.ArgumentParser(description="手术器械抓取监控台")
    ap.add_argument("--selftest", action="store_true", help="4 秒后存图退出")
    ap.add_argument("--no-real", action="store_true")
    ap.add_argument("--no-cam", action="store_true")
    ap.add_argument("--follow-ws", action="store_true",
                    help="订阅抓取进程的 WS 广播（不占用 CAN/相机，只读显示）")
    ap.add_argument("--ws-url", default="ws://127.0.0.1:8765/",
                    help="跟随模式的广播地址（默认 ws://127.0.0.1:8765/）")
    ap.add_argument("--sn", default="",
                    help="只显示指定相机（逗号分隔）；默认显示全部相机")
    ap.add_argument("--fps", type=int, default=15,
                    help="每路相机取流帧率（默认 15；三路同时看不要超过 20）")
    ap.add_argument("--arm-exe",
                    default=os.environ.get("ARM_UA_EXE", os.path.join(
                        os.path.expanduser("~"), "Desktop",
                        "ArmRobotUA_V1.6.3.260828_release.exe")),
                    help="ArmRobotUA 官方软件路径（可用 ARM_UA_EXE 覆盖，"
                         "默认 ~/Desktop/ArmRobotUA_V1.6.3.260828_release.exe）")
    ap.add_argument("--arm-app", action="store_true", help="启动监控台时自动嵌入 ArmRobotUA")
    args = ap.parse_args()
    MonitorApp(args).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
