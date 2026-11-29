#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""手术器械抓取 · 控制中心（统一启动枢纽）

把所有小程序集中到一个窗口：仿真演示 / 真机操作 / 数据采集 / 工具调试，
每个功能一张卡片，标好名称与说明，点「启动」即在新窗口打开对应程序。

用法：
  python scripts/launcher_hub.py
  或双击 launch\\start_hub.bat
"""
import os
import sys
import threading
import tkinter as tk

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core import ui_theme as T

_LAUNCH_DIR = os.path.join(_ROOT, "launch")

# 每个小程序的元信息：分组 → [卡片]
APPS = [
    ("实时监控", [
        {"name": "监控台", "bat": "start_monitor.bat", "emoji": "🖥️",
         "desc": "三路 RealSense + 真机数据同屏"},
    ]),
    ("仿真演示", [
        {"name": "仿真抓取演示", "bat": "start_sim_demo.bat", "emoji": "🤖",
         "desc": "PyBullet 3D 窗口，自动循环抓取三件器械"},
    ]),
    ("真机操作", [
        {"name": "真机抓取", "bat": "start_real_grasp.bat", "emoji": "🦾",
         "desc": "PiPER 真机抓取（需 24V + CAN + 相机对齐）", "warn": True},
        {"name": "真机识别（纯视觉）", "bat": "start_real_detect.bat", "emoji": "👁️",
         "desc": "RealSense 识别器械，不接臂、不下发动作"},
        {"name": "真机自检", "bat": "start_setup_check.bat", "emoji": "🧪",
         "desc": "通电后检查 CAN / 关节 / 急停 / 夹爪状态"},
    ]),
    ("数据与工具", [
        {"name": "采集真实数据", "bat": "start_collect_data.bat", "emoji": "📸",
         "desc": "D435 连拍 30 帧，用于微调分割网络"},
        {"name": "相机查看器", "bat": "start_viewer.bat", "emoji": "📷",
         "desc": "实时预览 RealSense 画面"},
    ]),
]


class LauncherHub(object):
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("手术器械抓取 · 控制中心")
        self.root.geometry("960x660")
        self.root.minsize(860, 600)
        T.apply_root_theme(self.root)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self._build_header()
        self._build_body()
        self._build_footer()

        # 后台探测硬件状态（不阻塞 UI）
        threading.Thread(target=self._probe_hardware, daemon=True).start()

    # ---------------- 头部 ----------------
    def _build_header(self):
        head = tk.Frame(self.root, bg=T.BG_DARKEST)
        head.pack(fill="x")

        left = tk.Frame(head, bg=T.BG_DARKEST)
        left.pack(side="left", padx=24, pady=16)
        tk.Label(left, text="手术器械抓取 · 控制中心", bg=T.BG_DARKEST,
                 fg="white", font=T.FONT_HERO).pack(anchor="w")
        tk.Label(left, text="点下方卡片的「启动」即可在新窗口打开对应程序  ·  所有小程序共享同一套主题",
                 bg=T.BG_DARKEST, fg=T.FG_MUTED, font=T.FONT_UI).pack(anchor="w", pady=(2, 0))

        # 硬件状态徽章（右上角）
        right = tk.Frame(head, bg=T.BG_DARKEST)
        right.pack(side="right", padx=24)
        self.badge_arm = self._make_badge(right, "真机", "检测中")
        self.badge_arm.pack(side="right", padx=6)
        self.badge_cam = self._make_badge(right, "相机", "检测中")
        self.badge_cam.pack(side="right", padx=6)

    def _make_badge(self, parent, label, value):
        bar = tk.Frame(parent, bg=T.BG_PANEL, highlightthickness=1,
                       highlightbackground=T.BORDER)
        tk.Label(bar, text=f" {label} ", bg=T.BG_PANEL, fg=T.FG_MUTED,
                 font=T.FONT_UI).pack(side="left", padx=(8, 2), pady=4)
        dot = tk.Label(bar, text="●", bg=T.BG_PANEL, fg=T.AMBER,
                       font=("Microsoft YaHei", 8))
        dot.pack(side="left")
        val = tk.Label(bar, textvariable=tk.StringVar(value=value), bg=T.BG_PANEL,
                       fg=T.FG_MAIN, font=("Microsoft YaHei", 9, "bold"))
        val.pack(side="left", padx=(2, 8))
        bar.dot = dot
        bar.val = val
        return bar

    def _set_badge(self, badge, text, color):
        badge.val.configure(text=text)
        badge.dot.configure(fg=color)

    # ---------------- 主体 ----------------
    def _build_body(self):
        wrap = tk.Frame(self.root, bg=T.BG_DARK)
        wrap.pack(fill="both", expand=True, padx=18, pady=12)

        # 两列布局
        left = tk.Frame(wrap, bg=T.BG_DARK)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))
        right = tk.Frame(wrap, bg=T.BG_DARK)
        right.pack(side="left", fill="both", expand=True, padx=(8, 0))

        columns = [left, right]
        for idx, (group, apps) in enumerate(APPS):
            col = columns[idx % 2]
            self._build_group(col, group, apps)

    def _build_group(self, parent, title, apps):
        sec = tk.Frame(parent, bg=T.BG_DARK)
        sec.pack(fill="x", pady=(0, 12))
        tk.Label(sec, text=title, bg=T.BG_DARK, fg=T.ACCENT,
                 font=("Microsoft YaHei", 10, "bold")).pack(anchor="w", pady=(0, 4))
        for app in apps:
            self._build_card(sec, app)

    def _build_card(self, parent, app):
        card = tk.Frame(parent, bg=T.BG_PANEL, highlightthickness=1,
                        highlightbackground=T.BORDER, cursor="hand2")
        card.pack(fill="x", pady=3)

        left = tk.Frame(card, bg=T.BG_PANEL)
        left.pack(side="left", fill="both", expand=True, padx=12, pady=10)
        tk.Label(left, text=f"{app['emoji']}  {app['name']}", bg=T.BG_PANEL,
                 fg="white", font=("Microsoft YaHei", 10, "bold"),
                 anchor="w").pack(fill="x")
        desc = app["desc"]
        if app.get("warn"):
            desc = "⚠ " + desc
        tk.Label(left, text=desc, bg=T.BG_PANEL, fg=T.FG_MUTED,
                 font=("Microsoft YaHei", 8), anchor="w",
                 wraplength=360, justify="left").pack(fill="x", pady=(2, 0))

        kind = "danger" if app.get("warn") else "primary"
        T.make_button(card, "启 动", command=lambda a=app: self._launch(a),
                      kind=kind, width=7).pack(side="right", padx=12)

        # 悬停高亮
        def on_enter(_e, c=card):
            c.configure(bg=T.BG_CARD, highlightbackground=T.ACCENT)
            for w in c.winfo_children():
                try:
                    w.configure(bg=T.BG_CARD)
                    for sub in w.winfo_children():
                        try:
                            sub.configure(bg=T.BG_CARD)
                        except tk.TclError:
                            pass
                except tk.TclError:
                    pass

        def on_leave(_e, c=card):
            c.configure(bg=T.BG_PANEL, highlightbackground=T.BORDER)
            for w in c.winfo_children():
                try:
                    w.configure(bg=T.BG_PANEL)
                    for sub in w.winfo_children():
                        try:
                            sub.configure(bg=T.BG_PANEL)
                        except tk.TclError:
                            pass
                except tk.TclError:
                    pass

        card.bind("<Enter>", on_enter)
        card.bind("<Leave>", on_leave)

    # ---------------- 底部 ----------------
    def _build_footer(self):
        foot = tk.Frame(self.root, bg=T.BG_DARKEST)
        foot.pack(fill="x", side="bottom")

        links = tk.Frame(foot, bg=T.BG_DARKEST)
        links.pack(fill="x", padx=18, pady=(6, 0))
        for text, target in [("打开项目目录", _ROOT),
                             ("打开日志目录", os.path.join(_ROOT, "logs")),
                             ("打开配置目录", os.path.join(_ROOT, "config")),
                             ("打开采集数据", os.path.join(_ROOT, "real_data"))]:
            tk.Label(links, text=text, bg=T.BG_DARKEST, fg=T.ACCENT,
                     font=T.FONT_UI, cursor="hand2").pack(side="left", padx=(0, 18))
            links.winfo_children()[-1].bind(
                "<Button-1>", lambda _e, t=target: self._open_folder(t))

        self.status = tk.Label(foot, text="就绪", anchor="w", bg=T.BG_DARKEST,
                               fg=T.FG_MUTED, font=T.FONT_UI, padx=18, pady=6)
        self.status.pack(fill="x")

    # ---------------- 动作 ----------------
    def _launch(self, app):
        path = os.path.join(_LAUNCH_DIR, app["bat"])
        if not os.path.isfile(path):
            self._set_status(f"找不到启动器: {app['bat']}", T.RED)
            return
        try:
            os.startfile(path)   # Windows: 如同双击，在新可见窗口打开
            self._set_status(f"已启动：{app['name']}（{app['bat']}）", T.GREEN)
        except Exception as exc:
            try:
                import subprocess
                subprocess.Popen(["cmd", "/c", "start", "", path],
                                 shell=True, cwd=_ROOT)
                self._set_status(f"已启动：{app['name']}", T.GREEN)
            except Exception as e2:
                self._set_status(f"启动失败 {app['name']}: {e2}", T.RED)

    def _open_folder(self, path):
        if os.path.isdir(path):
            os.startfile(path)
            self._set_status(f"已打开：{path}", T.FG_MAIN)
        else:
            self._set_status(f"目录不存在：{path}", T.AMBER)

    def _set_status(self, text, color=T.FG_MUTED):
        self.status.configure(text=text, fg=color)

    # ---------------- 硬件探测 ----------------
    def _probe_hardware(self):
        # 相机
        try:
            import pyrealsense2 as rs
            n = len(list(rs.context().query_devices()))
            self.root.after(0, lambda: self._set_badge(
                self.badge_cam, f"{n} 台在线" if n > 0 else "未连接",
                T.GREEN if n > 0 else T.FG_DIM))
        except Exception:
            self.root.after(0, lambda: self._set_badge(self.badge_cam, "无驱动", T.AMBER))

        # 真机（快速探测：尝试读一次状态，失败即未连接）
        try:
            sys.path.insert(0, _ROOT)
            from core.piper_driver import PiperDriver
            d = PiperDriver()
            d.open()
            d.read()
            d.close()
            self.root.after(0, lambda: self._set_badge(self.badge_arm, "已连接", T.GREEN))
        except Exception:
            self.root.after(0, lambda: self._set_badge(self.badge_arm, "未连接", T.FG_DIM))

    def run(self):
        self.root.mainloop()

    def on_close(self):
        self.root.destroy()


if __name__ == "__main__":
    LauncherHub().run()
