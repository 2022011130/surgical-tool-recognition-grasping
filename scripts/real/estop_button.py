# -*- coding: utf-8 -*-
"""桌面急停按钮（独立小程序）。

用法：
    python scripts/real/estop_button.py
    python scripts/real/estop_button.py --selftest   # 自检 1.5s 后退出

按一下红色按钮：
  1. 写入 real_data/ESTOP 标志；
  2. demo_grasp / 监控台在 50ms 内轮询到标志，停止下发新目标并保持当前位置
     （软停，不会因为失能而在重力下坠落）；
  3. 扬声器提示音。

如果 2 秒内机械臂仍在动（说明主程序卡死），请直接关闭 24V 电源。
"""
import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import tkinter as tk
from tkinter import messagebox

from core import estop as estop_flag

BG = "#111827"
RED = "#dc2626"
RED_HOVER = "#ef4444"
FG = "#e5e7eb"
FG_DIM = "#9ca3af"


class EstopButton:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("急停 · EMERGENCY STOP")
        self.root.geometry("380x340+40+60")
        self.root.configure(bg=BG)
        self.root.attributes("-topmost", True)
        self.root.minsize(340, 300)

        tk.Label(self.root, text="急 停", bg=BG, fg=FG,
                 font=("Microsoft YaHei", 18, "bold")).pack(pady=(14, 2))
        tk.Label(self.root, text="按下后立即停止下发，保持当前位置",
                 bg=BG, fg=FG_DIM, font=("Microsoft YaHei", 9)).pack()

        self.btn = tk.Button(
            self.root, text="停 止", command=self.press,
            bg=RED, fg="white", activebackground=RED_HOVER, activeforeground="white",
            font=("Microsoft YaHei", 30, "bold"), relief="flat", bd=0,
            cursor="hand2", height=3)
        self.btn.pack(fill="both", expand=True, padx=22, pady=14)
        self.btn.bind("<Enter>", lambda e: self.btn.configure(bg=RED_HOVER))
        self.btn.bind("<Leave>", lambda e: self.btn.configure(bg=RED))

        self.status = tk.Label(self.root, text="待命（未触发）", bg=BG, fg=FG_DIM,
                               font=("Microsoft YaHei", 10, "bold"))
        self.status.pack(pady=(0, 6))

        bottom = tk.Frame(self.root, bg=BG)
        bottom.pack(fill="x", padx=18, pady=(0, 12))
        tk.Button(bottom, text="解除急停", command=self.reset,
                  bg="#374151", fg=FG, activebackground="#4b5563",
                  activeforeground=FG, relief="flat", bd=0, cursor="hand2",
                  font=("Microsoft YaHei", 9)).pack(side="left")
        tk.Label(bottom,
                 text="命令行窗不慌，按钮常驻最上层",
                 bg=BG, fg="#6b7280", font=("Microsoft YaHei", 8)).pack(side="right")

        self.root.after(300, self._poll)

    # ---------------- 动作 ----------------
    def press(self):
        estop_flag.request("桌面急停按钮")
        try:
            import winsound
            winsound.MessageBeep(0x00000040)   # MB_ICONASTERISK
            winsound.Beep(1200, 220)
        except Exception:
            pass
        self.status.configure(text="已发送停止请求 · 保持当前位置", fg="#f87171")
        self.root.bell()

    def reset(self):
        if not messagebox.askyesno(
                "解除急停", "确认现场已安全、机械臂周围无人？\n解除后才能继续下发运动指令。"):
            return
        estop_flag.clear()
        self.status.configure(text="已解除 · 可以继续", fg="#34d399")

    def _poll(self):
        if estop_flag.requested():
            self.status.configure(text="急停中（等待解除）", fg="#f87171")
        return self.root.after(400, self._poll)

    def run(self):
        self.root.mainloop()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="自检后自动退出")
    args = ap.parse_args(argv)

    app = EstopButton()
    if args.selftest:
        def _check():
            app.press()
            assert estop_flag.requested(), "急停标志未写入"
            ok = os.path.exists(estop_flag.FLAG_PATH)
            print("[selftest] flag =", ok, estop_flag.FLAG_PATH, flush=True)
            estop_flag.clear()
            app.root.destroy()
        app.root.after(800, _check)
        app.run()
        return 0 if not estop_flag.requested() else 1
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
