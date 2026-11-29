# -*- coding: utf-8 -*-
"""统一 UI 主题（监控台 / 启动枢纽共用）。

集中管理配色、字号与按钮工厂，避免各处硬编码导致样式不一致。
所有带颜色的 Tk 控件统一从这里取色；所有按钮经 make_button 创建。
"""
import tkinter as tk
from tkinter import ttk

# ===================== 配色（深色科技风）=====================
BG_DARKEST = "#0f1115"   # 窗口底 / 状态栏
BG_DARK    = "#16181d"   # 主面板底
BG_PANEL   = "#1f2430"   # 侧栏 / 卡片底
BG_CARD    = "#262c3a"   # 卡片 / 分区底
BG_HOVER   = "#2f3850"   # 悬停高亮
BG_INPUT   = "#11151c"   # 输入框底
FG_MAIN    = "#e5e7eb"   # 主文字
FG_MUTED   = "#9ca3af"   # 次要文字
FG_DIM     = "#6b7280"   # 占位 / 提示文字
ACCENT     = "#3b82f6"   # 主强调（蓝）
ACCENT_HOT = "#2563eb"
GREEN      = "#34d399"
AMBER      = "#f59e0b"
RED        = "#ef4444"
RED_DARK   = "#b91c1c"
BORDER     = "#374151"

# ===================== 字号 =====================
FONT_UI    = ("Microsoft YaHei", 9)
FONT_BTN   = ("Microsoft YaHei", 9, "bold")
FONT_MONO  = ("Consolas", 9)
FONT_TITLE = ("Microsoft YaHei", 12, "bold")
FONT_HERO  = ("Microsoft YaHei", 16, "bold")


# ===================== 按钮工厂 =====================
_BTN_BASE = dict(relief="flat", bd=0, cursor="hand2",
                 activeforeground="white", font=FONT_BTN)

_BTN_STYLES = {
    "normal":  dict(bg="#2d3748", fg="white", activebackground=ACCENT),
    "primary": dict(bg=ACCENT_HOT, fg="white", activebackground="#1d4ed8"),
    "success": dict(bg="#059669", fg="white", activebackground="#047857"),
    "danger":  dict(bg=RED_DARK, fg="white", activebackground=RED),
    "ghost":   dict(bg="#2d3748", fg=FG_MUTED, activebackground=BG_HOVER,
                    activeforeground=FG_MAIN, font=FONT_UI),
}


def make_button(parent, text, command=None, kind="normal", width=None, **kw):
    """统一按钮入口：kind ∈ normal/primary/success/danger/ghost。"""
    style = dict(_BTN_BASE)
    style.update(_BTN_STYLES.get(kind, _BTN_STYLES["normal"]))
    if width is not None:
        style["width"] = width
    style.update(kw)
    return tk.Button(parent, text=text, command=command, **style)


def make_label(parent, text="", fg=FG_MAIN, bg=BG_PANEL, font=FONT_UI, **kw):
    return tk.Label(parent, text=text, fg=fg, bg=bg, font=font, **kw)


def make_entry(parent, textvariable=None, width=10, justify="center", **kw):
    base = dict(bg=BG_INPUT, fg=FG_MAIN, insertbackground=FG_MAIN,
                font=FONT_MONO, relief="flat", highlightthickness=1,
                highlightbackground=BORDER, highlightcolor=ACCENT)
    base.update(kw)
    return tk.Entry(parent, textvariable=textvariable, width=width,
                    justify=justify, **base)


class NumberSpin(tk.Frame):
    """标签 + 减号 + 数字输入框 + 加号 的数值微调控件（回车/失焦自动提交）。"""

    def __init__(self, parent, label, value=0, vmin=-180, vmax=180, step=1,
                 on_change=None, bg=BG_PANEL):
        super().__init__(parent, bg=bg)
        self.vmin, self.vmax, self.step = vmin, vmax, step
        self.on_change = on_change
        self.var = tk.StringVar(value=str(int(round(value))))
        make_label(self, label, fg=FG_MAIN, bg=bg, width=3, anchor="w").pack(side="left")
        make_button(self, "−", command=self._dec, kind="ghost", padx=8, pady=1).pack(side="left", padx=2)
        self._entry = make_entry(self, textvariable=self.var, width=5)
        self._entry.pack(side="left", padx=2)
        self._entry.bind("<Return>", lambda e: self._commit())
        self._entry.bind("<FocusOut>", lambda e: self._commit())
        make_button(self, "+", command=self._inc, kind="ghost", padx=8, pady=1).pack(side="left", padx=2)

    def _val(self):
        try:
            return float(self.var.get())
        except ValueError:
            return 0.0

    def _clamp(self, v):
        return max(self.vmin, min(self.vmax, v))

    def _inc(self):
        self.set(self._val() + self.step)

    def _dec(self):
        self.set(self._val() - self.step)

    def _commit(self):
        self.set(self._val())

    def set(self, v):
        v = self._clamp(v)
        self.var.set(f"{int(round(v))}")
        if self.on_change:
            self.on_change(v)

    def get(self):
        return self._val()


def card(parent, title=None, bg=BG_PANEL):
    """带标题的分区容器。"""
    box = tk.Frame(parent, bg=bg, highlightthickness=1,
                   highlightbackground=BORDER)
    if title:
        make_label(box, title, fg=FG_MUTED, bg=bg,
                   font=("Microsoft YaHei", 9, "bold")).pack(
            anchor="w", padx=10, pady=(8, 2))
    return box


def apply_root_theme(root):
    """给顶层窗口统一背景与 ttk 选项卡样式。"""
    root.configure(bg=BG_DARK)
    try:
        st = ttk.Style()
        st.theme_use("clam")
        st.configure("TNotebook", background=BG_DARK, borderwidth=0)
        st.configure("TNotebook.Tab", background=BG_PANEL, foreground=FG_MUTED,
                     padding=(20, 9), font=FONT_UI)
        st.map("TNotebook.Tab",
               background=[("selected", ACCENT_HOT)],
               foreground=[("selected", "white")])
        st.configure("TFrame", background=BG_DARK)
    except tk.TclError:
        pass
