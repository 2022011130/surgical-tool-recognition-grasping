# -*- coding: utf-8 -*-
"""OpenCV 窗口统一 HUD 皮肤（标题栏 / 状态栏 / 徽章 / 圆角标签 / 图例）。

真机识别（real_detect）与相机查看器（rs_viewer）共用，配色与 core/ui_theme 对齐，
形成统一的深色科技风。只依赖 numpy + cv2，不依赖 tkinter。
"""
import cv2
import numpy as np

# ---------------- 配色（BGR，与 ui_theme 对应） ----------------
BG        = (21, 17, 15)      # #0f1115
PANEL     = (48, 36, 31)      # #1f2430
CARD      = (58, 44, 38)      # #262c3a
BORDER    = (81, 71, 55)      # #374151
FG        = (235, 231, 229)   # #e5e7eb
FG_MUTED  = (175, 163, 156)   # #9ca3af
FG_DIM    = (128, 114, 107)   # #6b7280
ACCENT    = (246, 130, 59)    # #3b82f6
GREEN     = (153, 211, 52)    # #34d399
AMBER     = (11, 158, 245)    # #f59e0b
RED       = (68, 68, 239)     # #ef4444
WHITE     = (255, 255, 255)

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text_size(text, scale=0.46, thick=1):
    return cv2.getTextSize(text, _FONT, scale, thick)[0]


def rounded_rect(img, p1, p2, color, radius=8, thickness=-1):
    """圆角矩形（thickness<0 填充，>0 描边）。"""
    x1, y1 = int(p1[0]), int(p1[1])
    x2, y2 = int(p2[0]), int(p2[1])
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    r = int(max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2)))
    if thickness > 0 or r <= 0:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        return
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r),
                   (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(img, (cx, cy), r, color, -1)


def _band(img, y0, y1, alpha=0.86):
    """把 [y0,y1) 横向区域压成深色半透明底。"""
    roi = img[y0:y1]
    if roi.size == 0:
        return
    overlay = np.empty_like(roi)
    overlay[:] = BG
    img[y0:y1] = cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0)


def header(img, title, subtitle="", badges=None, height=52):
    """顶部标题栏：标题 + 副标题 + 右侧徽章列表 [(text, color), ...]。"""
    h, w = img.shape[:2]
    height = min(height, h)
    _band(img, 0, height, 0.88)
    cv2.line(img, (0, height - 1), (w, height - 1), ACCENT, 2)
    cv2.putText(img, title, (16, min(34, height - 14)), _FONT, 0.72, WHITE, 2, cv2.LINE_AA)
    if subtitle:
        tw = _text_size(title, 0.72, 2)[0]
        cv2.putText(img, subtitle, (16 + tw + 14, min(33, height - 15)),
                    _FONT, 0.44, FG_MUTED, 1, cv2.LINE_AA)
    if badges:
        x = w - 14
        cy = height // 2
        for text, color in reversed(badges):
            tw, th = _text_size(text, 0.46, 1)
            bw, bh = tw + 34, 26
            x -= bw
            rounded_rect(img, (x, cy - bh // 2), (x + bw, cy + bh // 2), CARD, 12, -1)
            cv2.circle(img, (x + 12, cy), 4, color, -1)
            cv2.putText(img, text, (x + 22, cy + th // 2), _FONT, 0.46, FG, 1, cv2.LINE_AA)
            x -= 8
    return img


def footer(img, text, color=FG_MUTED, height=30):
    """底部状态栏。"""
    h, w = img.shape[:2]
    height = min(height, h)
    y0 = h - height
    _band(img, y0, h, 0.86)
    cv2.line(img, (0, y0), (w, y0), BORDER, 1)
    cv2.putText(img, text, (14, h - 10), _FONT, 0.46, color, 1, cv2.LINE_AA)
    return img


def tag(img, org, text, color, fg=WHITE, scale=0.46):
    """圆角小标签（左侧色点 + 文字），org 为左上角坐标。"""
    x, y = int(org[0]), int(org[1])
    tw, th = _text_size(text, scale, 1)
    bw, bh = tw + 30, max(th + 16, 24)
    h, w = img.shape[:2]
    x = max(0, min(x, w - bw - 1))
    y = max(0, min(y, h - bh - 1))
    rounded_rect(img, (x, y), (x + bw, y + bh), (24, 24, 24), 8, -1)
    rounded_rect(img, (x, y), (x + bw, y + bh), BORDER, 8, 1)
    cv2.circle(img, (x + 12, y + bh // 2), 4, color, -1)
    cv2.putText(img, text, (x + 22, y + bh - 8), _FONT, scale, fg, 1, cv2.LINE_AA)
    return bw, bh


def legend(img, items, y=68, width=176, title="类别"):
    """右上角类别图例。items: [(label, color, active_bool), ...]。"""
    if not items:
        return
    x = img.shape[1] - width - 14
    row_h = 24
    box_h = 30 + len(items) * row_h
    rounded_rect(img, (x, y), (x + width, y + box_h), (18, 18, 18), 10, -1)
    rounded_rect(img, (x, y), (x + width, y + box_h), BORDER, 10, 1)
    cv2.putText(img, title, (x + 12, y + 21), _FONT, 0.44, FG_MUTED, 1, cv2.LINE_AA)
    for i, (label, color, active) in enumerate(items):
        cy = y + 40 + i * row_h
        c = color if active else FG_DIM
        t = FG if active else FG_DIM
        cv2.circle(img, (x + 16, cy - 4), 4, c, -1)
        cv2.putText(img, label, (x + 28, cy), _FONT, 0.44, t, 1, cv2.LINE_AA)
        mark = "✓" if active else "—"
        cv2.putText(img, mark, (x + width - 26, cy), _FONT, 0.44, c, 1, cv2.LINE_AA)
    return img
