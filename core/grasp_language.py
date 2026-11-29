# -*- coding: utf-8 -*-
"""语言条件化抓取：把指令里的细粒度约束变成抓取偏好。

与 core/vla.py 的分工：
    vla.py            解析"抓什么"（工具 / 动作 / 次数）
    grasp_language.py 解析"怎么抓"（沿长轴的位置、夹持力度）

## 支持的条件

    抓中部 / 中间 / 正中          along_target = 0.5
    避开刀尖 / 远离尖端 / 别碰端部   along_target = 0.5，并收紧允许范围
    抓前端 / 靠前                along_target = 0.72
    抓尾部 / 刀柄 / 靠后          along_target = 0.28
    轻夹 / 别太紧 / 轻一点        force_n = 8N
    夹紧 / 夹牢 / 别掉 / 用力      force_n = 20N

## 两条落地路径

1) **规则条件（默认，无需重训）**：沿器械长轴把抓取点挪到目标归一化位置，
   并把语言先验乘进抓取网络的质量热图。
2) **网络条件（需重训）**：`to_vector()` 生成定长语义 embedding，GraspNet 的
   条件分支（FiLM）把它拼进特征图输入；权重未训练时初始化为恒等，不改变旧行为。
"""
import math
import os
import re

import numpy as np

# 语义 embedding 维度（与 core.grasp_net.COND_DIM 保持一致）
COND_DIM = 8

LIGHT_FORCE_N = float(os.environ.get("GRASP_LIGHT_FORCE_N", "8"))
STRONG_FORCE_N = float(os.environ.get("GRASP_STRONG_FORCE_N", "20"))


def _normalize(text):
    """小写、全角转半角、去空格标点，与 vla._normalize 同口径。"""
    t = (text or "").lower().strip()
    t = t.translate(str.maketrans(
        "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ０１２３４５６７８９，。！？；：、",
        "abcdefghijklmnopqrstuvwxyz0123456789,.!?;:_"))
    return re.sub(r"[\s,.;:!?，。！？；：、_]+", "", t)


class GraspConditioning(object):
    """一次抓取的语言条件（全部可选，None 表示不约束）。"""

    def __init__(self, along_target=None, along_span=0.20, avoid_tip=False,
                 force_n=None, text=""):
        self.along_target = along_target
        self.along_span = along_span
        self.avoid_tip = avoid_tip
        self.force_n = force_n
        self.text = text

    def __bool__(self):
        return any((self.along_target is not None, self.avoid_tip,
                    self.force_n is not None))

    def describe(self):
        parts = []
        if self.along_target is not None:
            if abs(self.along_target - 0.5) < 1e-6:
                parts.append(f"区域=中部(±{self.along_span * 100:.0f}%)")
            else:
                parts.append(f"区域={self.along_target:.2f}")
        if self.avoid_tip:
            parts.append("避开端部")
        if self.force_n is not None:
            parts.append(f"夹持力={self.force_n:g}N")
        return " ".join(parts) or "无附加条件"

    def to_vector(self):
        """定长语义 embedding，供 GraspNet 条件分支使用（float32, COND_DIM）。"""
        v = np.zeros(COND_DIM, np.float32)
        if self.along_target is not None:
            v[0] = (self.along_target - 0.5) * 2.0      # [-1, 1]
            v[1] = self.along_span
            v[4] = 1.0                                  # has_region
        v[2] = 1.0 if self.avoid_tip else 0.0
        if self.force_n is not None:
            v[3] = min(self.force_n / 30.0, 1.5)
            v[5] = 1.0                                  # has_force
        return v


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------
_AVOID_KWS = ("避开", "远离", "别碰", "不要碰", "别抓", "不要抓", "躲开")
_TIP_KWS = ("刀尖", "尖端", "端部", "头部", "尖")
_MIDDLE_KWS = ("抓中部", "中部", "正中", "中间", "中段", "中心")
_REAR_KWS = ("尾部", "后端", "柄", "靠后", "偏后", "握把")
_FRONT_KWS = ("前端", "靠前", "偏前", "头部")
_LIGHT_KWS = ("轻夹", "轻一点", "别太紧", "不要夹太紧", "轻力", "轻轻")
_STRONG_KWS = ("夹紧", "夹牢", "别掉", "夹稳", "用力", "重夹", "夹住")


def parse(text):
    """解析"怎么抓"的条件；没有细粒度约束时返回 None。"""
    tn = _normalize(text)
    if not tn:
        return None

    cond = GraspConditioning(text=text)

    if any(kw in tn for kw in _AVOID_KWS) and any(kw in tn for kw in _TIP_KWS):
        cond.along_target = 0.5
        cond.along_span = 0.15
        cond.avoid_tip = True
    elif any(kw in tn for kw in _MIDDLE_KWS):
        cond.along_target = 0.5
        cond.along_span = 0.18
    elif any(kw in tn for kw in _REAR_KWS):
        cond.along_target = 0.28
        cond.along_span = 0.22
    elif any(kw in tn for kw in _FRONT_KWS):
        cond.along_target = 0.72
        cond.along_span = 0.22

    if any(kw in tn for kw in _LIGHT_KWS):
        cond.force_n = LIGHT_FORCE_N
    elif any(kw in tn for kw in _STRONG_KWS):
        cond.force_n = STRONG_FORCE_N

    return cond if cond else None


# ---------------------------------------------------------------------------
# 规则条件：沿器械长轴重定位
# ---------------------------------------------------------------------------
def shift_toward(cond, pos, origin_xy, yaw, length, half_safe):
    """把抓取点沿器械长轴挪到 cond.along_target 对应位置。

    pos / origin_xy 为世界 XY（Z 不变），length 为器械全长，half_safe 为
    距端部的安全限位。无区域约束时原样返回。
    """
    if cond is None or cond.along_target is None or length <= 0:
        return pos
    ax, ay = math.cos(yaw), math.sin(yaw)
    along_now = (float(pos[0]) - float(origin_xy[0])) * ax + \
                (float(pos[1]) - float(origin_xy[1])) * ay
    target = max(-half_safe, min(half_safe,
                                 (float(cond.along_target) - 0.5) * float(length)))
    delta = target - along_now
    return (float(pos[0]) + delta * ax, float(pos[1]) + delta * ay, float(pos[2]))


def build_prior(cond, pr, crop_x0, crop_y0):
    """把区域条件变成抓取网络质量热图的像素级先验。

    与 demo_grasp._make_calib_prior 同思路：在掩码上估长轴，把像素投影成
    归一化位置 s，再按 |s - along_target| 做高斯加权（0.05~1）。
    """
    if cond is None or cond.along_target is None:
        return None
    mask = np.asarray(pr.get("mask"), bool)
    ys, xs = np.nonzero(mask)
    if xs.size < 10:
        return None
    u = xs.astype(np.float32) - float(crop_x0)
    v = ys.astype(np.float32) - float(crop_y0)
    u0, v0 = float(u.mean()), float(v.mean())
    cu, cv = u - u0, v - v0
    sxx, syy = float((cu * cu).mean()), float((cv * cv).mean())
    sxy = float((cu * cv).mean())
    phi = 0.5 * math.atan2(2 * sxy, sxx - syy)
    along = cu * math.cos(phi) + cv * math.sin(phi)
    half = float(np.percentile(np.abs(along), 98))
    if half < 1.0:
        return None
    target = float(cond.along_target)
    sigma = max(0.05, float(cond.along_span))

    def prior(xx, yy):
        a = (np.asarray(xx, np.float32) - u0) * math.cos(phi) + \
            (np.asarray(yy, np.float32) - v0) * math.sin(phi)
        s = np.clip(0.5 + a / (2.0 * half), 0.0, 1.0)
        w = np.exp(-((s - target) ** 2) / (2.0 * sigma ** 2))
        return 0.05 + 0.95 * w

    return prior


def combine_priors(*priors):
    """把多个像素先验相乘；全为 None 时返回 None。"""
    fns = [f for f in priors if f is not None]
    if not fns:
        return None
    if len(fns) == 1:
        return fns[0]

    def prior(xx, yy):
        out = np.ones_like(np.asarray(xx, np.float32))
        for fn in fns:
            out = out * np.asarray(fn(xx, yy), np.float32)
        return out

    return prior
