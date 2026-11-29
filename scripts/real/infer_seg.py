#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""单张 RGB-D 分割网络推理（调试验收入口）。

对一张图跑 seg_net，打印各类别像素数，可保存彩色叠加图与类别 mask。
支持 .npy / 16 位 png 深度，自动识别米制/毫米（复用 offline_infer 的读取逻辑）。

用法：
  python scripts/real/infer_seg.py --rgb a.png --depth a_depth.npy
  python scripts/real/infer_seg.py --rgb a.png --depth a_depth.npy \
      --model data/seg_net/seg_net_b.pt --save-viz logs/viz.png --save-mask logs/mask.png
"""
import argparse
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2
import numpy as np

from scripts.real.offline_infer import _read_depth

# 显示用调色板（BGR），按类别号取模。注意 perception.CLASS_COLORS 是
# 颜色分割用的 HSV 阈值，不是显示颜色，别混用。
_PALETTE = [(0, 0, 0), (0, 200, 0), (0, 120, 255), (255, 180, 0),
            (200, 0, 200), (0, 200, 200), (255, 90, 0), (120, 120, 255)]


def _color(c):
    return _PALETTE[c % len(_PALETTE)]


def main():
    ap = argparse.ArgumentParser(description="单张 RGB-D 分割网络推理")
    ap.add_argument("--rgb", required=True, help="RGB 图像路径")
    ap.add_argument("--depth", required=True, help="深度图路径（.npy 或 16 位 png）")
    ap.add_argument("--depth-scale", type=float, default=0.001)
    ap.add_argument("--model", default=os.path.join(_ROOT, "data", "seg_net", "seg_net_b.pt"))
    ap.add_argument("--save-viz", default="", help="保存彩色叠加图")
    ap.add_argument("--save-mask", default="", help="保存类别 mask（uint8 png，像素值=类别号）")
    args = ap.parse_args()

    from core import seg_net as gn

    raw = cv2.imdecode(np.fromfile(args.rgb, dtype=np.uint8), cv2.IMREAD_COLOR)
    if raw is None:
        raise SystemExit(f"无法读取 RGB 图: {args.rgb}")
    rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    depth = _read_depth(args.depth, args.depth_scale)
    valid = (depth > 0.05) & (depth < 2.5)
    print(f"深度: 有效占比={valid.mean() * 100:.1f}%  范围="
          f"{depth[valid].min():.3f}~{depth[valid].max():.3f} m" if valid.any() else "深度: 全无效")

    t0 = time.time()
    # 默认走 ensemble（默认+metal 双权重融合，与抓取主流程一致）；
    # 显式指定其它权重文件时才单权重推理。
    if args.model and os.path.abspath(args.model) != os.path.abspath(gn.MODEL_PATH):
        model = gn._cached_load(args.model)
        cls_map = gn.infer(model, rgb, depth)
    else:
        cls_map, conf_map = gn.infer_ensemble(rgb, depth, with_conf=True)
        fg = cls_map > 0
        if fg.any():
            print(f"前景平均置信度: {float(conf_map[fg].mean()):.3f}")
    dt = time.time() - t0
    print(f"推理耗时 {dt:.2f}s  类别: {gn.CLASS_NAMES}")
    for c, name in enumerate(gn.CLASS_NAMES):
        print(f"  {name:<10} {int((cls_map == c).sum()):>8d} px")

    if args.save_viz:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_viz)), exist_ok=True)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        overlay = bgr.copy()
        for c, name in enumerate(gn.CLASS_NAMES):
            if c == 0:
                continue
            overlay[cls_map == c] = _color(c)
        viz = cv2.addWeighted(overlay, 0.5, bgr, 0.5, 0)
        for i, name in enumerate(gn.CLASS_NAMES[1:]):
            c = i + 1
            color = _color(c)
            cv2.rectangle(viz, (8, 10 + 22 * i), (22, 24 + 22 * i), color, -1)
            cv2.putText(viz, name, (28, 23 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(args.save_viz, viz)
        print(f"叠加图: {args.save_viz}")
    if args.save_mask:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_mask)), exist_ok=True)
        cv2.imwrite(args.save_mask, cls_map.astype(np.uint8))
        print(f"mask:  {args.save_mask}")


if __name__ == "__main__":
    main()
