# -*- coding: utf-8 -*-
"""抓取点可视化预览（只读相机 + 识别，不碰机械臂）。

在相机画面上叠加：器械掩码、长轴、沿长轴每 10mm 的候选点、以及历史手动示教
的三个抓取点（黄十字）与三个放置点（黄方块）。用于把"红圈应有的抓取点"换算
成基座坐标，再据此设定抓取点沿轴偏移。

用法：
  python scripts/real/preview_grasp_points.py [输出目录]
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2
import numpy as np

from core import camera
from core import perception

# 手动示教记录（基座坐标，米）：抓取点与放置点
TAUGHT_GRASP = {
    "1": (0.1997, -0.2695, 0.1387),
    "2": (0.2871, -0.2781, 0.1378),
    "3": (0.2607, -0.3376, 0.1382),
}
TAUGHT_PLACE = {
    "A": (0.2679, 0.0455, 0.1345),
    "B": (0.2962, -0.0126, 0.1352),
    "C": (0.2705, -0.0631, 0.1350),
}


def _pt(pr, dx, dy):
    return [pr["pos"][0] + dx, pr["pos"][1] + dy, pr["pos"][2]]


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        _ROOT, "real_data", "logs", "grasp_preview")
    os.makedirs(out_dir, exist_ok=True)
    sn = os.environ.get("REAL_CAMERA_SERIAL") or None
    src = camera.RealSenseSource(serial=sn)
    src.start()
    try:
        # 自动曝光需要几帧才能稳定：刚启动时画面偏暗，直接识别会全丢
        import time as _time
        for _ in range(25):
            src.grab()
            _time.sleep(0.06)
        rgb, depth = src.grab()
    finally:
        src.stop()
    perception.set_source(lambda: (rgb, depth))
    (rot, trans), ext_src = camera.real_extrinsics()
    perception.set_extrinsics(rot, trans)
    print(f"[preview] 相机={src.serial or sn} 外参={ext_src} 图像={rgb.shape} "
          f"亮度均值={float(rgb.mean()):.1f}")
    _gain = float(os.environ.get("PREVIEW_GAIN", "1.0"))
    if _gain > 1.0:
        rgb = np.clip(rgb.astype(np.float32) * _gain, 0, 255).astype(np.uint8)
        print(f"[preview] 亮度增益 x{_gain:g} -> 均值={float(rgb.mean()):.1f}")

    raw_path = os.path.join(out_dir, "raw_frame.png")
    cv2.imwrite(raw_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    print(f"[preview] 原始帧: {raw_path}")

    q = os.environ.get("PERCEPTION_QUERY", "scalpel.hemostat.forceps")
    found = perception.detect_tools(query=q) or {}
    print(f"[preview] 识别到 {len(found)} 件: {sorted(found)}")
    if not found and os.environ.get("OPEN_VOCAB_PIXEL_ROI"):
        print("[preview] ROI 内未检出，去掉 ROI 重试一次（仅诊断）")
        os.environ.pop("OPEN_VOCAB_PIXEL_ROI", None)
        found = perception.detect_tools(query=q) or {}
        print(f"[preview] 去 ROI 后识别到 {len(found)} 件: {sorted(found)}")
    vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    R = np.asarray(rot, dtype=float).reshape(3, 3)
    print(f"[preview] 相机右方向(基座系)=({R[0,0]:+.3f},{R[1,0]:+.3f},{R[2,0]:+.3f}) "
          f"上=({R[0,1]:+.3f},{R[1,1]:+.3f},{R[2,1]:+.3f})")
    # 历史示教抓取点始终画出（即使本帧识别不到）
    for name, (tx, ty, _tz) in TAUGHT_GRASP.items():
        _u, _v, _ = perception.project([[tx, ty, 0.03]])
        u, v = int(round(_u[0])), int(round(_v[0]))
        cv2.drawMarker(vis, (u, v), (0, 255, 255), cv2.MARKER_CROSS, 12, 2)
        cv2.putText(vis, f"T{name}", (u + 7, v + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)


    for key, pr in found.items():
        m = (pr["mask"] > 0).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (0, 255, 0), 1)
        yaw = float(pr["yaw"])
        ax, ay = np.cos(yaw), np.sin(yaw)
        print(f"\n[{key}] pos=({pr['pos'][0]:.4f},{pr['pos'][1]:.4f},"
              f"{pr['pos'][2]:.4f}) yaw={np.degrees(yaw):.1f}° "
              f"len={pr['length']*1000:.0f}mm w={pr['width']*1000:.1f}mm "
              f"px={pr['pixels']}")
        # 沿长轴每 10mm 一个候选点（红点，标注 mm 偏移）
        for d_mm in range(-90, 91, 10):
            d = d_mm / 1000.0
            _u, _v, _ = perception.project([_pt(pr, d * ax, d * ay)])
            u, v = int(round(_u[0])), int(round(_v[0]))
            col = (0, 0, 255) if d_mm == 0 else (0, 128, 255)
            cv2.circle(vis, (u, v), 2, col, -1)
            if d_mm % 30 == 0:
                cv2.putText(vis, f"{d_mm:+d}", (u + 3, v - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 140, 255), 1)
        # 长轴两端
        half = float(pr["length"]) * 0.5
        for sgn in (-1, 1):
            _u, _v, _ = perception.project(
                [_pt(pr, sgn * half * ax, sgn * half * ay)])
            cv2.drawMarker(vis, (int(_u[0]), int(_v[0])), (0, 255, 255),
                           cv2.MARKER_TRIANGLE_UP, 8, 1)
        # 历史示教抓取点（投影到本帧工具高度）
        for name, (tx, ty, _tz) in TAUGHT_GRASP.items():
            _u, _v, _ = perception.project([[tx, ty, pr["pos"][2]]])
            u, v = int(round(_u[0])), int(round(_v[0]))
            cv2.drawMarker(vis, (u, v), (0, 255, 255), cv2.MARKER_CROSS, 10, 2)
            cv2.putText(vis, f"T{name}", (u + 6, v + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            print(f"    示教点 T{name} 相对质心沿轴偏移 "
                  f"{((tx-pr['pos'][0])*ax+(ty-pr['pos'][1])*ay)*1000:+.1f}mm")

    # 放置点（画在桌面高度）
    for name, (tx, ty, _tz) in TAUGHT_PLACE.items():
        _u, _v, _ = perception.project([[tx, ty, 0.03]])
        u, v = int(round(_u[0])), int(round(_v[0]))
        cv2.rectangle(vis, (u - 5, v - 5), (u + 5, v + 5), (255, 0, 255), 1)
        cv2.putText(vis, f"P{name}", (u + 7, v - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)

    path = os.path.join(out_dir, "grasp_points_preview.png")
    cv2.imwrite(path, vis)
    print(f"\n[preview] 标注图: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
