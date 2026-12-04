#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""桌面平面数据采集（交互）：深度帧 -> 世界系点云 -> table.npz。

前置：相机外参已标定（config/calibration.json _status=done，或 --ext-json）。
现场流程（对应 docs/real_calibration.md 第 2 节）：
  1. 清空桌面器械/手，镜头对准桌面工作区；
  2. 窗口里点两个对角点框选桌面区域（回车跳过=全画幅，会混入背景，不建议）；
  3. 按 s 连拍 --frames 帧，脚本把每帧有效深度反投影成相机 3D，再经外参
     变换到世界系，合并后均匀下采样，逐次落盘；
  4. 结束后跑解算：
       python scripts/real/calib_table_plane.py --points <out>

按键：L-click 选 ROI（两点）   s=采一帧   q/Esc=结束保存

用法：
    python scripts/real/calib_collect_table.py --out real_data/calib/table.npz
    python scripts/real/calib_collect_table.py --ext-json config/calib_camera.json
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from calib_collect_common import (ClickPicker, DEPTH_MAX_M, DEPTH_MIN_M,
                                  camera_to_world, load_world_from_camera,
                                  open_camera, save_npz)


def deproject_world(depth, intr, R, t, roi, rng):
    """单帧 -> 世界系点云（ROI 内、有效深度），均匀下采样到 cap 点。"""
    h, w = depth.shape[:2]
    if roi is None:
        ys, xs = np.mgrid[0:h, 0:w]
    else:
        (x0, y0), (x1, y1) = roi
        x0, x1 = sorted((int(x0), int(x1)))
        y0, y1 = sorted((int(y0), int(y1)))
        ys, xs = np.mgrid[y0:y1, x0:x1]
    z = depth[y0:y1, x0:x1] if roi is not None else depth
    valid = (z > DEPTH_MIN_M) & (z < DEPTH_MAX_M)
    if not valid.any():
        return np.zeros((0, 3), float)
    pix = np.column_stack([xs[valid], ys[valid]]).astype(float)
    zv = z[valid].astype(float)

    # 像素 + 深度 -> 相机系 3D（向量化，与 calib_camera_extrinsics 同公式），
    # 再经外参 world <- camera 变换到世界系
    fx, fy, cx, cy = intr
    xc = (pix[:, 0] - cx) / fx * zv
    yc = -(pix[:, 1] - cy) / fy * zv
    cam = np.column_stack([xc, yc, zv])
    world = camera_to_world(R, t, cam)
    # 随机下采样，控制 npz 体积（>cap 时）
    cap = 20000
    if len(world) > cap:
        sel = rng.choice(len(world), cap, replace=False)
        world = world[sel]
    return world


def main(argv=None):
    ap = argparse.ArgumentParser(description="桌面点云采集 -> table.npz")
    ap.add_argument("--sn", default=None, help="RealSense 序列号")
    ap.add_argument("--out", default="real_data/calib/table.npz",
                    help="输出 .npz（默认 real_data/calib/table.npz）")
    ap.add_argument("--frames", type=int, default=3, help="连拍帧数（默认 3）")
    ap.add_argument("--ext-json", default=None,
                    help="外参 JSON（默认读 config/calibration.json，须 done）")
    args = ap.parse_args(argv)

    R, t, ext_src = load_world_from_camera(args.ext_json)
    print(f"✓ 外参来源: {ext_src}")
    src, intr = open_camera(args.sn)
    win = "Calib: table points (2-click ROI, s=capture, q=finish)"
    picker = ClickPicker(win)

    roi = None
    pts_all = []
    rng = np.random.default_rng(0)
    n_valid_ratio_warn = 0

    def overlay(frame):
        txt = ("ROI: click 2 corners" if roi is None else "ROI: set")
        cv2.putText(frame, f"{txt}  frames={len(pts_all)}  s=capture  q=finish",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1)
        if roi is not None:
            (x0, y0), (x1, y1) = roi
            cv2.rectangle(frame, (int(x0), int(y0)), (int(x1), int(y1)),
                          (60, 200, 60), 2)

    print("\n========== 桌面点云采集 ==========")
    print("  先在窗口点两个对角点框选桌面区域（只框桌面，别框到墙/地板）")
    print("  然后 s 连拍；清空桌面器械再采。q 结束。")
    print("==================================\n")

    try:
        while True:
            rgb, depth = src.grab()
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            overlay(frame)
            cv2.imshow(win, frame)
            key = cv2.waitKey(1) & 0xFF

            if roi is None and picker._click is not None:
                # ROI 两次点击：收集到第二个点后生效
                if not hasattr(picker, "_roi_first") or picker._roi_first is None:
                    picker._roi_first = picker._click
                    picker._click = None
                    print(f"  ROI 角点1 = {picker._roi_first}，再点对角")
                else:
                    roi = (picker._roi_first, picker._click)
                    picker._click = None
                    picker._roi_first = None
                    print(f"  ✓ ROI = {roi[0]} ~ {roi[1]}，按 s 采帧")

            if key == ord('s'):
                if roi is None:
                    print("  ⚠️ 先点两个对角点选 ROI（或改用全画幅请自觉承担混入背景的风险）")
                    continue
                total_valid = 0
                for _ in range(max(1, args.frames)):
                    rgb, depth = src.grab()
                    pts = deproject_world(rgb, depth, intr, R, t, roi, rng)
                    total_valid += len(pts)
                    if len(pts):
                        pts_all.append(pts)
                if pts_all:
                    allp = np.vstack(pts_all)
                    save_npz(args.out, points=allp.astype(np.float32))
                    print(f"  ✓ 累计 {len(allp)} 点（本批 +{total_valid}）-> {args.out}")
                else:
                    n_valid_ratio_warn += 1
                    print("  ⚠️ 本批无有效深度：检查 ROI 是否在桌面上、反光/距离")
            elif key in (ord('q'), 27):
                break
    finally:
        picker.close()
        src.stop()

    if not pts_all:
        print("\n❌ 未采到点云；确认 ROI 与深度有效后重试")
        return 1
    allp = np.vstack(pts_all)
    print(f"\n✓ 共 {len(allp)} 点 -> {args.out}")
    print(f"  下一步：python scripts/real/calib_table_plane.py --points {args.out} "
          "--out config/calib_table.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
