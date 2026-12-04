#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""相机外参数据采集（交互）：已知世界点 + 像素 + 深度 -> cam_pts.npz。

现场流程（对应 docs/real_calibration.md 第 1 节）：
  1. 桌面摆 12~20 个标记点（标记点世界坐标用直尺/标定板量出，单位米），
     或用机械臂 TCP 装尖针依次触碰已知点；
  2. 每个点：在控制台输入世界坐标 (x y z) -> 在窗口里点击该点的像素中心；
  3. 脚本记录 像素(u,v) + 5x5 深度中值 + 世界坐标，逐点落盘（崩溃不丢）；
  4. 结束后跑解算：
       python scripts/real/calib_camera_extrinsics.py --npz <out>

按键：左键=取点   z=撤销上一点   q/Esc=结束保存
世界坐标来源：控制台逐点输入，或 --points-file（每行 x,y,z，按行取用）。

用法：
    python scripts/real/calib_collect_camera.py --out real_data/calib/cam_pts.npz
    python scripts/real/calib_collect_camera.py --points-file real_data/calib/markers.csv
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from calib_collect_common import (ClickPicker, DEPTH_MAX_M, DEPTH_MIN_M,
                                  open_camera, prompt_point, read_points_file,
                                  sample_depth, save_npz)


def main(argv=None):
    ap = argparse.ArgumentParser(description="相机外参数据采集 -> cam_pts.npz")
    ap.add_argument("--sn", default=None, help="RealSense 序列号（多相机时指定）")
    ap.add_argument("--out", default="real_data/calib/cam_pts.npz",
                    help="输出 .npz（默认 real_data/calib/cam_pts.npz）")
    ap.add_argument("--points-file", default=None,
                    help="预定义世界点 CSV（每行 x,y,z 米；不给则逐点手动输入）")
    args = ap.parse_args(argv)

    src, _intr = open_camera(args.sn)
    win = "Calib: camera extrinsics (click point, z=undo, q=finish)"
    picker = ClickPicker(win)
    world, pixels, depth = [], [], []
    predefined = read_points_file(args.points_file) if args.points_file else None
    if predefined:
        print(f"✓ 预定义世界点 {len(predefined)} 个（--points-file）")

    def overlay(frame):
        for i, (u, v) in enumerate(pixels):
            cv2.circle(frame, (int(u), int(v)), 5, (60, 200, 60), 2)
            cv2.putText(frame, str(i + 1), (int(u) + 8, int(v) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 200, 60), 1)
        cv2.putText(frame, f"points={len(pixels)}  L-click=take  z=undo  q=finish",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1)

    print("\n========== 外参数据采集 ==========")
    print("  每个点：控制台输入世界坐标 -> 窗口点击像素中心（z 撤销，q 结束）")
    print("  建议 12~20 点，覆盖画面四角与中心；有深度自动走 3D-3D SVD。")
    print("==================================\n")

    idx = 0
    try:
        while True:
            if predefined and idx < len(predefined):
                wpt = predefined[idx]
                print(f"  第 {idx + 1} 点 world=({wpt[0]:.3f}, {wpt[1]:.3f}, {wpt[2]:.3f})")
            elif predefined:
                print(f"  --points-file 已用完（{len(predefined)} 点），q 结束或继续手输")
                wpt = prompt_point(idx + 1)
            else:
                wpt = prompt_point(idx + 1)
            if wpt is None:
                break   # 控制台取消 -> 结束采集

            got = picker.wait_click(src.grab, overlay)
            if got is None:
                print("  [q] 结束采集")
                break
            (u, v), _rgb, dep = got
            z = sample_depth(dep, u, v)
            if z is None:
                print(f"  ⚠️ ({u},{v}) 深度无效（空洞/超界 {DEPTH_MIN_M}~{DEPTH_MAX_M}m），"
                      "该点未记录，请重新输入世界坐标后再点")
                continue
            world.append(wpt)
            pixels.append((float(u), float(v)))
            depth.append(z)
            idx += 1
            save_npz(args.out, world=np.array(world, float),
                     pixels=np.array(pixels, float), depth=np.array(depth, float))
            print(f"  ✓ #{idx}  world=({wpt[0]:.3f},{wpt[1]:.3f},{wpt[2]:.3f})  "
                  f"pixel=({u:.0f},{v:.0f})  depth={z:.3f} m  -> 已保存 {args.out}")
            if predefined and idx >= len(predefined):
                print("  [提示] 预定义点已采完，可 q 结束")
    finally:
        picker.close()
        src.stop()

    if len(world) < 6:
        print(f"\n❌ 只采到 {len(world)} 点（<6，无深度时 PnP 至少 6 点）；"
              f"数据仍已保存，建议补采后再解算")
        return 1
    print(f"\n✓ 共 {len(world)} 点 -> {args.out}")
    print(f"  下一步：python scripts/real/calib_camera_extrinsics.py --npz {args.out} "
          "--out config/calib_camera.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
