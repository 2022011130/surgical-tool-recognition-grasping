# -*- coding: utf-8 -*-
"""棋盘格自动采集相机外参点（无 GUI，不需要点击）。

流程：
  1. 自动检测棋盘格内角点（findChessboardCornersSB）；
  2. 用平面 PnP（IPPE）求 棋盘->相机 的位姿；
  3. 把全部内角点按该位姿反算成相机系 3D 点，写 depth 字段；
  4. 输出格式与 calib_collect_camera.py 一致（world/pixels/depth），
     直接交给 calib_camera_extrinsics.py 求解。

相比逐点取深度：不依赖深度图，浅色/反光棋盘格也能一次拿到全部角点。

用法：
    python scripts/real/calib_collect_camera_auto.py --sn 263322070776
"""
import argparse
import os
import sys

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def _find_pattern(gray, cols, rows):
    for flags in (cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY, 0):
        ok, corners = cv2.findChessboardCornersSB(gray, (cols, rows), flags=flags)
        if ok:
            return True, corners
    ok, corners = cv2.findChessboardCorners(
        gray, (cols, rows),
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if ok:
        corners = cv2.cornerSubPix(
            gray, corners, (5, 5), (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
    return ok, corners


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sn", default="", help="RealSense SN（多相机时必填）")
    ap.add_argument("--out", default="real_data/calib/cam_pts.npz")
    ap.add_argument("--square", type=float, default=0.024, help="格子边长（米）")
    ap.add_argument("--cols", type=int, default=9, help="内角点列数")
    ap.add_argument("--rows", type=int, default=6, help="内角点行数")
    ap.add_argument("--frames", type=int, default=40, help="最多取多少帧寻找棋盘格")
    args = ap.parse_args(argv)

    import pyrealsense2 as rs
    cfg = rs.config()
    if args.sn:
        cfg.enable_device(args.sn)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
    pipe = rs.pipeline()
    pipe.start(cfg)
    try:
        fs, corners = None, None
        scale = 3.0
        for _ in range(args.frames):
            frames = pipe.wait_for_frames(2000)
            col = np.asanyarray(frames.get_color_frame().get_data())
            big = cv2.resize(col, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
            ok, c = _find_pattern(gray, args.cols, args.rows)
            if ok:
                fs, corners = frames, c / scale
                break
        if fs is None:
            print("[失败] 没有检测到 %dx%d 内角点的棋盘格。整张板必须完整在画面内。"
                  % (args.cols, args.rows))
            return 2

        intr = fs.get_color_frame().profile.as_video_stream_profile().get_intrinsics()
        fx, fy, cx, cy = intr.fx, intr.fy, intr.ppx, intr.ppy
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

        objp = np.array([[c * args.square, r * args.square, 0.0]
                         for r in range(args.rows) for c in range(args.cols)],
                        dtype=np.float64)
        pix = corners.reshape(-1, 2).astype(np.float64)

        ok, rvec, tvec = cv2.solvePnP(objp, pix, K, None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            print("[失败] 平面 PnP 求解失败")
            return 3
        R_wc, _ = cv2.Rodrigues(rvec)
        Xc = (R_wc @ objp.T).T + tvec.reshape(1, 3)
        depth = Xc[:, 2]

        proj, _ = cv2.projectPoints(objp, rvec, tvec, K, None)
        err = np.linalg.norm(proj.reshape(-1, 2) - pix, axis=1)
        rmse = float(np.sqrt(np.mean(err ** 2)))

        out = args.out
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, world=objp, pixels=pix, depth=depth)

        color = np.asanyarray(fs.get_color_frame().get_data()).copy()
        for p in pix:
            cv2.circle(color, (int(p[0]), int(p[1])), 3, (0, 255, 0), -1)
        os.makedirs(os.path.join(_ROOT, "logs"), exist_ok=True)
        cv2.imwrite(os.path.join(_ROOT, "logs", "calib_auto_points.png"), color)

        print("[OK] 采集 %d 点 -> %s" % (len(objp), out))
        print("[PnP] 重投影 RMSE = %.2f px（要求 <= 3.0）" % rmse)
        print("[内参] fx=%.2f fy=%.2f cx=%.2f cy=%.2f" % (fx, fy, cx, cy))
        print("[标注图] logs/calib_auto_points.png")
        return 0 if rmse <= 3.0 else 4
    finally:
        pipe.stop()


if __name__ == "__main__":
    sys.exit(main())
