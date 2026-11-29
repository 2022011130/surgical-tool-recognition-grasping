#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""相机外参标定：由"已知世界点 + 像素"求 world <- camera 的 (R, t)。

两种解算路径：
  3D-3D SVD（推荐）：数据里带每点相机深度时，用内参反投影得到相机系 3D 点，
                     再做 Umeyama/SVD 求刚体变换。点位少也可用，最稳。
  DLT-PnP          ：无深度时用像素 + 世界点直接解投影矩阵，至少 6 组且
                     不能全部共面。

输入 .npz 字段：
  world  (N,3)  世界坐标（机械臂末端已知点，米）
  pixels (N,2)  像素坐标 (u, v)
  depth  (N,)   可选，相机前向深度（米）；有则走 SVD
内参默认读 config/camera.json（core.camera），可用 --fx/--fy/--cx/--cy 覆盖。
支持 .npz / .npy / .csv / .txt（世界点与像素各一个文件用 --pixels 指定）。

用法：
    python scripts\\real\\calib_camera_extrinsics.py --npz real_data/calib/cam_pts.npz
    python scripts\\real\\calib_camera_extrinsics.py --npz cam_pts.npz --mode pnp
    python scripts\\real\\calib_camera_extrinsics.py --selftest

默认只打印结果与调用示例，不写任何配置；需要落盘时显式 --out。
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from calib_common import (det3, euler_rot, fit_rigid, invert_rigid, load_array,
                          matmul, residuals, rotation_angle_deg, save_json, svd)


def get_intrinsics(fx=None, fy=None, cx=None, cy=None):
    """默认取 core.camera（config/camera.json），参数非空则覆盖。"""
    from core import camera
    if fx is None or fy is None:
        dx, dy = camera.focal()
        fx = dx if fx is None else fx
        fy = dy if fy is None else fy
    if cx is None or cy is None:
        dcx, dcy = camera.principal_point()
        cx = dcx if cx is None else cx
        cy = dcy if cy is None else cy
    return float(fx), float(fy), float(cx), float(cy)


def camera_points_from_pixels(pixels, depth, intrinsics):
    """像素 + 相机前向深度 -> 相机系 3D 点（x 右 / y 上 / z 前）。"""
    fx, fy, cx, cy = intrinsics
    pix = np.asarray(pixels, dtype=float).reshape(-1, 2)
    z = np.asarray(depth, dtype=float).reshape(-1)
    if len(pix) != len(z):
        raise ValueError(f"pixels({len(pix)}) 与 depth({len(z)}) 数量不一致")
    if np.any(z <= 0):
        raise ValueError("depth 必须为正（相机前向深度，单位米）")
    xc = (pix[:, 0] - cx) / fx * z
    yc = -(pix[:, 1] - cy) / fy * z
    return np.column_stack([xc, yc, z])


def solve_pnp_dlt(world, pixels, intrinsics):
    """无深度时的 DLT-PnP：解投影矩阵 -> 相机系 3D 点 -> SVD 求 (R, t)。

    至少 6 组点对，且世界点不能全部共面（共面时投影矩阵不唯一）。
    """
    fx, fy, cx, cy = intrinsics
    X = np.asarray(world, dtype=float).reshape(-1, 3)
    pix = np.asarray(pixels, dtype=float).reshape(-1, 2)
    if len(X) != len(pix):
        raise ValueError(f"world({len(X)}) 与 pixels({len(pix)}) 数量不一致")
    if len(X) < 6:
        raise ValueError(f"DLT-PnP 至少需要 6 组点对，当前 {len(X)} 组")

    homo = np.column_stack([X, np.ones(len(X))])
    un = (pix[:, 0] - cx) / fx
    vn = -(pix[:, 1] - cy) / fy
    A = np.zeros((2 * len(X), 12), dtype=float)
    A[0::2, 0:4] = homo
    A[0::2, 8:12] = -un[:, None] * homo
    A[1::2, 4:8] = homo
    A[1::2, 8:12] = -vn[:, None] * homo
    _, _, Vh = svd(A)
    P = Vh[-1].reshape(3, 4)

    # 归一化像素下 P ≈ λ [R | t]；按 Frobenius 范数定尺度。
    # 相机系 (右/上/前) 是左手系，world->camera 的 det 应为 -1，故 det>0 时取反。
    M = P[:, :3]
    scale = float(np.sqrt(np.sum(M * M)) / math.sqrt(3.0))
    if det3(M) > 0:
        scale = -scale
    if abs(scale) < 1e-12:
        raise ValueError("DLT 退化：投影矩阵接近零，请检查点对")
    R_raw = M / scale
    t_raw = P[:, 3] / scale
    # 投影到最近的旋转矩阵（SVD 极分解）
    U, _, Vh_r = svd(R_raw)
    R_cw = matmul(U, Vh_r)
    # DLT 解的是"世界 -> 相机"（P 的行就是相机轴），取逆才是 world <- camera
    return invert_rigid(R_cw, t_raw)


def reprojection_errors(R, t, world, pixels, intrinsics):
    """用 (R, t) 把世界点投回像素，返回每点误差（像素）。"""
    fx, fy, cx, cy = intrinsics
    X = np.asarray(world, dtype=float).reshape(-1, 3)
    pix = np.asarray(pixels, dtype=float).reshape(-1, 2)
    cam = matmul(X - np.asarray(t, dtype=float), R)
    z = cam[:, 2]
    if np.any(z <= 1e-9):
        raise ValueError("部分点落在相机后方，检查 (R, t) 或数据")
    u = fx * cam[:, 0] / z + cx
    v = -fy * cam[:, 1] / z + cy
    return np.hypot(u - pix[:, 0], v - pix[:, 1])


def _selftest():
    print("[selftest] 合成相机位姿 + 世界点，验证外参反解误差 < 1mm ...")
    intr = get_intrinsics()
    rng = np.random.default_rng(11)
    R_proper = euler_rot(math.pi + math.radians(3.0), math.radians(-6.0),
                         math.radians(12.0))
    # 相机系 (右/上/前) 相对世界是左手系：world <- camera 的真实旋转 det=-1
    R_true = matmul(R_proper, np.diag([1.0, -1.0, 1.0]))
    t_true = np.array([0.68, 0.50, 1.08])

    world = rng.uniform([0.40, 0.40, 0.16], [0.60, 0.60, 0.30], size=(16, 3))
    cam = matmul(world - t_true, R_true)      # world = R cam + t
    keep = cam[:, 2] > 0.1
    world, cam = world[keep], cam[keep]
    fx, fy, cx, cy = intr
    pixels = np.column_stack([
        fx * cam[:, 0] / cam[:, 2] + cx,
        -fy * cam[:, 1] / cam[:, 2] + cy,
    ])

    # 路径 1：带深度 -> 3D-3D SVD
    bp = camera_points_from_pixels(pixels, cam[:, 2], intr)
    R1, t1 = fit_rigid(bp, world, allow_reflection=True)
    err1 = float(np.max(residuals(R1, t1, bp, world)))

    # 路径 2：无深度 -> DLT-PnP
    R2, t2 = solve_pnp_dlt(world, pixels, intr)
    err2 = float(np.max(residuals(R2, t2, bp, world)))
    rot2 = rotation_angle_deg(matmul(R2.T, R_true))
    rep2 = float(np.max(reprojection_errors(R2, t2, world, pixels, intr)))
    det1, det2 = det3(R1), det3(R2)

    print(f"  点对={len(world)}  SVD 最大误差={err1 * 1000:.4f} mm  "
          f"DLT 最大误差={err2 * 1000:.4f} mm")
    print(f"  DLT 旋转误差={rot2:.4f}°  重投影最大误差={rep2:.4f} px")
    print(f"  det(R)：SVD={det1:+.6f}  DLT={det2:+.6f}（相机系约定应为 -1）")

    ok = (len(world) >= 6 and err1 < 1e-3 and err2 < 1e-3
          and rot2 < 0.05 and rep2 < 0.05
          and abs(det1 + 1.0) < 1e-6 and abs(det2 + 1.0) < 1e-6)
    print("[selftest] " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="相机外参标定 world <- camera")
    ap.add_argument("--npz", help="数据文件（world/pixels/depth）")
    ap.add_argument("--world-key", default="world", help="世界点键名")
    ap.add_argument("--pixels-key", default="pixels", help="像素键名")
    ap.add_argument("--depth-key", default="depth", help="深度键名（.npz）")
    ap.add_argument("--pixels", help="像素单独文件（无 .npz 时用，CSV/TXT 两列）")
    ap.add_argument("--mode", choices=("auto", "svd", "pnp"), default="auto",
                    help="auto：有深度走 SVD，否则 PnP")
    ap.add_argument("--fx", type=float, help="覆盖内参 fx")
    ap.add_argument("--fy", type=float, help="覆盖内参 fy")
    ap.add_argument("--cx", type=float, help="覆盖内参 cx")
    ap.add_argument("--cy", type=float, help="覆盖内参 cy")
    ap.add_argument("--out", help="结果 JSON 路径（默认不写文件）")
    ap.add_argument("--selftest", action="store_true", help="用合成数据自检")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()
    if not args.npz:
        ap.error("需要 --npz（或使用 --selftest）")

    world = load_array(args.npz, args.world_key)
    pixels = (load_array(args.pixels, "pixels") if args.pixels
              else load_array(args.npz, args.pixels_key))
    depth = None
    if not args.pixels:
        try:
            depth = load_array(args.npz, args.depth_key)
        except KeyError:
            depth = None
    if world.ndim != 2 or world.shape[1] != 3:
        ap.error(f"world 形状应为 (N,3)，实际 {world.shape}")
    if pixels.ndim != 2 or pixels.shape[1] != 2:
        ap.error(f"pixels 形状应为 (N,2)，实际 {pixels.shape}")

    intr = get_intrinsics(args.fx, args.fy, args.cx, args.cy)
    mode = args.mode
    if mode == "auto":
        mode = "svd" if depth is not None else "pnp"

    if mode == "svd":
        if depth is None:
            ap.error("svd 模式需要 depth（--depth-key 指定键名）")
        cam = camera_points_from_pixels(pixels, depth, intr)
        R, t = fit_rigid(cam, world, allow_reflection=True)
        max_err = float(np.max(residuals(R, t, cam, world)))
        label = "3D-3D SVD"
    else:
        R, t = solve_pnp_dlt(world, pixels, intr)
        max_err = None
        label = "DLT-PnP"

    rep = reprojection_errors(R, t, world, pixels, intr)
    print(f"[标定] 方法={label}  点对={len(world)}  内参 fx={intr[0]:.2f} "
          f"fy={intr[1]:.2f} cx={intr[2]:.2f} cy={intr[3]:.2f}")
    if max_err is not None:
        print(f"[标定] 3D 点最大误差 = {max_err * 1000:.3f} mm")
    print(f"[标定] 重投影 RMSE = {float(np.sqrt(np.mean(rep ** 2))):.4f} px  "
          f"max = {float(rep.max()):.4f} px")
    print("[标定] R (world <- camera) =")
    print(np.array2string(R, precision=6, suppress_small=True))
    print(f"[标定] t = {np.array2string(t, precision=6, suppress_small=True)}")
    print("[用法] perception.set_extrinsics("
          f"np.array({np.array2string(R, precision=6, separator=', ')}), "
          f"np.array([{t[0]:.6f}, {t[1]:.6f}, {t[2]:.6f}]))")

    if args.out:
        payload = {
            "method": label,
            "n_pairs": int(len(world)),
            "intrinsics": {"fx": intr[0], "fy": intr[1],
                           "cx": intr[2], "cy": intr[3]},
            "rotation": R.tolist(),
            "translation": t.tolist(),
            "reprojection_rmse_px": float(np.sqrt(np.mean(rep ** 2))),
            "reprojection_max_px": float(rep.max()),
        }
        if max_err is not None:
            payload["max_3d_error_mm"] = max_err * 1000.0
        save_json(args.out, payload)
        print(f"[标定] 结果已写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
