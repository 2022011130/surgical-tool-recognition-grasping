#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""桌面平面标定：由点云求真实 TABLE_HEIGHT（世界系 z）。

桌面是已知平面，因此用鲁棒平面拟合（SVD 初值 + 内点迭代）剔除器械/手/边缘
等离群点，输出：
    桌面高度 z（内点平均 z）   -> 建议的 SIM_TABLE_HEIGHT
    平面法向 / 倾角            -> 检查相机外参与桌面是否水平
    内点比例 / 残差 RMS        -> 点云质量

输入点云必须是**世界坐标**（先做好相机外参，见 calib_camera_extrinsics.py）。
支持 .npz（键默认 points）/ .npy / .csv / .txt，单位米。

用法：
    python scripts\\real\\calib_table_plane.py --points real_data/calib/table.npz
    python scripts\\real\\calib_table_plane.py --points table.csv --tol 0.004 --out table.json
    python scripts\\real\\calib_table_plane.py --selftest

默认只打印结果，不写任何配置；需要落盘时显式 --out。
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from calib_common import apply_rigid, fit_plane, load_array, save_json


def analyze(points, tol=0.003, iters=5):
    """返回平面拟合结果 dict（高度用内点平均 z，避免单点噪声）。"""
    n, d, mask, resid = fit_plane(points, tol=tol, iters=iters)
    inliers = np.asarray(points, dtype=float)[mask]
    tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, abs(float(n[2]))))))
    rms = float(np.sqrt(np.mean(resid[mask] ** 2))) if mask.any() else float("nan")
    return {
        "table_height": float(inliers[:, 2].mean()),
        "normal": [float(v) for v in n],
        "plane_d": float(d),
        "tilt_deg": float(tilt_deg),
        "inliers": int(mask.sum()),
        "total": int(len(points)),
        "inlier_ratio": float(mask.sum() / len(points)),
        "residual_rms_mm": rms * 1000.0,
        # 平面在点云中心处的 z，与平均 z 的差可反映桌面倾斜对高度取值的影响
        "z_at_center": float((d - n[0] * inliers[:, 0].mean() - n[1] * inliers[:, 1].mean()) / n[2]),
    }


def _selftest():
    print("[selftest] 合成桌面点云（含离群点），验证高度反解误差 < 1mm ...")
    rng = np.random.default_rng(7)
    z0 = 0.173
    xy = rng.uniform([0.38, 0.38], [0.62, 0.62], size=(500, 2))
    table = np.column_stack([xy, np.full(len(xy), z0)])
    table += rng.normal(0.0, 0.0002, table.shape)          # 0.2mm 深度噪声
    clutter = np.column_stack([
        rng.uniform(0.38, 0.62, 80),
        rng.uniform(0.38, 0.62, 80),
        rng.uniform(z0 + 0.01, z0 + 0.06, 80),             # 桌面上的器械/杂物
    ])
    points = np.vstack([table, clutter])

    res = analyze(points)
    err_mm = abs(res["table_height"] - z0) * 1000.0
    print(f"  table_height={res['table_height']:.5f} m  真实={z0:.5f} m  "
          f"误差={err_mm:.3f} mm")
    print(f"  inliers={res['inliers']}/{res['total']}  倾角={res['tilt_deg']:.3f}°  "
          f"RMS={res['residual_rms_mm']:.3f} mm")
    ok = err_mm < 1.0 and res["inliers"] >= len(table) - 5

    # 倾斜 1° 的桌面：应能正确估计倾角，且高度仍以中心为准
    ang = math.radians(1.0)
    rot = np.array([[1, 0, 0],
                    [0, math.cos(ang), -math.sin(ang)],
                    [0, math.sin(ang), math.cos(ang)]])
    res_tilt = analyze(apply_rigid(rot, np.zeros(3), table))
    print(f"  倾斜桌面：估计倾角={res_tilt['tilt_deg']:.3f}°（真实 1.000°）")
    ok = ok and abs(res_tilt["tilt_deg"] - 1.0) < 0.05

    print("[selftest] " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="桌面平面标定 -> 真实 TABLE_HEIGHT")
    ap.add_argument("--points", help="点云文件（.npz/.npy/.csv/.txt，世界坐标，米）")
    ap.add_argument("--key", default="points", help=".npz 中的数组键名")
    ap.add_argument("--tol", type=float, default=0.003,
                    help="内点判定带宽（米），默认 3mm")
    ap.add_argument("--iters", type=int, default=5, help="内点迭代轮数")
    ap.add_argument("--max-tilt-deg", type=float, default=5.0,
                    help="倾角超过该值时告警（可能拟合到非桌面）")
    ap.add_argument("--out", help="结果 JSON 路径（默认不写文件）")
    ap.add_argument("--selftest", action="store_true", help="用合成数据自检")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()
    if not args.points:
        ap.error("需要 --points（或使用 --selftest）")

    points = load_array(args.points, args.key)
    res = analyze(points, tol=args.tol, iters=args.iters)

    print(f"[标定] 点云 {res['total']} 个，内点 {res['inliers']} 个 "
          f"({100 * res['inlier_ratio']:.1f}%)")
    print(f"[标定] 平面法向 = {['%.4f' % v for v in res['normal']]}  "
          f"倾角 = {res['tilt_deg']:.3f}°")
    print(f"[标定] 残差 RMS = {res['residual_rms_mm']:.3f} mm")
    print(f"[标定] 桌面高度 = {res['table_height']:.5f} m "
          f"(中心处 {res['z_at_center']:.5f} m)")
    print(f"[建议] SIM_TABLE_HEIGHT={res['table_height']:.4f}")
    if res["tilt_deg"] > args.max_tilt_deg:
        print(f"[警告] 倾角超过 {args.max_tilt_deg}°：可能拟合到了非桌面，"
              f"或相机外参/基座对齐有误，请复核点云。")

    if args.out:
        payload = {"source": os.path.abspath(args.points),
                   "key": args.key,
                   "tol_m": args.tol,
                   "sim_table_height": round(res["table_height"], 5),
                   **res}
        save_json(args.out, payload)
        print(f"[标定] 结果已写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
