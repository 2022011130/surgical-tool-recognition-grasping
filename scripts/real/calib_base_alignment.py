#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""机械臂基座系 <-> 世界系对齐标定。

做法：把末端移动到若干不同点位，每个点位同时拿到两组坐标——
  base  (N,3)  机械臂基座坐标系下的末端位置（真机读关节点做 FK / 仿真 FK）
  world (N,3)  世界（相机）坐标系下的同一点
再用 SVD 求刚体变换 world = R @ base + t。

输入支持 .npz（键 base / world）/ 两个 .npy / .csv / .txt。
建议 6 个以上、空间分布尽量张开（不要共面/近乎共线）的点，精度更稳。

用法：
    python scripts\\real\\calib_base_alignment.py --npz real_data/calib/base_world.npz
    python scripts\\real\\calib_base_alignment.py --base b.csv --world w.csv --invert
    python scripts\\real\\calib_base_alignment.py --selftest

默认只打印结果，不写任何配置；需要落盘时显式 --out。
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from calib_common import (apply_rigid, det3, euler_rot, fit_rigid, invert_rigid,
                          load_array, matmul, residuals, rotation_angle_deg,
                          save_json)


def solve(base, world):
    """返回 (R, t) 与残差统计（米）。"""
    R, t = fit_rigid(base, world)
    res = residuals(R, t, base, world)
    return R, t, {
        "rms_mm": float(np.sqrt(np.mean(res ** 2)) * 1000.0),
        "max_mm": float(res.max() * 1000.0),
        "det": det3(R),
        "n_pairs": int(len(base)),
    }


def _selftest():
    import math
    print("[selftest] 合成基座-世界点对，验证对齐误差 < 1mm ...")
    rng = np.random.default_rng(5)
    R_true = euler_rot(math.radians(-4.0), math.radians(7.0), math.radians(25.0))
    t_true = np.array([0.42, 0.51, 0.08])
    base = rng.uniform([-0.15, -0.02, 0.18], [0.15, 0.30, 0.45], size=(10, 3))
    world = apply_rigid(R_true, t_true, base)

    R, t, stat = solve(base, world)
    rot_err = rotation_angle_deg(matmul(R.T, R_true))
    print(f"  无噪声：RMS={stat['rms_mm']:.5f} mm  max={stat['max_mm']:.5f} mm  "
          f"旋转误差={rot_err:.5f}°  det(R)={stat['det']:.6f}")

    noisy = world + rng.normal(0.0, 0.0003, world.shape)   # 0.3mm 测量噪声
    _, _, stat_n = solve(base, noisy)
    print(f"  0.3mm 噪声：RMS={stat_n['rms_mm']:.3f} mm  max={stat_n['max_mm']:.3f} mm")

    ok = (stat["max_mm"] < 1.0 and rot_err < 0.01
          and abs(stat["det"] - 1.0) < 1e-6
          and stat_n["rms_mm"] < 1.0)
    print("[selftest] " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="机械臂基座系 -> 世界系对齐")
    ap.add_argument("--npz", help="数据文件（键 base / world）")
    ap.add_argument("--base", help="基座系点文件（.npy/.csv/.txt）")
    ap.add_argument("--world", help="世界系点文件（.npy/.csv/.txt）")
    ap.add_argument("--base-key", default="base", help=".npz 中基座点键名")
    ap.add_argument("--world-key", default="world", help=".npz 中世界点键名")
    ap.add_argument("--invert", action="store_true",
                    help="同时输出反向变换（世界 -> 基座）")
    ap.add_argument("--out", help="结果 JSON 路径（默认不写文件）")
    ap.add_argument("--selftest", action="store_true", help="用合成数据自检")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()
    if args.npz:
        base = load_array(args.npz, args.base_key)
        world = load_array(args.npz, args.world_key)
    elif args.base and args.world:
        base = load_array(args.base, "points")
        world = load_array(args.world, "points")
    else:
        ap.error("需要 --npz，或同时给 --base 与 --world（或使用 --selftest）")

    if base.shape != world.shape or base.ndim != 2 or base.shape[1] != 3:
        ap.error(f"base/world 形状必须一致且为 (N,3)：{base.shape} vs {world.shape}")
    if len(base) < 3:
        ap.error(f"至少需要 3 组点对，当前 {len(base)} 组")

    R, t, stat = solve(base, world)
    print(f"[标定] 点对={stat['n_pairs']}  RMS={stat['rms_mm']:.3f} mm  "
          f"max={stat['max_mm']:.3f} mm  det(R)={stat['det']:.6f}")
    print("[标定] R (world <- base) =")
    print(np.array2string(R, precision=6, suppress_small=True))
    print(f"[标定] t = {np.array2string(t, precision=6, suppress_small=True)}")
    if stat["max_mm"] > 1.0:
        print("[警告] 最大残差超过 1mm：检查点位是否空间分布过窄、"
              "两组坐标是否时间同步（采集时臂是否静止）。")

    payload = {
        "n_pairs": stat["n_pairs"],
        "rotation_world_from_base": R.tolist(),
        "translation_world_from_base": t.tolist(),
        "rms_mm": stat["rms_mm"],
        "max_mm": stat["max_mm"],
        "det": stat["det"],
    }
    if args.invert:
        R_inv, t_inv = invert_rigid(R, t)
        print("[标定] 反向 (base <- world)：")
        print(np.array2string(R_inv, precision=6, suppress_small=True))
        print(f"[标定] t_inv = {np.array2string(t_inv, precision=6, suppress_small=True)}")
        payload["rotation_base_from_world"] = R_inv.tolist()
        payload["translation_base_from_world"] = t_inv.tolist()

    if args.out:
        save_json(args.out, payload)
        print(f"[标定] 结果已写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
