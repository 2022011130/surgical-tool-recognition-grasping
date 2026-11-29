# -*- coding: utf-8 -*-
"""评估抓取参数网络（DIRECT 模式，不开窗口）

逐场景：随机摆 3 件工具 -> 拍深度图 -> 颜色分割给每类工具一个掩码 ->
        网络在掩码内给出抓取点/朝向/宽度 -> 与仿真真值对比。

对比三组参数来源：
  network        深度图 -> 网络
  perception     颜色分割 + 深度反投影 + PCA（原有方法）
  geometry-rule  仿真真值（理论上限）

用法：
  python scripts/sim/eval_grasp_net.py --scenes 30
"""
import argparse
import math
import os
import sys

# --- 迁移后：确保项目根在 sys.path 内（直接运行 python scripts/xxx.py 时需要）
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import pybullet as p

import collect_grasp_data as cd
import demo_grasp as dg
from core import grasp_net as gn
from core import perception

FIELDS = ("位置XY", "高度", "朝向", "宽度")


def wrap_deg(a):
    return abs(math.degrees(math.atan2(math.sin(a), math.cos(a))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=30)
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument("--model", default=gn.MODEL_PATH, help="抓取网络权重路径")
    args = ap.parse_args()

    np.random.seed(args.seed)
    cd.build_scene()
    net = gn.load_model(args.model)

    stats = {"network": {f: [] for f in FIELDS}, "perception": {f: [] for f in FIELDS}}
    n_detect = 0
    tools, stands = {}, []
    for ep in range(args.scenes):
        for tid in list(tools.values()) + stands:
            p.removeBody(tid)
        tools, stands = cd.spawn_tools()
        found = perception.detect_tools()
        _, depth = perception.capture()

        for cls, pr in found.items():
            spec = dg.TOOL_SPECS[cls]
            truth = dg.get_tool_center(tools[cls], cls)
            _, q = p.getBasePositionAndOrientation(tools[cls])
            tyaw = p.getEulerFromQuaternion(q)[2]
            n_detect += 1
            # 可行抓取区（真值）：位置误差按"到最近的高质量可行点"算
            feas = cd.feasible_points(cls, tools[cls])
            fpts = np.array([f[0] for f in feas])
            fq = np.array([f[1] for f in feas])
            good = fpts[fq >= 0.7 * fq.max()]

            def d_feasible(x, y):
                return 1000 * float(np.min(np.hypot(good[:, 0] - x, good[:, 1] - y)))

            # ---- 网络 ----
            out = gn.infer(net, depth, pr["mask"])
            if out is None:
                continue
            u, v, yaw, w_net, _ = out
            v0, u0 = int(round(v)), int(round(u))
            patch = depth[max(0, v0 - 2):v0 + 3, max(0, u0 - 2):u0 + 3]
            valid = patch[(patch > 0.1) & (patch < 2.5)]
            zc = float(np.median(valid)) if valid.size else 0.0
            pw = perception.backproject(np.array([u]), np.array([v]), np.array([zc]))[0]
            stats["network"]["位置XY"].append(d_feasible(pw[0], pw[1]))
            stats["network"]["高度"].append(1000 * abs(pw[2] - spec["height"] / 2 - truth[2]))
            stats["network"]["朝向"].append(min(wrap_deg(yaw - tyaw), 180 - wrap_deg(yaw - tyaw)))
            stats["network"]["宽度"].append(1000 * abs(w_net - spec["width"]))

            # ---- 原有视觉 ----
            stats["perception"]["位置XY"].append(d_feasible(pr["pos"][0], pr["pos"][1]))
            stats["perception"]["高度"].append(1000 * abs(pr["pos"][2] - spec["height"] / 2 - truth[2]))
            stats["perception"]["朝向"].append(
                min(wrap_deg(pr["yaw"] - tyaw), 180 - wrap_deg(pr["yaw"] - tyaw)))
            stats["perception"]["宽度"].append(1000 * abs(pr["width"] - spec["width"]))

        if (ep + 1) % 10 == 0:
            print(f"  ...{ep + 1}/{args.scenes} 场景，累计检出 {n_detect} 件", flush=True)

    print(f"\n共 {args.scenes} 场景，检出 {n_detect} 件（每场景 3 件）")
    print(f"{'来源':<14}{'位置XY(mm)':>12}{'高度(mm)':>11}{'朝向(°)':>10}{'宽度(mm)':>10}")
    for src in ("network", "perception"):
        s = stats[src]
        print(f"{src:<14}{np.mean(s['位置XY']):>8.1f}/{np.max(s['位置XY']):<3.0f}"
              f"{np.mean(s['高度']):>11.1f}{np.mean(s['朝向']):>10.2f}"
              f"{np.mean(s['宽度']):>10.2f}")
    print("（位置XY 列：到最近高质量可行抓取点的距离，均值/最大值；"
          "perception 的宽度是 PCA 实测宽度与标称值之差）")
    p.disconnect()


if __name__ == "__main__":
    sys.exit(main())
