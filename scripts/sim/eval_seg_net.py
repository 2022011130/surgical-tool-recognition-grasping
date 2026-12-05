# -*- coding: utf-8 -*-
"""评估器械分割/分类网络（DIRECT 模式，颜色随机的新场景）

指标：
  逐像素 IoU（背景/刀/钳/镊）
  分类正确率：工具几何中心像素处的预测类别
  检出率：detect_tools 能给出几类
  检出后的位置/朝向误差

用法：
  python scripts/sim/eval_seg_net.py --scenes 20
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

import demo_grasp as dg
from scripts.sim import collect_seg_data as cs
from core import seg_net as sg
from core import perception


def wrap_deg(a):
    return abs(math.degrees(math.atan2(math.sin(a), math.cos(a))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=20)
    ap.add_argument("--classes", default=None,
                    help="逗号分隔的评估类别；默认启用类，可显式包含 staged scissors")
    ap.add_argument("--model", default=sg.MODEL_PATH, help="待评估的分割权重路径")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--source", default="net", choices=["net", "color"],
                    help="求位姿/检出用的识别来源；默认 net，才是在评估分割网络本身")
    ap.add_argument("--metal-tools", action="store_true",
                    help="器械统一为金属灰系（配合 SIM_DOMAIN_RAND=1 评估真机场景）")
    args = ap.parse_args()
    classes = cs.resolve_classes(args.classes)
    selected_ids = [cs.CLS_ID[k] for k in classes]
    class_names = cs.class_name_map(classes)
    perception.SEG_SOURCE = args.source
    if os.path.abspath(args.model) != os.path.abspath(sg.MODEL_PATH):
        # detect_tools 内部也走 seg_net；自定义权重没有指定 metal 配对时按单模型评估。
        sg.MODEL_PATH = args.model
        sg.METAL_WEIGHT = ""

    rng = np.random.RandomState(args.seed)
    p.connect(p.DIRECT)
    model = sg.load_model(args.model)
    n_class = int(model.head.out_channels)
    required_n_class = cs.n_class_for(classes)
    if n_class < required_n_class:
        raise ValueError(
            f"模型输出类别数不足: {args.model} 为 {n_class} 类，"
            f"当前 --classes 至少需要 {required_n_class} 类"
        )

    inter = np.zeros(n_class, np.int64)
    union = np.zeros(n_class, np.int64)
    fg_i = fg_u = 0
    cls_ok = cls_tot = 0
    pos_err, yaw_err = [], []
    detected = 0
    for ep in range(args.scenes):
        cs.build_env(rng)
        tools = cs.spawn_tools(rng, metal=args.metal_tools, classes=classes)
        rgb, depth = perception.capture()

        # 逐像素真值（与训练标签同一套投影凸包）
        gt = np.zeros((perception.IMG_H, perception.IMG_W), np.uint8)
        for tool_type, tool_id in tools.items():
            gt[cs.project_tool_mask(tool_type, tool_id)] = cs.CLS_ID[tool_type]
        pred = sg.infer(model, rgb, depth)
        y0, x0 = sg.CROP_Y0, sg.CROP_X0
        g = gt[y0:y0 + sg.NET_H, x0:x0 + sg.NET_W]
        q = pred[y0:y0 + sg.NET_H, x0:x0 + sg.NET_W]
        for c in range(n_class):
            inter[c] += int(((q == c) & (g == c)).sum())
            union[c] += int(((q == c) | (g == c)).sum())
        fg_i += int(((q > 0) & (g > 0)).sum())      # 前景并集：detect_tools 实际用它求几何
        fg_u += int(((q > 0) | (g > 0)).sum())

        # 分类正确率 + 真值位姿
        found = perception.detect_tools()
        for tool_type, tool_id in tools.items():
            center = dg.get_tool_center(tool_id, tool_type)
            uu, vv, _ = perception.project(center[None])
            if 0 <= int(vv[0]) < perception.IMG_H and 0 <= int(uu[0]) < perception.IMG_W:
                cls_tot += 1
                cls_ok += int(pred[int(vv[0]), int(uu[0])] == cs.CLS_ID[tool_type])
            if tool_type in found:
                detected += 1
                _, orn = p.getBasePositionAndOrientation(tool_id)
                tyaw = p.getEulerFromQuaternion(orn)[2]
                pr = found[tool_type]
                e = 1000 * math.hypot(pr["pos"][0] - center[0], pr["pos"][1] - center[1])
                pos_err.append(e)
                yaw_err.append(min(wrap_deg(pr["yaw"] - tyaw), 180 - wrap_deg(pr["yaw"] - tyaw)))
                if e > 30:
                    print(f"    [异常] {tool_type} 误差={e:.0f}mm  估计=({pr['pos'][0]:.3f},"
                          f"{pr['pos'][1]:.3f})  真值=({center[0]:.3f},{center[1]:.3f})  "
                          f"长度={pr['length'] * 1000:.0f}mm 像素={pr['pixels']}", flush=True)

        if (ep + 1) % 5 == 0:
            print(f"  ...{ep + 1}/{args.scenes} 场景", flush=True)

    iou = inter / np.maximum(union, 1)
    n_tools = args.scenes * len(classes)
    print(f"\n共 {args.scenes} 场景 / {n_tools} 件工具")
    print("逐像素 IoU: " + " ".join(f"{class_names[i]}={iou[i]:.3f}"
                                    for i in [0] + selected_ids))
    print(f"前景并集 IoU: {fg_i / max(1, fg_u):.3f}（detect_tools 求几何用的就是这个区域）")
    print(f"分类正确率: {cls_ok / max(1, cls_tot) * 100:.1f}%  ({cls_ok}/{cls_tot})")
    print(f"检出率: {detected / max(1, n_tools) * 100:.1f}%  ({detected}/{n_tools})")
    if pos_err:
        print(f"检出后位置误差: 均值={np.mean(pos_err):.1f}mm 最大={np.max(pos_err):.1f}mm  "
              f"朝向误差: 均值={np.mean(yaw_err):.2f}° 最大={np.max(yaw_err):.2f}°")
    p.disconnect()


if __name__ == "__main__":
    sys.exit(main())
