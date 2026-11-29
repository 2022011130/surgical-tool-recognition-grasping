#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""真实分割评测脚本（P0.9）

逐类 IoU/召回、混淆矩阵、失败案例统计，输出 JSON 供 CI 对比。

数据格式：与 annotate_real.py 导出的 npz 一致（或原始采集的 png+npy）。

用法：
  python scripts/real/eval_real_seg.py --data real_data/dataset/real_test --model data/seg_net/seg_net_b.pt --out logs/eval.json
  python scripts/real/eval_real_seg.py --data real_data/dataset/real_test --model data/seg_net/seg_net_b.pt --export-failures logs/failures/
"""
import argparse
import glob
import json
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)


def parse_args():
    p = argparse.ArgumentParser(description="真实分割网络评测")
    p.add_argument("--data", required=True, help="测试集目录（含 frame_*.npz 或 rgb+depth+mask）")
    p.add_argument("--model", required=True, help="分割网络权重路径")
    p.add_argument("--out", default=None, help="评测结果 JSON 输出路径")
    p.add_argument("--export-failures", default=None, help="失败案例导出目录（选填）")
    p.add_argument("--min-iou", type=float, default=0.3, help="IoU 低于此值视为失败样本")
    p.add_argument("--topk", type=int, default=0, help="只评前 N 帧（0=全部）")
    return p.parse_args()


def load_npz_frames(data_dir):
    """加载 npz 格式的测试集。"""
    pattern = os.path.join(data_dir, "frame_*.npz")
    files = sorted(glob.glob(pattern))
    out = []
    for f in files:
        try:
            with np.load(f, allow_pickle=False) as z:
                rgb = z["rgb"]
                depth = z["depth"].astype(np.float32) if z["depth"].dtype != np.float32 else z["depth"]
                mask = z["mask"]
                out.append((f, rgb, depth, mask))
        except Exception as e:
            print(f"  ⚠️ 跳过 {f}: {e}")
    return out


def compute_iou(pred, gt, cls_id):
    """单类 IoU = intersection / union。"""
    p = (pred == cls_id).astype(bool)
    g = (gt == cls_id).astype(bool)
    inter = int(np.sum(p & g))
    union = int(np.sum(p | g))
    return float(inter) / union if union > 0 else 1.0, inter, union


def compute_metrics(pred_mask, gt_mask, n_classes):
    """计算一帧的 per-class metrics。"""
    ious, recalls, inters, unions = {}, {}, {}, {}
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)

    pred_flat = pred_mask.reshape(-1)
    gt_flat = gt_mask.reshape(-1)
    # 只统计 gt 有效像素 (包括背景 0)
    valid = (gt_flat >= 0) & (gt_flat < n_classes) & (pred_flat >= 0) & (pred_flat < n_classes)
    for t, p in zip(gt_flat[valid], pred_flat[valid]):
        confusion[int(t), int(p)] += 1

    for c in range(n_classes):
        iou, inter, union = compute_iou(pred_mask, gt_mask, c)
        ious[c] = iou
        inters[c] = inter
        unions[c] = union
        # recall: TP / (TP + FN)
        tp = inter
        fn = union - inter
        recalls[c] = float(tp) / (tp + fn) if (tp + fn) > 0 else 1.0

    return {
        "ious": ious,
        "recalls": recalls,
        "inters": inters,
        "unions": unions,
        "confusion": confusion,
    }


def run_eval(model_path, frames, class_names, export_dir=None, min_iou=0.3):
    """对所有帧跑推理 + 计算指标。"""
    from core import seg_net as sn

    print(f"\n加载模型: {model_path}")
    model = sn.load_model(model_path)
    print(f"  模型: {type(model).__name__}  width={getattr(model, 'width', '?')}")
    print(f"  类别: {len(class_names)} 类")

    n_classes = len(class_names)
    all_metrics = []
    confusion_sum = np.zeros((n_classes, n_classes), dtype=np.int64)
    failure_examples = []
    per_class_inter = defaultdict(int)
    per_class_union = defaultdict(int)

    t0 = time.time()
    for i, (path, rgb, depth, gt_mask) in enumerate(frames):
        t1 = time.time()
        # 推理
        pred_mask, conf_map = sn.infer(model, rgb, depth, with_conf=True)
        t_infer = time.time() - t1

        # 对齐尺寸
        if pred_mask.shape != gt_mask.shape:
            h, w = gt_mask.shape[:2]
            pred_mask = cv2.resize(pred_mask.astype(np.uint8), (w, h),
                                   interpolation=cv2.INTER_NEAREST)
            conf_map = cv2.resize(conf_map.astype(np.float32), (w, h),
                                  interpolation=cv2.INTER_NEAREST)

        m = compute_metrics(pred_mask, gt_mask, n_classes)
        all_metrics.append(m)
        confusion_sum += m["confusion"]

        # 累积 per-class inter/union（用于宏平均 IoU）
        for c in range(n_classes):
            per_class_inter[c] += m["inters"][c]
            per_class_union[c] += m["unions"][c]

        # 失败案例收集：任一类 IoU < min_iou 且 union > 0
        bad_classes = [
            (c, m["ious"][c]) for c in range(n_classes)
            if m["unions"][c] > 0 and m["ious"][c] < min_iou and c > 0
        ]
        if bad_classes and export_dir:
            failure_examples.append((path, rgb, pred_mask, gt_mask, bad_classes, t_infer))

        if (i + 1) % max(1, len(frames) // 10) == 0 or i == 0:
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (len(frames) - i - 1) if i > 0 else 0
            print(f"  [{i + 1}/{len(frames)}] infer={t_infer * 1000:.1f}ms  "
                  f"ETA={eta:.0f}s")

    # 汇总
    # 1) 宏平均 IoU（按类平均）
    macro_iou = 0.0
    n_eval = 0
    for c in range(1, n_classes):  # 跳过背景
        if per_class_union[c] > 0:
            macro_iou += per_class_inter[c] / per_class_union[c]
            n_eval += 1
    macro_iou = macro_iou / max(1, n_eval)

    # 2) 每类 IoU
    per_class_iou = {}
    for c in range(1, n_classes):
        per_class_iou[class_names[c]] = (
            per_class_inter[c] / per_class_union[c] if per_class_union[c] > 0 else None
        )

    # 3) 每类 recall（per-class）
    per_class_recall = {}
    for c in range(1, n_classes):
        tp = per_class_inter[c]
        fn = per_class_union[c] - per_class_inter[c]
        tot = tp + fn
        per_class_recall[class_names[c]] = float(tp) / tot if tot > 0 else None

    # 4) 前景 IoU（合并所有器械）
    fg_inter = sum(per_class_inter[c] for c in range(1, n_classes))
    fg_union = sum(per_class_union[c] for c in range(1, n_classes))
    fg_iou = fg_inter / fg_union if fg_union > 0 else 0.0

    # 5) 总像素 IoU（全局）
    global_inter = 0
    global_union = 0
    for c in range(n_classes):
        global_inter += per_class_inter[c]
        global_union += per_class_union[c]
    global_iou = global_inter / global_union if global_union > 0 else 0.0

    # 6) 混淆矩阵归一化（每类行归一）
    conf_norm = confusion_sum.astype(np.float64).copy()
    for c in range(n_classes):
        row_sum = conf_norm[c].sum()
        if row_sum > 0:
            conf_norm[c] /= row_sum

    elapsed = time.time() - t0

    results = {
        "schema_version": 1,
        "timestamp": time.time(),
        "datetime": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": model_path,
        "dataset": os.path.abspath(frames[0][0]) if frames else "",
        "total_frames": len(frames),
        "infer_time_s": elapsed,
        "metrics": {
            "global_iou": global_iou,
            "fg_iou": fg_iou,
            "macro_iou_no_bg": macro_iou,
        },
        "per_class_iou": per_class_iou,
        "per_class_recall": per_class_recall,
        "confusion_normalized": conf_norm.tolist(),  # float64
        "class_names": list(class_names),
        "failure_count": len(failure_examples),
    }

    return results, failure_examples


def export_failures(failures, export_dir):
    """把失败案例存成 png（左侧 GT，右侧 Pred，标注坏类）。"""
    if not failures:
        return
    os.makedirs(export_dir, exist_ok=True)
    colors = [(0, 0, 0), (0, 200, 0), (0, 100, 255), (255, 200, 0),
              (200, 0, 200), (0, 200, 200), (255, 100, 0)]
    for i, (path, rgb, pred_mask, gt_mask, bad, t_ms) in enumerate(failures):
        fname = os.path.splitext(os.path.basename(path))[0]
        rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = rgb.shape[:2]
        canvas = np.zeros((h, w * 3, 3), dtype=np.uint8)
        # RGB
        canvas[:, :w] = rgb_bgr
        # GT 叠加
        gt_vis = rgb_bgr.copy()
        for c in range(1, len(colors)):
            m = (gt_mask == c).astype(np.uint8) * 255
            if m.sum() > 0:
                gt_vis[m > 0] = colors[c]
        canvas[:, w:2 * w] = cv2.addWeighted(gt_vis, 0.4, rgb_bgr, 0.6, 0)
        # Pred 叠加
        pr_vis = rgb_bgr.copy()
        for c in range(1, len(colors)):
            m = (pred_mask == c).astype(np.uint8) * 255
            if m.sum() > 0:
                pr_vis[m > 0] = colors[c]
        canvas[:, 2 * w:] = cv2.addWeighted(pr_vis, 0.4, rgb_bgr, 0.6, 0)

        labels = " | ".join(f"{c}:{v:.2f}" for c, v in bad)
        cv2.putText(canvas, f"GT | Pred | BAD: {labels}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imwrite(os.path.join(export_dir, f"{i:04d}_{fname}.png"), canvas)


def main():
    args = parse_args()
    if not os.path.isdir(args.data):
        print(f"❌ 测试集目录不存在: {args.data}")
        sys.exit(1)

    from core import tool_registry
    class_names = tool_registry.REGISTRY.class_names(enabled_only=True)

    frames = load_npz_frames(args.data)
    if args.topk > 0:
        frames = frames[:args.topk]
    print(f"✓ 加载 {len(frames)} 帧测试样本")

    results, failures = run_eval(args.model, frames, class_names,
                                  export_dir=args.export_failures,
                                  min_iou=args.min_iou)

    print(f"\n========== 评测结果 ==========")
    m = results["metrics"]
    print(f"  总帧数:     {results['total_frames']}")
    print(f"  全局 IoU:   {m['global_iou']:.4f}")
    print(f"  前景 IoU:   {m['fg_iou']:.4f}")
    print(f"  宏平均 IoU: {m['macro_iou_no_bg']:.4f}")
    print(f"\n  每类 IoU:")
    for name, v in results["per_class_iou"].items():
        print(f"    {name:12s}  {v:.4f}" if v is not None else f"    {name:12s}  N/A")
    print(f"\n  每类 Recall:")
    for name, v in results["per_class_recall"].items():
        print(f"    {name:12s}  {v:.4f}" if v is not None else f"    {name:12s}  N/A")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n✓ 结果 JSON 已保存: {args.out}")

    if args.export_failures and failures:
        export_failures(failures, args.export_failures)
        print(f"✓ 失败案例已导出: {args.export_failures} ({len(failures)} 帧)")


if __name__ == "__main__":
    main()
