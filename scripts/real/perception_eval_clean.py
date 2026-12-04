#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""干净视野历史帧的 open-vocab (gdino) 识别评估。

历史帧只有 RGB png（无 depth），但 GroundingDinoBackend 是纯 RGB 路径
（ROI 裁剪 -> 区分性 prompt -> gdino -> match_tool 映射 -> fine metal 掩码），
不依赖 depth / _z_gate，因此可直接评估"检测"能力。

技巧：设 OPEN_VOCAB_MIN_SCORE=0.05 导入，拿到 gdino 每类原始最高分，
再自行按 0.35/0.25/0.20/0.15/0.10 统计检出率 —— 一次推理覆盖所有阈值。
"""
import os
import sys
import json

os.environ.setdefault("OPEN_VOCAB_BACKEND", "gdino")
os.environ["OPEN_VOCAB_MIN_SCORE"] = "0.05"  # 拿原始分；阈值统计在脚本里做

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from core import open_vocab  # noqa: E402
from core import camera  # noqa: E402

FRAMES = [
    r"real_data/dataset/2026-12-03/night_campaign/check_2135/perception/raw_frame.png",
    r"real_data/dataset/2026-12-03/night_campaign/precheck_2150/perception/raw_frame.png",
    r"real_data/dataset/2026-12-03/night_campaign/precheck_net_2150/perception/raw_frame.png",
    r"real_data/dataset/2026-12-03/night_campaign/rate_t025/perception/raw_frame.png",
]
TOOLS = ["scalpel", "hemostat", "forceps"]
THRESHOLDS = [0.35, 0.25, 0.20, 0.15, 0.10]


def load_rgb(path):
    bgr = cv2.imread(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def run_cfg(frames_rgb, roi, all_classes, fine, query, tag):
    os.environ["OPEN_VOCAB_PIXEL_ROI"] = roi
    os.environ["OPEN_VOCAB_ALL_CLASSES"] = "1" if all_classes else "0"
    os.environ["OPEN_VOCAB_FINE_MASK"] = fine
    be = open_vocab.get_backend("gdino")
    per_frame = []
    for i, rgb in enumerate(frames_rgb):
        dets = be.detect(rgb, None, query) or []
        d = {}
        for it in dets:
            d[it["label"]] = {
                "score": round(float(it["score"]), 3),
                "px": int(np.count_nonzero(it["mask"])),
            }
        per_frame.append(d)
    summary = {}
    for t in TOOLS:
        scores = [f.get(t, {}).get("score", 0.0) for f in per_frame]
        nonzero = [s for s in scores if s > 0]
        row = {
            "raw_scores": scores,
            "n_detected_raw": len(nonzero),
            "mean_score": round(sum(nonzero) / len(nonzero), 3) if nonzero else 0.0,
        }
        for thr in THRESHOLDS:
            row[f"rate@{thr:.2f}"] = round(sum(1 for s in scores if s >= thr) / len(scores), 2)
        summary[t] = row
    return {"tag": tag, "roi": roi, "all_classes": all_classes, "fine": fine,
            "query": query, "per_frame": per_frame, "summary": summary}


def main():
    raws = [load_rgb(os.path.join(ROOT, p)) for p in FRAMES]
    n = len(raws)
    print(f"loaded {n} clean frames")
    # 颜色校正：从首帧估 white-patch 增益，应用到全部
    bgr0 = cv2.cvtColor(raws[0], cv2.COLOR_RGB2BGR)
    gain = camera.estimate_color_gain(bgr0)
    print(f"color gain_bgr={[round(g,3) for g in gain]}")
    corrs = [camera.apply_color_gain(rgb, gain) for rgb in raws]

    configs = [
        # tag, roi, all_classes, fine, query
        ("base", "280,110,570,310", True, "metal", "scalpel.hemostat.forceps"),
        ("wide_roi", "0,80,640,320", True, "metal", "scalpel.hemostat.forceps"),
        ("box_mask", "280,110,570,310", True, "box", "scalpel.hemostat.forceps"),
        ("no_allc", "280,110,570,310", False, "metal", "scalpel.hemostat.forceps"),
        ("q_scalpel", "280,110,570,310", False, "metal", "scalpel"),
        ("q_hemostat", "280,110,570,310", False, "metal", "hemostat"),
        ("q_forceps", "280,110,570,310", False, "metal", "forceps"),
    ]
    results = []
    for tag, roi, ac, fine, q in configs:
        for variant, fr in (("raw", raws), ("corr", corrs)):
            r = run_cfg(fr, roi, ac, fine, q, f"{tag}_{variant}")
            results.append(r)
            print(f"\n=== {tag}_{variant} (roi={roi} allc={ac} fine={fine} q={q}) ===")
            for t in TOOLS:
                s = r["summary"][t]
                print(f"  {t:9s} raw={s['raw_scores']} mean={s['mean_score']:.3f}  "
                      f"@.35={s['rate@0.35']:.2f} @.20={s['rate@0.20']:.2f} "
                      f"@.10={s['rate@0.10']:.2f}")

    out = os.path.join(ROOT, "real_data", "dataset", "2026-12-04",
                       "perception_testset", "eval_clean.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\nREPORT ->", out)


if __name__ == "__main__":
    main()
