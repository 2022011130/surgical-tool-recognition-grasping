# -*- coding: utf-8 -*-
"""离线识别评估：在固定测试集（已存的 RGB+深度帧）上反复跑 net / open-vocab，
量化三把器械（scalpel/hemostat/forceps）的检出率、置信度、位置稳定性。

不打开 CAN、不驱动机械臂。用于夜间调参对比，结果可复现（同一批帧）。

用法：
    python scripts/real/perception_eval_offline.py \
        --testset real_data/dataset/2026-12-04/perception_testset \
        --out real_data/dataset/2026-12-04/perception_testset/eval_baseline.json
环境变量 SEG_SOURCE / OPEN_VOCAB_* / PERCEPTION_* 与真机一致。
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

# 感知脚本绝不驱动真机
os.environ["REAL_GRASP_ENABLE"] = "0"
os.environ["ARM_BACKEND"] = "sim"
os.environ["ROBOT_MODEL"] = "piper"
os.environ.setdefault("REAL_CAMERA", "1")
os.environ.setdefault("REAL_CAMERA_SERIAL", "263322070776")
os.environ.setdefault("OPEN_VOCAB_BACKEND", "gdino")
os.environ.setdefault("OPEN_VOCAB_MIN_SCORE", "0.35")
os.environ.setdefault("OPEN_VOCAB_PIXEL_ROI", "280,110,570,310")
os.environ.setdefault("OPEN_VOCAB_FINE_MASK", "metal")
os.environ.setdefault("OPEN_VOCAB_ALL_CLASSES", "1")
os.environ.setdefault("PERCEPTION_HEMOSTAT_DOUBLE_SHAFT", "1")
os.environ.setdefault("PERCEPTION_Z_RANGE", "0.0,0.20")
os.environ.setdefault("PERCEPTION_ROI_X", "0.10,0.55")
os.environ.setdefault("PERCEPTION_ROI_Y", "-0.50,0.10")

from core import perception  # noqa: E402
from core.calibration_chain import CalibrationChain  # noqa: E402

TOOLS = ["scalpel", "hemostat", "forceps"]
NAME_CN = {"scalpel": "手术刀", "hemostat": "止血钳", "forceps": "组织镊"}


def setup_extrinsics():
    with open(os.path.join(ROOT, "config", "calibration.json"), encoding="utf-8") as f:
        cal = json.load(f)
    chain = CalibrationChain.from_dict(cal)
    rot = chain.R_bw @ chain.R_wc
    trans = chain.R_bw @ chain.t_wc + chain.t_bw
    perception.set_extrinsics(rot, trans)


def load_testset(testset, variant):
    """variant: 'raw' | 'corr'。返回 [(rgb, depth), ...]。"""
    meta_path = os.path.join(testset, "meta.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    n = int(meta.get("n_frames", 20))
    frames = []
    for i in range(n):
        depth = np.load(os.path.join(testset, f"frame_{i:02d}_depth.npy"))
        rgb = np.load(os.path.join(testset, f"frame_{i:02d}_rgb_{variant}.npy"))
        frames.append((rgb, depth))
    return frames, meta


def run_one_source(frames, source, query, tag, overlay_dir):
    results = {t: [] for t in TOOLS}
    first_overlay = {t: None for t in TOOLS}
    for i, (rgb, depth) in enumerate(frames):
        # 闭包捕获当前帧（默认参数避免 late-binding）
        perception.set_source(lambda rgb=rgb, depth=depth: (rgb, depth))
        try:
            det = perception.detect_tools(source=source, query=query) or {}
        except Exception as exc:
            print(f"  [{tag}] frame{i} detect exception: {exc}", flush=True)
            det = {}
        seen = []
        for tool in TOOLS:
            pr = det.get(tool)
            if pr is not None and "pos" in pr:
                rec = {
                    "frame": i,
                    "score": float(pr.get("score", pr.get("conf", 0.0))),
                    "pos": [float(v) for v in pr["pos"]],
                    "yaw_deg": float(np.degrees(float(pr.get("yaw", 0.0)))),
                    "pixels": int(pr.get("pixels", 0)),
                    "fail_tag": pr.get("fail_tag"),
                    "length_mm": float(pr.get("length", 0.0)) * 1000.0,
                }
                results[tool].append(rec)
                seen.append(f"{tool}:{rec['score']:.2f}")
                if first_overlay[tool] is None and pr.get("mask") is not None:
                    ov = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    mask = pr["mask"]
                    if hasattr(mask, "shape"):
                        ov[mask > 0] = (0.35 * ov[mask > 0]
                                        + 0.65 * np.array([0, 0, 255])).astype(np.uint8)
                        ys, xs = np.nonzero(mask)
                        if xs.size:
                            cv2.rectangle(ov, (int(xs.min()), int(ys.min())),
                                          (int(xs.max()), int(ys.max())), (0, 255, 255), 2)
                            cv2.putText(ov, f"{NAME_CN[tool]} {rec['score']:.2f}",
                                        (int(xs.min()), max(20, int(ys.min()) - 8)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        first_overlay[tool] = ov
            elif pr is not None:
                # 检出但位姿失败 → 记录 fail_tag
                results[tool].append({"frame": i, "score": float(pr.get("score", 0.0)),
                                      "fail_tag": pr.get("fail_tag"), "pos": None})
        print(f"  [{tag}] frame{i:02d}: " + (", ".join(seen) if seen else "NONE"), flush=True)
    for tool, ov in first_overlay.items():
        if ov is not None:
            cv2.imwrite(os.path.join(overlay_dir, f"{tag}_{tool}.png"), ov)
    return results


def summarize(items, n_frames):
    pos_items = [it for it in items if it.get("pos") is not None]
    out = {
        "n_detections": len(items),
        "n_with_pose": len(pos_items),
        "detection_rate": len(items) / n_frames,
        "pose_rate": len(pos_items) / n_frames,
    }
    if pos_items:
        scores = [it["score"] for it in pos_items]
        pos = np.array([it["pos"] for it in pos_items])
        out.update({
            "score_mean": float(np.mean(scores)),
            "score_std": float(np.std(scores)),
            "score_min": float(np.min(scores)),
            "score_max": float(np.max(scores)),
            "pos_mean_m": pos.mean(axis=0).tolist(),
            "pos_std_mm": (pos.std(axis=0) * 1000).tolist(),
            "pos_range_mm": ((pos.max(axis=0) - pos.min(axis=0)) * 1000).tolist(),
            "pixels_mean": float(np.mean([it["pixels"] for it in pos_items])),
        })
    fails = [it["fail_tag"] for it in items if it.get("fail_tag")]
    if fails:
        out["fail_tags"] = {f: fails.count(f) for f in set(fails)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="net_raw,net_corr,ov_raw,ov_corr")
    args = ap.parse_args()

    setup_extrinsics()
    overlay_dir = os.path.join(os.path.dirname(args.out), "overlays")
    os.makedirs(overlay_dir, exist_ok=True)

    frames_raw, meta = load_testset(args.testset, "raw")
    frames_corr, _ = load_testset(args.testset, "corr")
    n_frames = len(frames_raw)

    groups = {
        "net_raw": (frames_raw, "net", None),
        "net_corr": (frames_corr, "net", None),
        "ov_raw": (frames_raw, "open-vocab", "scalpel.hemostat.forceps"),
        "ov_corr": (frames_corr, "open-vocab", "scalpel.hemostat.forceps"),
    }
    want = args.variants.split(",")

    report = {"testset": args.testset, "meta": meta, "n_frames": n_frames,
              "variants": {}}
    for tag in want:
        if tag not in groups:
            continue
        frames, source, query = groups[tag]
        print(f"=== {tag} (source={source}) ===", flush=True)
        t0 = time.time()
        res = run_one_source(frames, source, query, tag, overlay_dir)
        elapsed = time.time() - t0
        summary = {t: summarize(res[t], n_frames) for t in TOOLS}
        report["variants"][tag] = {"elapsed_s": round(elapsed, 1),
                                   "summary": summary, "raw": res}
        for t in TOOLS:
            s = summary[t]
            print(f"    {t}: rate={s['detection_rate']:.0%} pose={s['pose_rate']:.0%} "
                  f"score={s.get('score_mean', 0):.3f} std_mm={s.get('pos_std_mm')} "
                  f"fails={s.get('fail_tags', {})}", flush=True)
        print(f"    [{tag}] done in {elapsed:.1f}s", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"REPORT -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
