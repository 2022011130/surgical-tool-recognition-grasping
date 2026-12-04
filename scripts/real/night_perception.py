# -*- coding: utf-8 -*-
"""真机夜间调试：纯感知预检（不打开 CAN / 不驱动机械臂）。

对 scalpel / hemostat / forceps 各采集 N 帧开放词汇识别，统计：
- 检出率、开放词汇分数、像素数、有效深度占比
- 基座系位置 / yaw / 长度 / 宽度 的均值与标准差
- 每工具保存一张掩码 + 抓取点叠加图

输出 JSON 到 $NIGHT_DIR/perception/perception_<tool>.json，叠加图同名 .png。
"""
import json
import math
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

# ---- 与 start_real_grasp.bat 保持一致的感知配置 ----
os.environ.setdefault("REAL_CAMERA", "1")
os.environ.setdefault("REAL_CAMERA_SERIAL", "263322070776")
os.environ.setdefault("SEG_SOURCE", "open-vocab")
os.environ.setdefault("OPEN_VOCAB_BACKEND", "gdino")
os.environ.setdefault("OPEN_VOCAB_MIN_SCORE", "0.35")
os.environ.setdefault("OPEN_VOCAB_PIXEL_ROI", "280,110,570,310")
os.environ.setdefault("OPEN_VOCAB_FINE_MASK", "metal")
os.environ.setdefault("PERCEPTION_HEMOSTAT_DOUBLE_SHAFT", "1")
os.environ.setdefault("PERCEPTION_Z_RANGE", "0.0,0.20")
os.environ.setdefault("PERCEPTION_ROI_X", "0.10,0.55")
os.environ.setdefault("PERCEPTION_ROI_Y", "-0.50,0.10")
# 感知脚本本身绝不驱动真机
os.environ["REAL_GRASP_ENABLE"] = "0"
os.environ["ARM_BACKEND"] = "sim"
os.environ["ROBOT_MODEL"] = "piper"

from core import camera, perception  # noqa: E402
from core.calibration_chain import CalibrationChain  # noqa: E402

TOOLS = ["scalpel", "hemostat", "forceps"]
NAME_CN = {"scalpel": "手术刀", "hemostat": "止血钳", "forceps": "组织镊"}
N_FRAMES = int(os.environ.get("NIGHT_PERCEPTION_FRAMES", "5"))
NIGHT_DIR = os.environ.get("NIGHT_DIR") or os.path.join(
    ROOT, "real_data", "dataset", time.strftime("%Y-%m-%d"),
    "night_campaign", time.strftime("%Y%m%d_%H%M%S"))
OUT_DIR = os.path.join(NIGHT_DIR, "perception")
os.makedirs(OUT_DIR, exist_ok=True)


def setup_extrinsics():
    with open(os.path.join(ROOT, "config", "calibration.json"), encoding="utf-8") as f:
        cal = json.load(f)
    chain = CalibrationChain.from_dict(cal)
    rot = chain.R_bw @ chain.R_wc
    trans = chain.R_bw @ chain.t_wc + chain.t_bw
    perception.set_extrinsics(rot, trans)
    return chain


def line_angle_delta(a, b):
    return math.degrees(abs((a - b + math.pi / 2) % math.pi - math.pi / 2))


def summarize(items):
    if not items:
        return {"detected": False, "n": 0}
    pos = np.array([it["pos_base_m"] for it in items])
    yaws = np.array([math.radians(it["yaw_base_deg"]) for it in items])
    ref = yaws[0]
    return {
        "detected": True,
        "n": len(items),
        "detection_rate": len(items) / N_FRAMES,
        "score_mean": float(np.mean([it["score"] for it in items])),
        "score_std": float(np.std([it["score"] for it in items])),
        "score_min": float(np.min([it["score"] for it in items])),
        "pos_mean_m": pos.mean(axis=0).tolist(),
        "pos_std_mm": (pos.std(axis=0) * 1000).tolist(),
        "pos_range_mm": ((pos.max(axis=0) - pos.min(axis=0)) * 1000).tolist(),
        "yaw_mean_deg": float(np.mean([it["yaw_base_deg"] for it in items])),
        "yaw_line_max_delta_deg": float(max(line_angle_delta(y, ref) for y in yaws)),
        "length_mean_mm": float(np.mean([it["length_mm"] for it in items])),
        "length_std_mm": float(np.std([it["length_mm"] for it in items])),
        "width_mean_mm": float(np.mean([it["width_mm"] for it in items])),
        "depth_ratio_min": float(np.min([it["depth_ratio"] for it in items])),
        "pixels_mean": float(np.mean([it["pixels"] for it in items])),
    }


def main():
    setup_extrinsics()
    src = camera.RealSenseSource(serial=os.environ.get("REAL_CAMERA_SERIAL"))
    src.start()
    perception.set_source(src.grab)
    # 预热
    for _ in range(15):
        src.grab()

    report = {"camera_serial": os.environ.get("REAL_CAMERA_SERIAL"),
              "seg_source": os.environ.get("SEG_SOURCE", "open-vocab"),
              "n_frames": N_FRAMES, "tools": {t: [] for t in TOOLS}}
    overlays = {t: None for t in TOOLS}
    raw_bgr = None
    detect_source = os.environ.get("SEG_SOURCE", "open-vocab")
    # open-vocab：多短语一次检测三类；net：不传 query，由分割网络给类别
    query = "scalpel.hemostat.forceps" if detect_source.startswith("open") else None
    try:
        for idx in range(N_FRAMES):
            try:
                det = perception.detect_tools(query=query) or {}
            except Exception as exc:
                print(f"[perception] frame{idx} detect exception: {exc}", flush=True)
                det = {}
            frame_rgb = None
            seen = []
            for tool in TOOLS:
                pr = det.get(tool)
                if pr is not None and "pos" in pr:
                    score = float(pr.get("score", pr.get("conf", 0.0)))
                    report["tools"][tool].append({
                        "frame": idx,
                        "score": score,
                        "pos_base_m": [float(v) for v in pr["pos"]],
                        "yaw_base_deg": math.degrees(float(pr["yaw"])),
                        "length_mm": float(pr["length"]) * 1000.0,
                        "width_mm": float(pr["width"]) * 1000.0,
                        "depth_ratio": float(pr.get("depth_ratio", 0.0)),
                        "pixels": int(pr.get("pixels", 0)),
                    })
                    seen.append(f"{tool}:{score:.2f}")
                    if overlays[tool] is None and pr.get("mask") is not None:
                        if frame_rgb is None:
                            frame_rgb, _ = src.grab()
                        ov = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                        mask = pr["mask"]
                        if hasattr(mask, "shape"):
                            ov[mask > 0] = (0.35 * ov[mask > 0]
                                            + 0.65 * np.array([0, 0, 255])).astype(np.uint8)
                            ys, xs = np.nonzero(mask)
                            if xs.size:
                                cv2.rectangle(ov, (int(xs.min()), int(ys.min())),
                                              (int(xs.max()), int(ys.max())), (0, 255, 255), 2)
                                cv2.putText(ov, f"{NAME_CN[tool]} {score:.2f}",
                                            (int(xs.min()), max(20, int(ys.min()) - 8)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        overlays[tool] = ov
            if raw_bgr is None:
                if frame_rgb is None:
                    frame_rgb, _ = src.grab()
                raw_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            print(f"[perception] frame{idx}: " + (", ".join(seen) if seen else "NONE"), flush=True)

        for tool in TOOLS:
            summary = summarize(report["tools"][tool])
            summary["frames"] = report["tools"][tool]
            report["tools"][tool] = summary
            json_path = os.path.join(OUT_DIR, f"perception_{tool}.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            if overlays[tool] is not None:
                cv2.imwrite(os.path.join(OUT_DIR, f"perception_{tool}.png"), overlays[tool])
            print(f"[perception] {tool} -> detected={summary['detected']} "
                  f"rate={summary.get('detection_rate', 0):.0%} "
                  f"score={summary.get('score_mean', 0):.3f} "
                  f"pos_std_mm={summary.get('pos_std_mm')}", flush=True)
        cv2.imwrite(os.path.join(OUT_DIR, "raw_frame.png"), raw_bgr)
        with open(os.path.join(OUT_DIR, "perception_all.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    finally:
        try:
            src.stop()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
