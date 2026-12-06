# -*- coding: utf-8 -*-
"""v4 消融编排：yolov8n/s × 720/1360 帧 × 100/200 epochs × 多 seed。

需要 GPU（torch.cuda.is_available()=True）与本地预训练权重；冻结 test 一律通过
``--split-manifest data/seg_yolo_4cls/formal_split.json`` 评估，不使用新划分。

示例（AutoDL）：
  python scripts/sim/ablation_v4.py --device cuda --models n,s --epochs 100,200 \
      --seeds 0,1,2 --out runs/ablation_v4

每格产出：
  runs/ablation_v4/<variant>_<model>_<epochs>_seed<k>/seed_<k>/...
  runs/ablation_v4/<variant>_.../frozen_test_metrics.json
  runs/ablation_v4/ablation_table.json / .md
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
PY = sys.executable
CONFIGS = {
    "720": ROOT / "config" / "train_yolo_seg_4cls_contour_v3.yaml",
    "1360": ROOT / "config" / "train_yolo_seg_4cls_contour_v4.yaml",
}
DEFAULT_MODEL = {"n": "data/models/yolov8n-seg.pt", "s": "data/models/yolov8s-seg.pt"}
FROZEN_MANIFEST = "data/seg_yolo_4cls/formal_split.json"
EVAL_DATA = "data/seg_net_4cls"


def _run(cmd: list[str]) -> int:
    print(f"[ablation] >>> {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, cwd=str(ROOT), env=os.environ.copy())
    return p.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description="v4 消融编排（需 GPU）")
    ap.add_argument("--variants", default="720,1360")
    ap.add_argument("--models", default="n,s")
    ap.add_argument("--epochs", default="100,200")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs/ablation_v4")
    ap.add_argument("--model-n", default=DEFAULT_MODEL["n"])
    ap.add_argument("--model-s", default=DEFAULT_MODEL["s"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    try:
        import torch
        if args.device == "auto":
            args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            print("[ablation][错误] 请求 CUDA 但 torch.cuda.is_available()=False；"
                  "请先安装 CUDA 版 torch 或在 GPU 主机运行", flush=True)
            return 2
    except ImportError:
        print("[ablation][错误] 当前解释器没有 torch", flush=True)
        return 2

    out_root = (ROOT / args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    epochs = [int(e) for e in args.epochs.split(",") if e.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    table = []
    for variant, model, ep, seed in itertools.product(variants, models, epochs, seeds):
        tag = f"{variant}_{model}_{ep}_seed{seed}"
        run_dir = out_root / tag
        weights = ROOT / (args.model_n if model == "n" else args.model_s)
        cmd = [PY, "scripts/sim/train_yolo_seg.py",
               "--config", str(CONFIGS[variant]),
               "--model", str(weights), "--epochs", str(ep),
               "--seeds", str(seed), "--device", args.device,
               "--out", str(run_dir)]
        if args.dry_run:
            print("[ablation][dry-run] " + " ".join(cmd), flush=True)
            continue
        rc = _run(cmd)
        metrics = run_dir / f"seed_{seed}" / "frozen_test_metrics.json"
        if rc == 0:
            eval_cmd = [PY, "scripts/sim/eval_yolo_seg.py",
                        "--data", EVAL_DATA, "--split-manifest", FROZEN_MANIFEST,
                        "--split", "test",
                        "--model", str(run_dir / f"seed_{seed}" / "weights" / "best.pt"),
                        "--device", args.device, "--conf", "0.001",
                        "--max-det", "300", "--output", str(metrics)]
            rc = _run(eval_cmd)
        entry = {"tag": tag, "variant": variant, "model": model, "epochs": ep,
                 "seed": seed, "rc": rc, "metrics": str(metrics)}
        if metrics.exists():
            try:
                m = json.loads(metrics.read_text(encoding="utf-8"))
                entry["mask_ap50"] = m.get("mask", {}).get("AP50")
                entry["mask_ap"] = m.get("mask", {}).get("AP")
            except Exception:
                pass
        table.append(entry)

    payload = {"kind": "yolo_v4_ablation", "device": args.device,
               "frozen_manifest": FROZEN_MANIFEST, "runs": table,
               "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out_root / "ablation_table.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["| tag | rc | mask AP50 | mask AP |", "|---|---|---|---|"]
    for e in table:
        lines.append(f"| {e['tag']} | {e['rc']} | "
                     f"{e.get('mask_ap50', '-')} | {e.get('mask_ap', '-')} |")
    (out_root / "ablation_table.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[ablation] 表格 -> {out_root / 'ablation_table.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
