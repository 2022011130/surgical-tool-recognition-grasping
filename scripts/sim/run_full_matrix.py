# -*- coding: utf-8 -*-
"""一键跑仿真验收全矩阵并出报告。

顺序：剪刀四类评审矩阵 → 语言→抓取→放置 → 失败时序诊断 → 合成 6D 链路 → 汇总报告。
所有结果都在仿真/合成范围内，不代表真机能力。可分段跳过已完成的环节。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
PY = sys.executable
SIM = ROOT / "scripts" / "sim"


def run(script: str, args: list[str], env_extra: dict | None = None) -> int:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    print(f"\n[matrix] >>> {script} {' '.join(args)}", flush=True)
    p = subprocess.run([PY, str(SIM / script), *args], cwd=str(ROOT), env=env)
    print(f"[matrix] <<< {script} exit={p.returncode}", flush=True)
    return p.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description="一键仿真验收矩阵")
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--out", default=None)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--grasp-model", default="data/grasp_net/"
                    "grasp_net_b_scalpel-hemostat-forceps-scissors_seed0.pt")
    ap.add_argument("--baseline", default="logs/sweep_perception60_final_20261206/summary.json")
    ap.add_argument("--skip-review", action="store_true")
    ap.add_argument("--skip-e2e", action="store_true")
    ap.add_argument("--skip-diag", action="store_true")
    ap.add_argument("--skip-pose6d", action="store_true")
    args = ap.parse_args()

    ts = time.strftime("%Y%m%d_%H%M%S")
    root = Path(args.out) if args.out else (ROOT / "logs" / f"matrix_{ts}")
    root.mkdir(parents=True, exist_ok=True)

    review_dir = root / "sweep_review"
    if not args.skip_review:
        env = {"GRASP_REVIEW_ENABLE": "scissors", "GRASP_MODEL_PATH": args.grasp_model}
        run("grasp_seed_sweep.py",
            ["--seeds", args.seeds, "--tools", "scalpel,hemostat,forceps,scissors",
             "--source", "network", "--jobs", str(args.jobs), "--timeout", "300",
             "--out", str(review_dir), "--compare", args.baseline], env)

    e2e = root / "e2e_language_place"
    if not args.skip_e2e:
        run("e2e_language_place.py",
            ["--seeds", args.seeds, "--tools", "scalpel,hemostat,forceps",
             "--source", "perception", "--jobs", str(args.jobs), "--out", str(e2e)])

    diag = root / "diag_slip"
    if not args.skip_diag:
        run("diag_slip_trace.py",
            ["--cases", "forceps:14",
             "--safety-cases", "forceps:1,forceps:14,hemostat:6",
             "--source", "perception", "--out", str(diag)])

    pose = root / "pose6d_synthetic"
    if not args.skip_pose6d:
        run("pose6d_synthetic_pipeline.py",
            ["--samples", "5", "--views", "6", "--out", str(pose)])

    report_args = ["--sweep", str(review_dir / "summary.json"),
                   "--baseline", args.baseline, "--out", str(root / "report")]
    if (e2e / "summary.json").exists():
        report_args += ["--e2e", str(e2e / "summary.json")]
    if (diag / "summary.json").exists():
        report_args += ["--diag", str(diag / "summary.json")]
    if (pose / "summary.json").exists():
        report_args += ["--pose6d", str(pose / "summary.json")]
    if not (review_dir / "summary.json").exists():
        report_args = [a for a in report_args if a not in
                       (str(review_dir / "summary.json"), "--sweep")]
    run("report_matrix.py", report_args)

    print(f"\n[matrix] 全部完成，结果根目录：{root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
