# -*- coding: utf-8 -*-
"""采集失败案例的接触力/垫间距/滑移时序，判断几何对中还是摩擦/接触模型问题。

用例（默认）：forceps seed14（常规验收）+ 安全开启下的 forceps seed1/14、hemostat seed6。
不做参数扫描、不放宽判据；只采集证据并给出启发式分类：

  GEOMETRY_XY_ALIGN     闭合前对中误差 > 3mm（抓取点/器械对中问题）
  GEOMETRY_PERP         闭合方向与工具长轴垂直偏差 > 15°
  SINGLE_SIDE_CONTACT   闭合/保持阶段始终只有单侧接触（几何/姿态问题）
  FRICTION              双侧有力但抬升中相对漂移持续增大（摩擦/夹持力不足）
  CONTACT_MODEL         接触力异常尖峰（>20N）或穿透异常（接触模型问题）
  INCONCLUSIVE          证据不足

数据来源：
  - demo 日志：``[下降结束]``（垫间距/对中误差/垂直偏差）、``[验收结果]``、``[汇总]``
  - GRASP_TRACE_CSV：core.grasp_pipeline 逐拍时序（垫中心/器械中心/相对漂移/左右力/速度）
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DEMO = ROOT / "demo_grasp.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULT_RE = re.compile(r"\[验收结果\]\s+(\S+)")
ALIGN_RE = re.compile(r"对中误差=([\d.]+)mm")
GAP_RE = re.compile(r"垫间距=([\d.]+)mm")
PERP_RE = re.compile(r"垂直偏差=([\d.]+)°")
FORCE_RE = re.compile(r"法向力=左([\d.]+)N/右([\d.]+)N")


def parse_case(text: str) -> tuple[str, int]:
    tool, seed = text.split(":", 1)
    return tool.strip(), int(seed)


def load_trace(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(row, key):
    try:
        return float(row.get(key) or "nan")
    except ValueError:
        return float("nan")


def analyze(log_text: str, rows: list[dict]) -> dict:
    tags = [re.split(r"[（(\s]", t.strip())[0] for t in RESULT_RE.findall(log_text)]
    tag = tags[-1] if tags else "NO_RESULT"
    align = float(ALIGN_RE.search(log_text).group(1)) if ALIGN_RE.search(log_text) else None
    perp = float(PERP_RE.search(log_text).group(1)) if PERP_RE.search(log_text) else None
    gap = float(GAP_RE.search(log_text).group(1)) if GAP_RE.search(log_text) else None

    pre = [r for r in rows if r["phase"] == "preclose"]
    close_rows = [r for r in rows if r["phase"] in ("close", "clamp", "hold")]
    lift = [r for r in rows if r["phase"] == "lift"]

    max_lf = max([_f(r, "left_force") for r in close_rows] or [0.0])
    max_rf = max([_f(r, "right_force") for r in close_rows] or [0.0])
    bilateral = max_lf > 0.5 and max_rf > 0.5
    max_force = max([_f(r, "left_force") + _f(r, "right_force")
                     for r in rows] or [0.0])
    lifts = [_f(r, "drift_mm") for r in lift if _f(r, "drift_mm") == _f(r, "drift_mm")]
    lift_drift = (max(lifts) - min(lifts)) if lifts else 0.0
    lift_max = max(lifts) if lifts else 0.0
    pre_gap = _f(pre[0], "gap_mm") if pre else gap
    pre_drift = _f(pre[0], "drift_mm") if pre else 0.0

    flags = []
    if align is not None and align > 3.0:
        flags.append("XY_MISALIGN")
    if perp is not None and perp > 15.0:
        flags.append("PERP_MISALIGN")
    if max_force > 20.0:
        flags.append("OVERFORCE")
    if close_rows and not bilateral and max_force > 0.1:
        flags.append("SINGLE_SIDE")
    if bilateral and lift_drift > 5.0:
        flags.append("DRIFT")
    # 主因优先级：几何对中 -> 接触/过力 -> 单侧 -> 漂移
    if "XY_MISALIGN" in flags:
        cls = "GEOMETRY_XY_ALIGN"
    elif "PERP_MISALIGN" in flags:
        cls = "GEOMETRY_PERP"
    elif "OVERFORCE" in flags:
        cls = "CONTACT_MODEL"
    elif "SINGLE_SIDE" in flags:
        cls = "SINGLE_SIDE_CONTACT"
    elif "DRIFT" in flags:
        cls = "FRICTION"
    else:
        cls = "INCONCLUSIVE"

    return {
        "tag": tag,
        "classification": cls,
        "evidence_flags": flags,
        "preclose_align_mm": align,
        "preclose_perp_deg": perp,
        "preclose_gap_mm": pre_gap,
        "preclose_drift_mm": pre_drift,
        "close_bilateral": bilateral,
        "close_max_left_N": round(max_lf, 3),
        "close_max_right_N": round(max_rf, 3),
        "max_total_force_N": round(max_force, 3),
        "lift_drift_max_mm": round(lift_max, 3),
        "lift_drift_growth_mm": round(lift_drift, 3),
        "trace_rows": len(rows),
        "phases": sorted({r["phase"] for r in rows}),
    }


def run_case(tool: str, seed: int, source: str, safety: bool, out_dir: Path,
             timeout: int) -> dict:
    csv_path = out_dir / f"{tool}_s{seed}_safety{int(safety)}.csv"
    log_path = out_dir / f"{tool}_s{seed}_safety{int(safety)}.log"
    if csv_path.exists():
        csv_path.unlink()
    env = os.environ.copy()
    env.update({
        "AUTO_GRASP": "1", "GRASP_SEED": str(seed), "TARGET_TOOL": tool,
        "GRASP_SOURCE": source, "GRASP_ALLOW_CONSTRAINT": "0",
        "GRASP_TRACE_CSV": str(csv_path.resolve()),
        "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
    })
    if safety:
        env["SAFETY_ENABLE"] = "1"
    env["CAMERA_CONFIG"] = str((out_dir / "_sim_camera.json").resolve())
    t0 = time.time()
    try:
        proc = subprocess.run([sys.executable, str(DEMO)], cwd=str(ROOT), env=env,
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=timeout)
        text = proc.stdout + (("\n----- STDERR -----\n" + proc.stderr)
                              if proc.stderr else "")
    except subprocess.TimeoutExpired as exc:
        text = (exc.stdout or "") + "\n[TIMEOUT]\n"
    log_path.write_text(text, encoding="utf-8")
    rows = load_trace(csv_path)
    res = analyze(text, rows)
    res.update({"tool": tool, "seed": seed, "safety": safety,
                "secs": round(time.time() - t0, 1),
                "csv": str(csv_path), "log": str(log_path)})
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="失败案例时序根因采集")
    ap.add_argument("--cases", default="forceps:14",
                    help="逗号分隔 tool:seed，默认 forceps:14")
    ap.add_argument("--safety-cases", default="forceps:1,forceps:14,hemostat:6",
                    help="SAFETY_ENABLE=1 的用例；传空串可禁用")
    ap.add_argument("--source", default="perception",
                    choices=["perception", "network", "geometry-rule"])
    ap.add_argument("--timeout", type=int, default=360)
    ap.add_argument("--out", default=None)
    ap.add_argument("--reanalyze", action="store_true",
                    help="不重跑仿真，仅用 --out 里已有的 log/csv 重新计算分类")
    args = ap.parse_args()

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else (ROOT / "logs" / f"diag_slip_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "_sim_camera.json").write_text("{}", encoding="utf-8")

    if args.reanalyze:
        results = []
        specs = [(*parse_case(c), False) for c in args.cases.split(",") if c.strip()]
        specs += [(*parse_case(c), True) for c in args.safety_cases.split(",") if c.strip()]
        for tool, seed, safety in specs:
            stem = f"{tool}_s{seed}_safety{int(safety)}"
            log_path, csv_path = out_dir / f"{stem}.log", out_dir / f"{stem}.csv"
            if not log_path.exists():
                print(f"[diag] 缺少 {log_path}，跳过", flush=True)
                continue
            res = analyze(log_path.read_text(encoding="utf-8"), load_trace(csv_path))
            res.update({"tool": tool, "seed": seed, "safety": safety,
                        "csv": str(csv_path), "log": str(log_path)})
            results.append(res)
            print(f"[diag] {tool} seed={seed} safety={int(safety)} -> {res['tag']} / "
                  f"{res['classification']} ({res['evidence_flags']})", flush=True)
        payload = {"kind": "sim_failure_trace",
                   "note": "仿真时序证据；分类为启发式，判据未放宽，不代表真机结论",
                   "source": args.source, "cases": results}
        path = out_dir / "summary.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[diag] 汇总已写入 {path}", flush=True)
        return 0

    results = []
    for spec in [c for c in args.cases.split(",") if c.strip()]:
        tool, seed = parse_case(spec)
        r = run_case(tool, seed, args.source, False, out_dir, args.timeout)
        results.append(r)
        print(f"[diag] {tool} seed={seed} safety=0 -> {r['tag']} / {r['classification']}",
              flush=True)
    for spec in [c for c in args.safety_cases.split(",") if c.strip()]:
        tool, seed = parse_case(spec)
        r = run_case(tool, seed, args.source, True, out_dir, args.timeout)
        results.append(r)
        print(f"[diag] {tool} seed={seed} safety=1 -> {r['tag']} / {r['classification']}",
              flush=True)

    payload = {
        "kind": "sim_failure_trace",
        "note": "仿真时序证据；分类为启发式，判据未放宽，不代表真机结论",
        "source": args.source,
        "cases": results,
    }
    path = out_dir / "summary.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[diag] 汇总已写入 {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
