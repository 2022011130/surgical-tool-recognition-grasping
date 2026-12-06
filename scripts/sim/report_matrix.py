# -*- coding: utf-8 -*-
"""汇总仿真矩阵：Wilson 区间、失败矩阵、剪刀启用评审、各验收环节报告。

只读取已有日志/JSON，不跑仿真。典型用法：

  python scripts/sim/report_matrix.py \
    --sweep logs/sweep_scissors_review_4cls_20261206_r2/summary.json \
    --baseline logs/sweep_perception60_final_20261206/summary.json \
    --out logs/report_20261206

输出 report.json / report.md；若 sweep 含 scissors 且给了 baseline，另出
scissors_review.json（旧三类逐 seed 无回退门禁 + 剪刀仿真成功率 Wilson 区间）。
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OLD_TOOLS = ("scalpel", "hemostat", "forceps")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """二项分布的 Wilson 95% 置信区间。"""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def load_json(path: Path):
    if path and path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def summarize_sweep(sweep: dict) -> dict:
    rows = sweep.get("rows", [])
    by_tool = defaultdict(list)
    for r in rows:
        by_tool[r["tool"]].append(r)
    tools = {}
    for tool, tr in sorted(by_tool.items()):
        ok = sum(1 for r in tr if r.get("ok"))
        lo, hi = wilson(ok, len(tr))
        tools[tool] = {
            "ok": ok, "n": len(tr), "rate": round(ok / max(1, len(tr)), 4),
            "wilson95": [round(lo, 4), round(hi, 4)],
            "fail_tags": dict(Counter(r.get("tag", "?") for r in tr if not r.get("ok"))),
        }
    return {
        "source": sweep.get("source"),
        "seeds": sweep.get("seeds"),
        "total": len(rows),
        "ok": sum(1 for r in rows if r.get("ok")),
        "tools": tools,
    }


def regressions(new: dict, baseline: dict) -> list[dict]:
    base = {(r["seed"], r["tool"]): r for r in baseline.get("rows", [])}
    out = []
    for r in new.get("rows", []):
        b = base.get((r["seed"], r["tool"]))
        if b and b.get("ok") and not r.get("ok"):
            out.append({"seed": r["seed"], "tool": r["tool"],
                        "new_tag": r.get("tag"), "baseline_tag": b.get("tag")})
    return out


def improvements(new: dict, baseline: dict) -> list[dict]:
    base = {(r["seed"], r["tool"]): r for r in baseline.get("rows", [])}
    out = []
    for r in new.get("rows", []):
        b = base.get((r["seed"], r["tool"]))
        if b and (not b.get("ok")) and r.get("ok"):
            out.append({"seed": r["seed"], "tool": r["tool"],
                        "new_tag": r.get("tag"), "baseline_tag": b.get("tag")})
    return out


def find_latest(pattern: str) -> Path | None:
    paths = sorted(ROOT.glob(pattern), key=lambda p: p.stat().st_mtime)
    return paths[-1] if paths else None


def md_table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="仿真矩阵汇总与评审报告")
    ap.add_argument("--sweep", action="append", default=[],
                    help="抓取矩阵 summary.json，可重复")
    ap.add_argument("--baseline", default=None, help="3 类基线 summary.json")
    ap.add_argument("--e2e", default=None, help="语言→抓取→放置 summary.json")
    ap.add_argument("--diag", default=None, help="失败时序诊断 summary.json")
    ap.add_argument("--pose6d", default=None, help="合成 6D summary.json")
    ap.add_argument("--ablation", action="append", default=[],
                    help="消融/训练评测 JSON（可选，可重复）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else (
        ROOT / "logs" / f"report_{time.strftime('%Y%m%d_%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)

    sweeps = []
    for s in args.sweep:
        data = load_json(Path(s))
        if data:
            sweeps.append({"path": s, **summarize_sweep(data)})

    baseline = load_json(Path(args.baseline)) if args.baseline else None
    review = None
    review_path = None
    latest = None
    for p in reversed(args.sweep):
        cand = load_json(Path(p))
        if cand and "scissors" in cand.get("tools", []):
            review_path, latest = p, cand
            break
    if baseline and latest:
        reg = regressions(latest, baseline)
        imp = improvements(latest, baseline)
        ss = summarize_sweep(latest)["tools"]["scissors"]
        old_no_reg = len([r for r in reg if r["tool"] in OLD_TOOLS]) == 0
        base_sum = summarize_sweep(baseline)["tools"]
        old_agg_new = {t: v["ok"] for t, v in summarize_sweep(latest)["tools"].items()
                       if t in OLD_TOOLS}
        old_agg_base = {t: base_sum[t]["ok"] for t in OLD_TOOLS if t in base_sum}
        review = {
            "kind": "scissors_enable_review",
            "validation_type": "simulation_only",
            "note": ("仅仿真/PURE_PHYSICAL 抓取矩阵；不改变 config/tools.json，"
                     "scissors 仍保持 enabled=false，真机启用需另行评审"),
            "baseline": args.baseline,
            "sweep": review_path,
            "seeds": latest.get("seeds"),
            "old_three_no_regression": old_no_reg,
            "regressions": reg,
            "improvements": imp,
            "old_three_aggregate": {"new": old_agg_new, "baseline": old_agg_base},
            "interpretation": (
                "旧三类存在逐 seed 翻转（见 regressions/improvements）。若回退与改善"
                "落在同一器械且总数不变，说明该器械处于临界稳定态，加入第 4 件器械"
                "会改变接触求解顺序；但按冻结的逐 seed 判据仍视为回退，故不启用剪刀。"),
            "scissors": ss,
            "decision": {
                "enabled_after_review": False,
                "reason": ("旧三类无逐 seed 回退" if old_no_reg
                           else "存在旧三类逐 seed 回退"),
                "scissors_evidence": (
                    f"{ss['ok']}/{ss['n']} PURE_PHYSICAL，"
                    f"Wilson95=[{ss['wilson95'][0]:.3f},{ss['wilson95'][1]:.3f}]"),
            },
        }
        (out_dir / "scissors_review.json").write_text(
            json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[report] 剪刀评审 JSON -> {out_dir / 'scissors_review.json'}",
              flush=True)

    e2e = load_json(Path(args.e2e)) if args.e2e else None
    diag = load_json(Path(args.diag)) if args.diag else None
    pose6d_path = Path(args.pose6d) if args.pose6d else find_latest(
        "logs/pose6d_synthetic_*/summary.json")
    pose6d = load_json(pose6d_path) if pose6d_path else None
    ablations = [x for x in (load_json(Path(p)) for p in args.ablation) if x]

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sweeps": sweeps,
        "scissors_review": review,
        "e2e_language_place": e2e,
        "failure_trace": diag,
        "pose6d_synthetic": pose6d,
        "ablations": ablations,
    }
    (out_dir / "report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 仿真验收矩阵报告", "",
             f"生成时间：{payload['generated_at']}", ""]
    if sweeps:
        lines += ["## 抓取成功矩阵（PURE_PHYSICAL）", ""]
        for sw in sweeps:
            lines += [f"来源：`{sw['path']}`", "",
                      md_table(["器械", "成功/总数", "成功率", "Wilson 95%", "失败标签"],
                               [[t, f"{v['ok']}/{v['n']}", f"{v['rate']*100:.1f}%",
                                 f"[{v['wilson95'][0]*100:.1f}%, {v['wilson95'][1]*100:.1f}%]",
                                 json.dumps(v['fail_tags'], ensure_ascii=False)]
                                for t, v in sw["tools"].items()]), ""]
    if review:
        lines += ["## 剪刀启用评审（仿真）", "",
                  f"- 旧三类逐 seed 无回退：**{'是' if review['old_three_no_regression'] else '否'}**",
                  f"- 回退项：{json.dumps(review['regressions'], ensure_ascii=False)}",
                  f"- 改善项：{json.dumps(review.get('improvements', []), ensure_ascii=False)}",
                  f"- 旧三类总数：本次 {json.dumps(review['old_three_aggregate']['new'], ensure_ascii=False)}"
                  f" / 对照 {json.dumps(review['old_three_aggregate']['baseline'], ensure_ascii=False)}",
                  f"- 剪刀：{review['decision']['scissors_evidence']}",
                  "- 评审后启用：**否（保持 enabled=false）**", ""]
    if e2e:
        lines += ["## 语言 → 抓取 → 放置（仿真）", "",
                  f"- 指令解析：{'通过' if e2e.get('parse_all_ok') else '未通过'}",
                  f"- 抓取：{e2e.get('grasp_ok')}/{e2e.get('total')}，"
                  f"Wilson95 {e2e.get('grasp_wilson95', '—')}",
                  f"- 抓取+放置：{e2e.get('place_ok')}/{e2e.get('total')}，"
                  f"Wilson95 {e2e.get('place_wilson95', '—')}",
                  f"- 抓取失败：{json.dumps(e2e.get('grasp_fail_hist', {}), ensure_ascii=False)}",
                  f"- 放置失败：{json.dumps(e2e.get('place_fail_hist', {}), ensure_ascii=False)}"]
        per_tool = e2e.get("per_tool") or {}
        if per_tool:
            rows = []
            for t, v in per_tool.items():
                g, p = v["grasp"], v["place"]
                rows.append([t, f"{g['ok']}/{g['n']}", f"{g['rate']*100:.1f}%",
                             f"[{g['wilson95'][0]*100:.1f}, {g['wilson95'][1]*100:.1f}]",
                             f"{p['ok']}/{p['n']}", f"{p['rate']*100:.1f}%",
                             f"[{p['wilson95'][0]*100:.1f}, {p['wilson95'][1]*100:.1f}]"])
            lines += ["", md_table(["器械", "抓取", "抓取率", "抓取 Wilson95",
                                     "抓取+放置", "放置率", "放置 Wilson95"], rows)]
        lines.append(f"- 说明：{e2e.get('note', '')}")
        lines.append("")
    if diag:
        lines += ["## 失败根因时序诊断（仿真）", "",
                  md_table(["器械", "seed", "安全", "验收标签", "主因", "证据",
                            "最大力/N", "闭合前间距/mm", "闭合前对中/mm", "抬升漂移/mm"],
                           [[c["tool"], c["seed"], int(c["safety"]), c["tag"],
                             c["classification"], ",".join(c.get("evidence_flags", [])),
                             c.get("max_total_force_N"), c.get("preclose_gap_mm"),
                             c.get("preclose_align_mm"), c.get("lift_drift_max_mm")]
                            for c in diag.get("cases", [])]), ""]
    if pose6d:
        lines += ["## 6D 链路（合成网格验证）", "",
                  f"> {pose6d.get('caveat', '')}", "",
                  md_table(["器械", "ADD-S 均值/mm", "5cm+5° 命中率", "渲染来源"],
                           [[t["tool"], f"{t['mean_add_s_m']*1000:.2f}",
                             f"{t['hit_rate_5cm_5deg']*100:.0f}%", t["render_source"]]
                            for t in pose6d.get("tools", [])]), ""]
    if ablations:
        lines += ["## 消融 / 训练评测", ""]
        for ab in ablations:
            if ab.get("kind") == "yolo_v4_frozen_test_review":
                oc = ab.get("overall", {})
                ap50 = (oc.get("AP50") or [float("nan")])[0]
                ap50_95 = (oc.get("AP50_95") or [float("nan")])[0]
                lines += [f"### v4 冻结 test（{ab.get('seeds')} seeds）",
                          f"- 总体 AP50：{ap50:.4f}，AP50:95：{ap50_95:.4f}",
                          f"- 注意：{ab.get('note', '')}", ""]
                lines.append(md_table(
                    ["类别", "AP50", "AP50:95"],
                    [[c, f"{v['AP50_mean']:.4f} ± {v['AP50_std']:.4f}",
                      f"{v['AP50_95_mean']:.4f} ± {v['AP50_95_std']:.4f}"]
                     for c, v in ab.get("per_class", {}).items()]))
                lines.append("")
            elif ab.get("kind") == "yolo_v4_ablation":
                lines.append(md_table(
                    ["tag", "rc", "mask AP50", "mask AP"],
                    [[r["tag"], r["rc"], r.get("mask_ap50", "-"), r.get("mask_ap", "-")]
                     for r in ab.get("runs", [])]))
                lines.append("")
            else:
                lines += [f"- 已载入一份 JSON（kind={ab.get('kind', '?')}），详见 report.json", ""]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] 报告 -> {out_dir / 'report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
