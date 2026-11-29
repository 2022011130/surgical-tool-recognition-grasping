#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""汇总多轮多种子结果：成功率、Wilson 95% 区间与失败标签矩阵。

输入（每条链路可给多轮，文件顺序即轮次）：
  --rule        grasp_seed_sweep.py 产出的 summary.json（source=network）
  --perception  grasp_seed_sweep.py 产出的 summary.json（source=perception）
  --bc          eval_policy.py --json 产出的逐 seed JSON（只取 arm=bc 的行）
                同一轮拆成多个文件时用 `+` 连接，例如 a.json+b.json

输出：控制台摘要 + 可选 Markdown（--md）与机读 JSON（--json），用于 docs/results.md。
同一轮内的种子是该链路的固定集合；跨轮重复同一批种子，用于估计方差。

用法：
  python scripts/sim/aggregate_sweeps.py \
      --rule logs/stats/rule_r1/summary.json logs/stats/rule_r2/summary.json \
      --perception logs/stats/perception_r1/summary.json ... \
      --bc logs/stats/bc_r1.json ... --md logs/stats/summary.md
"""
import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

TOOL_CN = {"scalpel": "手术刀", "hemostat": "止血钳", "forceps": "镊子"}
SOURCE_CN = {"rule": "规则(network)", "perception": "感知(perception)", "bc": "BC 策略"}


def wilson(k, n, z=1.96):
    """Wilson 95% 置信区间（比例）。n=0 返回 (0, 0)。"""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _load_sweep(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    rows = [{"tool": r["tool"], "seed": int(r["seed"]),
             "ok": bool(r.get("ok")), "tag": r.get("tag", "NO_RESULT")}
            for r in data.get("rows", [])]
    return rows, data.get("seeds", [])


def _load_policy(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    rows = [{"tool": r["tool"], "seed": int(r["seed"]),
             "ok": bool(r.get("ok")), "tag": r.get("tag", "NO_RESULT")}
            for r in data.get("rows", []) if r.get("arm") == "bc"]
    return rows, data.get("seeds", [])


def _rounds(paths, loader):
    """每个参数是一轮；同一轮的多个文件用 `+` 连接（BC 按器械分进程时使用）。"""
    rounds = []
    for spec in paths:
        rows, seeds = [], []
        for path in spec.split("+"):
            r, s = loader(path)
            rows += r
            seeds += s
        if not rows:
            raise SystemExit(f"没有可用结果：{spec}")
        rounds.append({"path": spec, "rows": rows, "seeds": sorted(set(seeds))})
    return rounds


def _stats(rounds, source):
    """按器械与总体统计：每轮 k/n、合并 k/n、Wilson 区间、失败标签。"""
    per_round = defaultdict(dict)   # tool -> {round_idx: (k, n)}
    pooled = defaultdict(lambda: [0, 0])
    tags = defaultdict(Counter)     # tool -> Counter(tag)
    for i, rd in enumerate(rounds):
        counts = defaultdict(lambda: [0, 0])
        for r in rd["rows"]:
            n = counts[r["tool"]]
            n[1] += 1
            pooled[r["tool"]][1] += 1
            if r["ok"]:
                n[0] += 1
                pooled[r["tool"]][0] += 1
            else:
                tags[r["tool"]][r["tag"]] += 1
        for tool, (k, n) in counts.items():
            per_round[tool][i] = (k, n)
    total = [sum(v[0] for v in pooled.values()), sum(v[1] for v in pooled.values())]
    return {"per_round": per_round, "pooled": dict(pooled), "tags": tags,
            "total": total, "rounds": len(rounds)}


def _pct(k, n):
    return f"{100.0 * k / n:.1f}%" if n else "-"


def _md_table(all_stats):
    rounds = max(n for _source, _stats, n in all_stats)
    header = ["链路", "器械"] + [f"R{i + 1}" for i in range(rounds)] + \
             ["合计", "成功率", "Wilson 95%"]
    lines = ["| " + " | ".join(header) + " |",
             "|---" * len(header) + "|"]
    for source, stats, n_rounds in all_stats:
        tools = sorted(stats["pooled"])
        for tool in tools + ["__total__"]:
            if tool == "__total__":
                name = "**合计**"
                k, n = stats["total"]
                per = None
            else:
                name = TOOL_CN.get(tool, tool)
                k, n = stats["pooled"][tool]
                per = stats["per_round"].get(tool, {})
            cells = []
            for i in range(rounds):
                if per is None or i >= n_rounds:
                    cells.append("-")
                elif i in per:
                    rk, rn = per[i]
                    cells.append(f"{rk}/{rn}")
                else:
                    cells.append("-")
            lo, hi = wilson(k, n)
            lines.append(
                f"| {SOURCE_CN.get(source, source)} | {name} | " + " | ".join(cells)
                + f" | **{k}/{n}** | {_pct(k, n)} | [{100*lo:.1f}%, {100*hi:.1f}%] |")
    return lines


def _md_tags(all_stats):
    lines = ["| 链路 | 器械 | 失败标签 | 次数 |", "|---|---|---|---|"]
    any_tag = False
    for source, stats, _rounds_n in all_stats:
        for tool in sorted(stats["tags"]):
            for tag, cnt in stats["tags"][tool].most_common():
                any_tag = True
                lines.append(f"| {SOURCE_CN.get(source, source)} | "
                             f"{TOOL_CN.get(tool, tool)} | `{tag}` | {cnt} |")
    return lines if any_tag else []


def main():
    ap = argparse.ArgumentParser(description="多轮多种子统计汇总")
    ap.add_argument("--rule", nargs="+", default=[], help="规则链路 summary.json（可多轮）")
    ap.add_argument("--perception", nargs="+", default=[], help="感知链路 summary.json")
    ap.add_argument("--bc", nargs="+", default=[], help="eval_policy --json 结果")
    ap.add_argument("--md", default=None, help="Markdown 输出路径")
    ap.add_argument("--json", default=None, help="机读汇总输出路径")
    args = ap.parse_args()

    specs = [("rule", args.rule, _load_sweep),
             ("perception", args.perception, _load_sweep),
             ("bc", args.bc, _load_policy)]
    all_stats = []
    payload = {}
    for source, paths, loader in specs:
        if not paths:
            continue
        rounds = _rounds(paths, loader)
        stats = _stats(rounds, source)
        all_stats.append((source, stats, len(rounds)))
        seed_sets = [sorted(rd["seeds"]) for rd in rounds if rd["seeds"]]
        if seed_sets and any(s != seed_sets[0] for s in seed_sets[1:]):
            print(f"[warn] {source} 各轮种子集合不一致：{seed_sets}", file=sys.stderr)
        payload[source] = {
            "rounds": len(rounds),
            "seeds_per_round": seed_sets[0] if seed_sets else [],
            "per_tool": {t: {"ok": k, "n": n, "rate": (k / n if n else 0.0),
                             "wilson95": list(wilson(k, n))}
                         for t, (k, n) in stats["pooled"].items()},
            "total": {"ok": stats["total"][0], "n": stats["total"][1],
                      "rate": (stats["total"][0] / stats["total"][1]
                               if stats["total"][1] else 0.0),
                      "wilson95": list(wilson(*stats["total"]))},
            "fail_tags": {t: dict(c) for t, c in stats["tags"].items()},
        }

    if not all_stats:
        raise SystemExit("至少给出一组 --rule / --perception / --bc 结果")

    lines = ["", "## 多轮重复统计", "",
             "同一链路重复多轮、每轮同一批种子；合并成功率按每轮试验合并计算，"
             "Wilson 区间按合并后的 k/n 估计（未做配对检验）。", ""]
    lines += _md_table(all_stats)
    tag_lines = _md_tags(all_stats)
    if tag_lines:
        lines += ["", "失败标签矩阵：", ""] + tag_lines
    md = "\n".join(lines)
    print(md)

    if args.md:
        os.makedirs(os.path.dirname(os.path.abspath(args.md)), exist_ok=True)
        with open(args.md, "w", encoding="utf-8") as f:
            f.write(md + "\n")
        print(f"\n[md] 已写入 {args.md}", flush=True)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[json] 已写入 {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
