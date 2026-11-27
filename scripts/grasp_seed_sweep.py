# -*- coding: utf-8 -*-
"""多种子抓取成功率批量统计（纯离线仿真，不接触真机）。

对每个 (seed, tool) 起一个 ``demo_grasp.py`` 子进程，AUTO_GRASP=1 让其抓完一次后
自动退出；解析子进程 stdout 里的 ``[验收结果]`` 行，汇总纯物理（PURE_PHYSICAL）
成功率分布。每个子进程相互独立，仿真环境隔离，结果可复现（GRASP_SEED 固定摆放）。

典型用法（必须用带 pybullet 的解释器，如 Miniconda pybullet310）::

    python scripts/grasp_seed_sweep.py --seeds 1-10 --tools scalpel,hemostat,forceps \\
        --source perception

输出：
- 每个 (seed, tool) 的原始日志写到 ``--out`` 目录（默认 logs/sweep_<source>_<ts>/）
- 控制台实时打印每行进度与最终汇总表
- ``summary.json`` 落盘，便于后续对比不同参数/版本
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo_grasp.py"
TOOLS = ("scalpel", "hemostat", "forceps")

# 匹配 "[验收结果] TAG (...)" 中的 TAG；兼容 ABORTED（用户中止）/ FAIL（安全停机）等。
RESULT_RE = re.compile(r"\[验收结果\]\s+(\S+)")
# 成功只认纯物理：验收模式下约束已禁用，PURE_PHYSICAL 即真成功。
SUCCESS_TAG = "PURE_PHYSICAL"
FAIL_TAGS = ("FAIL_SLIP", "FAIL_NO_CONTACT", "FAIL_NO_LIFT", "FAIL", "TIMEOUT",
             "NO_RESULT", "ABORTED")


def parse_seeds(spec: str) -> list[int]:
    """解析 '1-10' / '1,3,5' / '7' 形式的种子列表，按升序去重。"""
    seeds: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            lo, hi = int(a), int(b)
            if lo > hi:
                lo, hi = hi, lo
            seeds.update(range(lo, hi + 1))
        else:
            seeds.add(int(part))
    return sorted(seeds)


def _clean_tag(raw: str) -> str:
    """TAG 后可能紧跟括号说明（中英文），只取主标签。"""
    return re.split(r"[（(\s]", raw.strip())[0]


def run_one(seed: int, tool: str, source: str, out_dir: Path,
            extra_env: dict, timeout: int) -> dict:
    env = os.environ.copy()
    # 验收口径：自动无头、禁用兜底约束、固定摆放、UTF-8 输出。
    env.update({
        "AUTO_GRASP": "1",
        "GRASP_SEED": str(seed),
        "TARGET_TOOL": tool,
        "GRASP_SOURCE": source,
        "GRASP_ALLOW_CONSTRAINT": "0",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
    })
    env.update(extra_env)
    log_path = out_dir / f"s{seed:02d}_{tool}.log"
    t0 = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, str(DEMO)],
            cwd=str(ROOT), env=env,
            capture_output=True, text=True,
            encoding="utf-8", errors="replace",
            timeout=timeout,
        )
        text = proc.stdout
        if proc.stderr:
            text += "\n----- STDERR -----\n" + proc.stderr
        timed_out = False
    except subprocess.TimeoutExpired as e:
        text = (e.stdout or "") + "\n----- STDERR -----\n" + (e.stderr or "")
        text += f"\n[TIMEOUT] 超过 {timeout}s 未退出，已强杀\n"
        timed_out = True

    log_path.write_text(text, encoding="utf-8")
    tags = [_clean_tag(t) for t in RESULT_RE.findall(text)]
    final = tags[-1] if tags else ("TIMEOUT" if timed_out else "NO_RESULT")
    secs = round(time.time() - t0, 1)
    return {
        "seed": seed,
        "tool": tool,
        "tag": final,
        "attempts": len(tags),
        "ok": final == SUCCESS_TAG,
        "secs": secs,
        "log": str(log_path),
    }


def _print_table(rows: list[dict], seeds: list[int], tools: list[str]) -> None:
    by = {(r["seed"], r["tool"]): r for r in rows}
    # 表头
    header = ["seed"] + tools + ["成功数", "总数", "成功率"]
    widths = [max(len(str(c)), 6) for c in header]
    def fmt_row(cells):
        return "  ".join(str(c).ljust(widths[i]) for i, c in enumerate(cells))
    print()
    print(fmt_row(header))
    print("-" * (sum(widths) + 2 * (len(widths) - 1)))
    overall_ok = overall_n = 0
    per_tool_ok = Counter()
    per_tool_n = Counter()
    for seed in seeds:
        cells = [str(seed)]
        ok = n = 0
        for tool in tools:
            r = by.get((seed, tool))
            if r is None:
                cells.append("-")
                continue
            n += 1
            per_tool_n[tool] += 1
            mark = "OK" if r["ok"] else r["tag"]
            cells.append(mark)
            if r["ok"]:
                ok += 1
                per_tool_ok[tool] += 1
        overall_ok += ok
        overall_n += n
        rate = f"{ok}/{n}" if n else "-"
        pct = f"{100*ok/n:.0f}%" if n else "-"
        cells += [str(ok), str(n), f"{rate} ({pct})"]
        print(fmt_row(cells))
    print("-" * (sum(widths) + 2 * (len(widths) - 1)))
    # 汇总行：每工具成功率 + 总体
    cells = ["合计"]
    for tool in tools:
        o, t = per_tool_ok[tool], per_tool_n[tool]
        cells.append(f"{o}/{t}" if t else "-")
    pct = f"{100*overall_ok/overall_n:.1f}%" if overall_n else "-"
    cells += [str(overall_ok), str(overall_n), f"{overall_ok}/{overall_n} ({pct})"]
    print(fmt_row(cells))
    print()
    # 失败标签直方图
    hist = Counter(r["tag"] for r in rows if not r["ok"])
    if hist:
        print("失败标签分布：")
        for tag, cnt in hist.most_common():
            print(f"  {tag:<18} {cnt}")
    else:
        print("全部成功，无失败。")


def main() -> int:
    ap = argparse.ArgumentParser(description="多种子抓取纯物理成功率批量统计")
    ap.add_argument("--seeds", default="1-10", help="如 1-10 或 1,3,5,7")
    ap.add_argument("--tools", default=",".join(TOOLS),
                    help="逗号分隔，默认 scalpel,hemostat,forceps")
    ap.add_argument("--source", default="perception",
                    choices=["perception", "network"])
    ap.add_argument("--close-scale", default=None,
                    help="覆盖 GRASP_CLOSE_SCALE（默认不设，走 demo 内置 0.6）")
    ap.add_argument("--timeout", type=int, default=300,
                    help="单个 (seed,tool) 子进程超时秒数")
    ap.add_argument("--out", default=None, help="日志/汇总输出目录")
    args = ap.parse_args()

    seeds = parse_seeds(args.seeds)
    tools = [t.strip() for t in args.tools.split(",") if t.strip()]
    extra_env: dict = {}
    if args.close_scale:
        extra_env["GRASP_CLOSE_SCALE"] = str(args.close_scale)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else (ROOT / "logs" / f"sweep_{args.source}_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    total = len(seeds) * len(tools)
    print(f"[sweep] python={sys.executable}", flush=True)
    print(f"[sweep] source={args.source}  seeds={seeds}  tools={tools}  "
          f"close_scale={args.close_scale or 'default(0.6)'}  total={total}  "
          f"timeout={args.timeout}s", flush=True)
    print(f"[sweep] 日志输出目录: {out_dir}", flush=True)

    rows: list[dict] = []
    t_start = time.time()
    for i, seed in enumerate(seeds, 1):
        for tool in tools:
            idx = (i - 1) * len(tools) + tools.index(tool) + 1
            r = run_one(seed, tool, args.source, out_dir, extra_env, args.timeout)
            rows.append(r)
            status = "OK" if r["ok"] else f"FAIL({r['tag']})"
            print(f"[{idx}/{total}] seed={seed:<3} tool={tool:<9} -> {status}  "
                  f"attempts={r['attempts']}  {r['secs']}s", flush=True)

    elapsed = round(time.time() - t_start, 1)
    _print_table(rows, seeds, tools)

    ok = sum(1 for r in rows if r["ok"])
    summary = {
        "source": args.source,
        "close_scale": args.close_scale,
        "seeds": seeds,
        "tools": tools,
        "total": total,
        "pure_physical": ok,
        "pure_physical_rate": round(ok / total, 4) if total else 0.0,
        "elapsed_sec": elapsed,
        "rows": rows,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[sweep] 完成：纯物理 {ok}/{total} "
          f"({100*ok/total:.1f}%)  耗时 {elapsed}s  汇总: {out_dir/'summary.json'}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
