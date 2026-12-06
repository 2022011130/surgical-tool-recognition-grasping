# -*- coding: utf-8 -*-
"""多种子抓取成功率批量统计（纯离线仿真，不接触真机）。

对每个 (seed, tool) 起一个 ``demo_grasp.py`` 子进程，AUTO_GRASP=1 让其抓完一次后
自动退出；解析子进程 stdout 里的 ``[验收结果]`` 行，汇总纯物理（PURE_PHYSICAL）
成功率分布。每个子进程相互独立，仿真环境隔离，结果可复现（GRASP_SEED 固定摆放）。

典型用法（必须用带 pybullet 的解释器，如 Miniconda pybullet310）::

    # 并行 4 路跑 60 次，并与上一版结果自动对比
    python scripts/sim/grasp_seed_sweep.py --seeds 1-20 --tools scalpel,hemostat,forceps \\
        --source perception --jobs 4 --compare logs/sweep_xxx/summary.json

输出：
- 每个 (seed, tool) 的原始日志写到 ``--out`` 目录（默认 logs/sweep_<source>_<ts>/）
- 控制台实时打印每行进度与最终汇总表
- ``summary.json`` 落盘，便于后续对比不同参数/版本
- 指定 ``--compare`` 时额外打印与基线的逐项差异；出现回退（基线 OK -> 本次失败）
  时进程退出码为 1，可直接用于 CI / 回归守门
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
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


def _task_list(seeds: list[int], tools: list[str]) -> list[tuple[int, str]]:
    """按 seed 优先、tool 次序展开，保证汇总表与日志命名稳定。"""
    return [(seed, tool) for seed in seeds for tool in tools]


def _log_progress(idx: int, total: int, r: dict) -> None:
    status = "OK" if r["ok"] else f"FAIL({r['tag']})"
    print(f"[{idx}/{total}] seed={r['seed']:<3} tool={r['tool']:<9} -> {status}  "
          f"attempts={r['attempts']}  {r['secs']}s", flush=True)


def _run_tasks(tasks: list[tuple[int, str]], source: str, out_dir: Path,
               extra_env: dict, timeout: int, jobs: int) -> tuple[dict, float]:
    """按 jobs 并发执行；返回 ({(seed,tool): 结果}, 总耗时秒)。

    每个任务是一个独立子进程，并行只是让多个仿真同时跑，互不干扰。
    jobs<=1 时退回串行，行为与旧版一致。
    """
    results: dict = {}
    total = len(tasks)
    t_start = time.time()
    if jobs <= 1:
        for idx, (seed, tool) in enumerate(tasks, 1):
            r = run_one(seed, tool, source, out_dir, extra_env, timeout)
            results[(seed, tool)] = r
            _log_progress(idx, total, r)
        return results, time.time() - t_start

    with ThreadPoolExecutor(max_workers=jobs) as ex:
        pending = {
            ex.submit(run_one, seed, tool, source, out_dir, extra_env, timeout):
                (seed, tool)
            for seed, tool in tasks
        }
        done = 0
        for fut in as_completed(pending):
            seed, tool = pending[fut]
            done += 1
            try:
                r = fut.result()
            except Exception as exc:   # 子进程启动失败等，不应毁掉整轮统计
                r = {"seed": seed, "tool": tool, "tag": "ERROR", "attempts": 0,
                     "ok": False, "secs": 0.0, "log": "", "error": repr(exc)}
                print(f"[{done}/{total}] seed={seed:<3} tool={tool:<9} -> "
                      f"异常: {exc!r}", flush=True)
            else:
                _log_progress(done, total, r)
            results[(seed, tool)] = r
    return results, time.time() - t_start


def _fmt_rate(ok: int, n: int) -> str:
    return f"{ok}/{n} ({100 * ok / n:.1f}%)" if n else "-"


def compare_summaries(old_path: str, new_summary: dict, new_rows: dict) -> int:
    """打印与基线的差异，返回回退条数（基线 OK -> 本次失败）。"""
    data = json.loads(Path(old_path).read_text(encoding="utf-8"))
    old_rows = {(r["seed"], r["tool"]): r for r in data.get("rows", [])}

    print()
    print(f"===== 回归对比（基线 {old_path}）=====")
    for key, label in (("source", "数据来源"), ("close_scale", "夹爪闭合系数")):
        if data.get(key) != new_summary.get(key):
            print(f"[警告] {label}不一致：基线={data.get(key)!r}  "
                  f"本次={new_summary.get(key)!r}")
    if set(data.get("seeds", [])) != set(new_summary.get("seeds", [])):
        print(f"[警告] 种子集合不一致：基线={data.get('seeds')}  "
              f"本次={new_summary.get('seeds')}")
    if set(data.get("tools", [])) != set(new_summary.get("tools", [])):
        print(f"[警告] 工具集合不一致：基线={data.get('tools')}  "
              f"本次={new_summary.get('tools')}")

    old_ok = sum(1 for r in old_rows.values() if r.get("ok"))
    new_ok = sum(1 for r in new_rows.values() if r.get("ok"))
    print(f"纯物理成功率：基线 {_fmt_rate(old_ok, len(old_rows))}  "
          f"本次 {_fmt_rate(new_ok, len(new_rows))}  "
          f"差 {new_ok - old_ok:+d}")

    for tool in new_summary.get("tools", []):
        o = [r for (s, t), r in old_rows.items() if t == tool]
        n = [r for (s, t), r in new_rows.items() if t == tool]
        oo = sum(1 for r in o if r.get("ok"))
        nn = sum(1 for r in n if r.get("ok"))
        print(f"  {tool:<9} 基线 {_fmt_rate(oo, len(o))}  ->  "
              f"本次 {_fmt_rate(nn, len(n))}")

    regressions, improvements, only_new = [], [], []
    for key, nr in new_rows.items():
        old = old_rows.get(key)
        if old is None:
            only_new.append(key)
        elif old.get("ok") and not nr.get("ok"):
            regressions.append((key[0], key[1], old.get("tag"), nr.get("tag")))
        elif not old.get("ok") and nr.get("ok"):
            improvements.append((key[0], key[1], old.get("tag"), nr.get("tag")))
    only_old = [k for k in old_rows if k not in new_rows]

    if regressions:
        print(f"回退 {len(regressions)} 项（基线 OK -> 本次失败）：")
        for seed, tool, ot, nt in sorted(regressions):
            print(f"  seed={seed:<3} tool={tool:<9} {ot} -> {nt}")
    if improvements:
        print(f"改善 {len(improvements)} 项（基线失败 -> 本次 OK）：")
        for seed, tool, ot, nt in sorted(improvements):
            print(f"  seed={seed:<3} tool={tool:<9} {ot} -> {nt}")
    if only_new:
        print(f"基线缺失 {len(only_new)} 项（本次新增，无法对比）：")
        for seed, tool in sorted(only_new):
            print(f"  seed={seed:<3} tool={tool}")
    if only_old:
        print(f"本次未覆盖基线中的 {len(only_old)} 项（种子/工具范围变窄）。")
    if not regressions and not improvements and not only_new and not only_old:
        print("逐项结果与基线完全一致。")
    print()
    return len(regressions)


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
                    choices=["perception", "network", "geometry-rule"])
    ap.add_argument("--close-scale", default=None,
                    help="覆盖 GRASP_CLOSE_SCALE（默认不设，走 demo 内置 0.6）")
    ap.add_argument("--timeout", type=int, default=300,
                    help="单个 (seed,tool) 子进程超时秒数")
    ap.add_argument("--out", default=None, help="日志/汇总输出目录")
    ap.add_argument("--jobs", type=int, default=0,
                    help="并行子进程数；0 表示自动（min(4, CPU 核数)），1 为串行")
    ap.add_argument("--camera-config", default=None,
                    help="仿真相机配置 JSON；默认写 {} 使用内置仿真相机，"
                         "避免现场 camera.json 的外参污染回归")
    ap.add_argument("--compare", default=None,
                    help="基线 summary.json；有回退（OK->失败）时退出码为 1")
    args = ap.parse_args()

    seeds = parse_seeds(args.seeds)
    tools = [t.strip() for t in args.tools.split(",") if t.strip()]
    extra_env: dict = {}
    if args.close_scale:
        extra_env["GRASP_CLOSE_SCALE"] = str(args.close_scale)
    jobs = args.jobs if args.jobs > 0 else min(4, os.cpu_count() or 1)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else (ROOT / "logs" / f"sweep_{args.source}_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 仿真回归必须用仿真相机，否则 config/camera.json 里的现场外参会让整帧漏检，
    # 把硬件配置问题误判成抓取回退。
    if args.camera_config:
        cam_path = Path(args.camera_config).resolve()
        if not cam_path.exists():
            print(f"[sweep][错误] 相机配置不存在: {cam_path}", flush=True)
            return 2
    else:
        cam_path = (out_dir / "_sim_camera.json").resolve()
        cam_path.write_text("{}", encoding="utf-8")
    extra_env["CAMERA_CONFIG"] = str(cam_path)

    total = len(seeds) * len(tools)
    print(f"[sweep] python={sys.executable}", flush=True)
    print(f"[sweep] camera_config={cam_path}", flush=True)
    print(f"[sweep] source={args.source}  seeds={seeds}  tools={tools}  "
          f"close_scale={args.close_scale or 'default(0.6)'}  total={total}  "
          f"timeout={args.timeout}s  jobs={jobs}", flush=True)
    print(f"[sweep] 日志输出目录: {out_dir}", flush=True)

    tasks = _task_list(seeds, tools)
    results, elapsed = _run_tasks(tasks, args.source, out_dir, extra_env,
                                  args.timeout, jobs)
    rows = [results[(seed, tool)] for seed, tool in tasks]

    _print_table(rows, seeds, tools)

    ok = sum(1 for r in rows if r["ok"])
    summary = {
        "source": args.source,
        "close_scale": args.close_scale,
        "seeds": seeds,
        "tools": tools,
        "jobs": jobs,
        "total": total,
        "pure_physical": ok,
        "pure_physical_rate": round(ok / total, 4) if total else 0.0,
        "elapsed_sec": round(elapsed, 1),
        "rows": rows,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[sweep] 完成：纯物理 {ok}/{total} "
          f"({100*ok/total:.1f}%)  耗时 {round(elapsed, 1)}s  汇总: {summary_path}",
          flush=True)

    if args.compare:
        try:
            regressions = compare_summaries(args.compare, summary, results)
        except (OSError, ValueError, KeyError) as exc:
            print(f"[sweep][错误] 无法读取基线 {args.compare}: {exc!r}", flush=True)
            return 2
        if regressions:
            print(f"[sweep][回归] 检测到 {regressions} 项回退，退出码 1", flush=True)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
