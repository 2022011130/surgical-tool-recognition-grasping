# -*- coding: utf-8 -*-
"""语言命令 → 抓取 → 放置 的仿真端到端验收（纯离线，不接触真机）。

分两步：
1) 指令解析（进程内，core.vla.parse_command）：确认"抓 X"与"放下"分别解析为
   grasp(target)/place；解析错误直接计入失败，不进入执行。
2) 执行验收：起 demo_grasp.py 子进程，AUTO_GRASP=1 + SIM_PLACE=1，抓取成功后
   继续搬运到放置区并松开。解析 stdout 的 ``[验收结果]`` 与 ``[放置结果]``。

放置判据（core.grasp_pipeline._sim_place）：
- 落点与放置区中心 xy 误差 ≤ SIM_PLACE_RADIUS（默认 55mm）
- 器械中心 z 落在桌面~桌面上方一个器械厚度内（跌出桌面判 FAIL_PLACE_DROP）
- 已脱离夹爪、静止（线速度 ≤30mm/s、角速度 ≤0.3rad/s）
- 放置区/搬运途中与其它器械无接触（判 FAIL_PLACE_COLLISION）

注意：这是仿真验收，结果不能当作真机成功率。
"""
from __future__ import annotations

import argparse
import json
import math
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
# 直接以脚本路径运行时 sys.path[0] 是 scripts/sim，必须补项目根目录才能 import core
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TOOLS = ("scalpel", "hemostat", "forceps")

GRASP_RE = re.compile(r"\[验收结果\]\s+(\S+)")
PLACE_RE = re.compile(r"\[放置结果\]\s+(\S+)")
GRASP_OK = "PURE_PHYSICAL"
PLACE_OK = "PASS_PLACE"
CN_NAME = {"scalpel": "手术刀", "hemostat": "止血钳", "forceps": "镊子",
           "scissors": "手术剪"}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """二项分布 Wilson 95% 置信区间。"""
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def _rate(rows: list[dict], key: str) -> dict:
    ok = sum(1 for r in rows if r[key])
    return {"ok": ok, "n": len(rows), "rate": round(ok / max(1, len(rows)), 4),
            "wilson95": wilson(ok, len(rows))}


def parse_seeds(spec: str) -> list[int]:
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
    return re.split(r"[（(\s]", raw.strip())[0]


def check_commands(tool: str) -> dict:
    """离线检查两条语言指令的解析结果（不依赖模型/网络）。"""
    try:
        from core import vla
    except Exception as exc:  # 依赖异常要显式记录，不能静默算通过
        return {"ok": False, "error": repr(exc), "grasp": None, "place": None}
    gtxt = f"抓取{CN_NAME.get(tool, tool)}"
    ptxt = f"放下{CN_NAME.get(tool, tool)}"
    g = vla.parse_command(gtxt)
    pl = vla.parse_command(ptxt)
    ok = (g.get("action") == "grasp" and g.get("target") == tool
          and pl.get("action") == "place")
    return {"ok": ok, "grasp": g, "place": pl,
            "grasp_text": gtxt, "place_text": ptxt}


def run_one(seed: int, tool: str, source: str, out_dir: Path,
            extra_env: dict, timeout: int) -> dict:
    env = os.environ.copy()
    env.update({
        "AUTO_GRASP": "1",
        "GRASP_SEED": str(seed),
        "TARGET_TOOL": tool,
        "GRASP_SOURCE": source,
        "GRASP_ALLOW_CONSTRAINT": "0",
        "SIM_PLACE": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
    })
    env.update(extra_env)
    log_path = out_dir / f"s{seed:02d}_{tool}.log"
    t0 = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, str(DEMO)], cwd=str(ROOT), env=env,
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout)
        text = proc.stdout + (("\n----- STDERR -----\n" + proc.stderr)
                              if proc.stderr else "")
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        text = (exc.stdout or "") + "\n----- STDERR -----\n" + (exc.stderr or "")
        text += f"\n[TIMEOUT] 超过 {timeout}s 未退出，已强杀\n"
        timed_out = True
    log_path.write_text(text, encoding="utf-8")

    gtags = [_clean_tag(t) for t in GRASP_RE.findall(text)]
    ptags = [_clean_tag(t) for t in PLACE_RE.findall(text)]
    grasp_tag = gtags[-1] if gtags else ("TIMEOUT" if timed_out else "NO_RESULT")
    place_tag = ptags[-1] if ptags else "NO_PLACE"
    return {
        "seed": seed,
        "tool": tool,
        "grasp_tag": grasp_tag,
        "place_tag": place_tag,
        "grasp_ok": grasp_tag == GRASP_OK,
        "place_ok": grasp_tag == GRASP_OK and place_tag == PLACE_OK,
        "secs": round(time.time() - t0, 1),
        "log": str(log_path),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="语言→抓取→放置 仿真端到端验收")
    ap.add_argument("--seeds", default="0-9", help="如 0-9 或 0,2,4")
    ap.add_argument("--tools", default=",".join(TOOLS))
    ap.add_argument("--source", default="perception",
                    choices=["perception", "network", "geometry-rule"])
    ap.add_argument("--timeout", type=int, default=360)
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--camera-config", default=None)
    args = ap.parse_args()

    seeds = parse_seeds(args.seeds)
    tools = [t.strip() for t in args.tools.split(",") if t.strip()]
    jobs = args.jobs if args.jobs > 0 else min(4, os.cpu_count() or 1)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else (ROOT / "logs" / f"e2e_lp_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    cmds = {tool: check_commands(tool) for tool in tools}
    parse_all_ok = all(c["ok"] for c in cmds.values())

    if args.camera_config:
        cam_path = Path(args.camera_config).resolve()
        if not cam_path.exists():
            print(f"[e2e][错误] 相机配置不存在: {cam_path}", flush=True)
            return 2
    else:
        cam_path = (out_dir / "_sim_camera.json").resolve()
        cam_path.write_text("{}", encoding="utf-8")
    extra_env = {"CAMERA_CONFIG": str(cam_path)}

    tasks = [(seed, tool) for seed in seeds for tool in tools]
    total = len(tasks)
    print(f"[e2e] python={sys.executable}", flush=True)
    print(f"[e2e] 指令解析 {'全部通过' if parse_all_ok else '有失败'}："
          + json.dumps({k: v["ok"] for k, v in cmds.items()}, ensure_ascii=False),
          flush=True)
    for tool, c in cmds.items():
        if not c["ok"]:
            print(f"[e2e][解析失败] {tool}: {c.get('grasp')} / {c.get('place')}",
                  flush=True)
    print(f"[e2e] source={args.source} seeds={seeds} tools={tools} total={total} "
          f"jobs={jobs}", flush=True)

    t0 = time.time()
    results: dict = {}
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        pending = {ex.submit(run_one, s, t, args.source, out_dir, extra_env,
                             args.timeout): (s, t) for s, t in tasks}
        done = 0
        for fut in as_completed(pending):
            s, t = pending[fut]
            done += 1
            try:
                r = fut.result()
            except Exception as exc:
                r = {"seed": s, "tool": t, "grasp_tag": "ERROR", "place_tag": "ERROR",
                     "grasp_ok": False, "place_ok": False, "secs": 0.0,
                     "log": "", "error": repr(exc)}
            results[(s, t)] = r
            print(f"[{done}/{total}] seed={s:<3} tool={t:<9} grasp={r['grasp_tag']:<18} "
                  f"place={r['place_tag']:<22} {r['secs']}s", flush=True)

    rows = [results[(s, t)] for s, t in tasks]
    g_ok = sum(1 for r in rows if r["grasp_ok"])
    p_ok = sum(1 for r in rows if r["place_ok"])
    print("\n===== 汇总 =====")
    print(f"指令解析：{'PASS' if parse_all_ok else 'FAIL'}")
    for tool in tools:
        tr = [r for r in rows if r["tool"] == tool]
        tg = sum(1 for r in tr if r["grasp_ok"])
        tp = sum(1 for r in tr if r["place_ok"])
        print(f"  {tool:<9} 抓取 {tg}/{len(tr)}  抓取+放置 {tp}/{len(tr)}")
    print(f"总计：抓取 {g_ok}/{total}  抓取+放置 {p_ok}/{total}")
    gfail = Counter(r["grasp_tag"] for r in rows if not r["grasp_ok"])
    pfail = Counter(r["place_tag"] for r in rows
                    if r["grasp_ok"] and not r["place_ok"])
    if gfail:
        print("抓取失败分类：" + ", ".join(f"{k}={v}" for k, v in gfail.most_common()))
    if pfail:
        print("放置失败分类：" + ", ".join(f"{k}={v}" for k, v in pfail.most_common()))

    per_tool = {tool: {"grasp": _rate([r for r in rows if r["tool"] == tool], "grasp_ok"),
                       "place": _rate([r for r in rows if r["tool"] == tool], "place_ok")}
                for tool in tools}
    summary = {
        "kind": "sim_language_grasp_place",
        "note": "仿真验收，不能当作真机成功率；放置判据见 core.grasp_pipeline._sim_place",
        "source": args.source,
        "seeds": seeds,
        "tools": tools,
        "commands": cmds,
        "parse_all_ok": parse_all_ok,
        "grasp_ok": g_ok,
        "place_ok": p_ok,
        "total": total,
        "grasp_wilson95": wilson(g_ok, total),
        "place_wilson95": wilson(p_ok, total),
        "per_tool": per_tool,
        "grasp_fail_hist": dict(gfail),
        "place_fail_hist": dict(pfail),
        "elapsed_sec": round(time.time() - t0, 1),
        "rows": rows,
    }
    for tool, v in per_tool.items():
        print(f"  {tool}: 抓取 {v['grasp']['ok']}/{v['grasp']['n']} "
              f"Wilson95={v['grasp']['wilson95']}；抓取+放置 "
              f"{v['place']['ok']}/{v['place']['n']} Wilson95={v['place']['wilson95']}")
    print(f"  总体 Wilson95：抓取 {summary['grasp_wilson95']}，"
          f"抓取+放置 {summary['place_wilson95']}")
    path = out_dir / "summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[e2e] 汇总已写入 {path}", flush=True)
    return 0 if (parse_all_ok and p_ok == total) else 1


if __name__ == "__main__":
    sys.exit(main())
