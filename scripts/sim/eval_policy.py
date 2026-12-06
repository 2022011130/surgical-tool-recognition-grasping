# -*- coding: utf-8 -*-
"""BC 策略 vs 规则原语：同场景闭环对比。

每个随机种子跑两次独立进程：
  rule  : AUTO_GRASP=1（现有规则链路）
  bc    : POLICY_SOURCE=bc + POLICY_ROLLOUT=1（学习策略闭环）
两者使用相同 GRASP_SEED / TARGET_TOOL，比较抓取成功率与抬升高度。

用法：
  python scripts/sim/eval_policy.py --policy data/policies/bc_policy.pt --seeds 10
  python scripts/sim/eval_policy.py --tools scalpel,hemostat --seeds 5 --steps 1800
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_LIFT_RE = re.compile(r"lift[=:]?\s*(-?\d+(?:\.\d+)?)\s*mm", re.IGNORECASE)


def _run(env_extra, timeout):
    env = os.environ.copy()
    env.update(env_extra)
    try:
        cp = subprocess.run(
            [sys.executable, os.path.join(_ROOT, "demo_grasp.py")],
            cwd=_ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "reason": "timeout", "out": ""}
    out = cp.stdout or ""
    if "[策略验收]" in out:
        ok = "[策略验收] SUCCESS" in out
        m = _LIFT_RE.search(out)
        return {"ok": ok, "lift": float(m.group(1)) if m else float("nan"),
                "tag": "SUCCESS" if ok else "FAIL_POLICY", "out": out}
    ok = "[验收结果] PURE_PHYSICAL" in out
    m = re.search(r"\[验收结果\]\s*([A-Za-z_]+)", out)
    tag = m.group(1) if m else "NO_RESULT"
    return {"ok": ok, "lift": float("nan"), "tag": tag, "out": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=os.path.join(_ROOT, "data", "policies", "bc_policy.pt"))
    ap.add_argument("--tools", default="scalpel,hemostat,forceps")
    ap.add_argument("--seeds", type=int, default=5, help="每个器械的随机种子数")
    ap.add_argument("--seed-base", type=int, default=100)
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--rule-only", action="store_true")
    ap.add_argument("--bc-only", action="store_true")
    ap.add_argument("--json", default=None,
                    help="把逐 seed 结果写成 JSON（供 aggregate_sweeps.py 统计）")
    args = ap.parse_args()

    if not (args.rule_only or args.bc_only) and not os.path.exists(args.policy):
        print(f"未找到策略权重：{args.policy}\n先运行 scripts/sim/train_bc.py")
        return 2

    tools = [t.strip() for t in args.tools.split(",") if t.strip()]
    rows = []
    detail = []
    for tool in tools:
        for k in range(args.seeds):
            seed = args.seed_base + k
            rule = bc = None
            if not args.bc_only:
                rule = _run({
                    "AUTO_GRASP": "1", "DEMO_DIRECT": "1", "GRASP_SEED": str(seed),
                    "TARGET_TOOL": tool, "GRASP_ALLOW_CONSTRAINT": "0",
                }, args.timeout)
            if not args.rule_only:
                bc = _run({
                    "AUTO_GRASP": "1", "DEMO_DIRECT": "1", "GRASP_SEED": str(seed),
                    "TARGET_TOOL": tool, "GRASP_ALLOW_CONSTRAINT": "0",
                    "POLICY_SOURCE": "bc", "POLICY_ROLLOUT": "1",
                    "POLICY_PATH": os.path.abspath(args.policy),
                    "POLICY_ROLLOUT_STEPS": str(args.steps),
                }, args.timeout)
            rows.append((tool, seed, rule, bc))
            for arm, res in (("rule", rule), ("bc", bc)):
                if res is None:
                    continue
                lift = res.get("lift", float("nan"))
                detail.append({
                    "tool": tool, "seed": seed, "arm": arm,
                    "ok": bool(res.get("ok")), "tag": res.get("tag", "NO_RESULT"),
                    "lift": None if math.isnan(lift) else lift,
                })
            arms = []
            if not args.bc_only:
                arms.append(f"rule={'OK' if rule and rule['ok'] else 'FAIL'}")
            if not args.rule_only:
                arms.append(f"bc={'OK' if bc and bc['ok'] else 'FAIL'}")
            print(f"[{tool} seed={seed}] " + " ".join(arms), flush=True)

    n = len(rows)
    rule_ok = sum(1 for _, _, r, _ in rows if r and r["ok"])
    bc_ok = sum(1 for _, _, _, b in rows if b and b["ok"])
    lifts = [b["lift"] for _, _, _, b in rows
             if b and b.get("ok") and b.get("lift") == b.get("lift")]
    print("\n" + "=" * 60)
    if not args.bc_only:
        print(f"规则原语成功率: {rule_ok}/{n} ({100.0 * rule_ok / max(1, n):.0f}%)")
    if not args.rule_only:
        print(f"BC 策略成功率 : {bc_ok}/{n} ({100.0 * bc_ok / max(1, n):.0f}%)")
        if lifts:
            print(f"BC 平均抬升   : {sum(lifts) / len(lifts):.0f}mm（仅统计成功幕）")
    print("=" * 60)
    if args.json:
        payload = {
            "policy": os.path.abspath(args.policy),
            "tools": tools,
            "seeds": [args.seed_base + k for k in range(args.seeds)],
            "rows": detail,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[json] 逐 seed 结果已写入 {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
