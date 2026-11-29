# -*- coding: utf-8 -*-
"""端到端验收：九态统计（纯物理成功 / 约束救回 / 七类失败根因）

每次用 AUTO_GRASP=1 启动一个独立的 demo_grasp 进程，只抓一件器械，
解析日志里的 [验收结果] 标签。失败根因细分：
  FAIL_SLIP       — 闭合成功但抬升时打滑
  FAIL_NO_LIFT    — 闭合有接触但抬升不足
  FAIL_NO_CONTACT — 闭合无接触（单侧/零接触）
  FAIL_VISION     — 视觉未识别或无有效抓取点
  FAIL_IK         — 趋近阶段 IK 无解
  FAIL_SAFETY     — 安全限幅触发
  FAIL_PHYSICAL   — 兜底物理失败（旧格式兼容）

正式验收请加 --pure-only（等价 GRASP_ALLOW_CONSTRAINT=0，禁用兜底约束），
只有 PURE_PHYSICAL 才算通过；不加则允许约束救回，但会单独计数。

用法：
  python scripts/sim/diag_e2e.py                          # 三类器械，允许兜底
  python scripts/sim/diag_e2e.py --pure-only              # 只认纯物理抓取
  python scripts/sim/diag_e2e.py --tools scalpel,forceps
  python scripts/sim/diag_e2e.py --repeat 3 --pure-only   # 每类 3 次（随机摆放）
"""
import argparse
import json
import os
import re
import subprocess
import sys

# --- 迁移后：确保项目根在 sys.path 内（直接运行 python scripts/xxx.py 时需要）
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# 验收结果：成功两态 + 失败七态细分
SUCCESS_TAGS = ("PURE_PHYSICAL", "CONSTRAINT_RESCUE")
FAIL_TAGS = (
    "FAIL_SLIP",           # 闭合成功但抬升时打滑
    "FAIL_NO_LIFT",        # 闭合有接触但抬升不足
    "FAIL_NO_CONTACT",     # 闭合无接触（单侧/零接触）
    "FAIL_VISION",         # 视觉未识别 / 无有效抓取点
    "FAIL_IK",             # 趋近 IK 无解
    "FAIL_SAFETY",         # 安全约束触发
    "FAIL_PHYSICAL",       # 兜底物理失败（旧格式兼容）
)
ALL_TAGS = SUCCESS_TAGS + FAIL_TAGS

TOOL_CN = {"scalpel": "手术刀", "hemostat": "止血钳", "forceps": "镊子"}
FAIL_CN = {
    "FAIL_PHYSICAL": "物理失败",
    "FAIL_SLIP": "打滑失败",
    "FAIL_NO_LIFT": "抬升失败",
    "FAIL_NO_CONTACT": "无接触失败",
    "FAIL_VISION": "视觉失败",
    "FAIL_IK": "IK 失败",
    "FAIL_SAFETY": "安全停机",
}


def _classify_fail(rest):
    """[验收结果] FAIL (XXX) 里的 XXX -> 细分标签（旧格式兼容）。"""
    if "安全停机" in rest:
        return "FAIL_SAFETY", rest.strip()
    if "提前中止" in rest and ("视觉未识别" in rest or "无抓取点" in rest or "未识别" in rest):
        return "FAIL_VISION", rest.strip()
    if "提前中止" in rest and "IK" in rest:
        return "FAIL_IK", rest.strip()
    return "FAIL_PHYSICAL", rest.strip()


def run_one(python, script, tool, source, allow_constraint, timeout, seed=None):
    env = os.environ.copy()
    env["GRASP_SOURCE"] = source
    env["AUTO_GRASP"] = "1"
    env["TARGET_TOOL"] = tool
    env["GRASP_ALLOW_CONSTRAINT"] = "1" if allow_constraint else "0"
    if seed is not None:
        env["GRASP_SEED"] = str(seed)
    env["PERCEPTION_DEBUG"] = "1"   # 失败时打印候选/类别/位置，便于定位识别类问题
    try:
        proc = subprocess.run([python, script], env=env, cwd=os.path.dirname(script),
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=timeout)
        out = (proc.stdout or "") + (proc.stderr or "")
    except subprocess.TimeoutExpired as e:
        out = ((e.stdout or "") if isinstance(e.stdout, str) else "") + \
              ((e.stderr or "") if isinstance(e.stderr, str) else "")
        return None, "超时", out

    # 成功标签（PURE_PHYSICAL / CONSTRAINT_RESCUE）
    for tag in SUCCESS_TAGS:
        if f"[验收结果] {tag}" in out:
            return tag, "", out

    # 新格式细分 FAIL：[验收结果] FAIL_SLIP (...) / FAIL_NO_LIFT (...) 等
    for tag in FAIL_TAGS:
        if tag == "FAIL_PHYSICAL":
            continue   # FAIL_PHYSICAL 是旧格式兜底，不走这里
        if f"[验收结果] {tag}" in out:
            return tag, "", out

    # 旧格式兼容：[验收结果] FAIL (XXX) → 细分
    m = re.search(r"\[验收结果\] FAIL\s*\((.+?)\)", out)
    if m:
        subtype, rest = _classify_fail(m.group(1))
        return subtype, rest, out

    # 兜底：demo_grasp.py 里还有一些 RuntimeError 抛 KeyboardInterrupt 但没打标签
    if "视觉未识别" in out or "未识别到任何工具" in out:
        return "FAIL_VISION", "视觉未识别", out
    return None, "未输出验收结果", out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="network", choices=["network", "perception", "geometry-rule"])
    ap.add_argument("--tools", default="scalpel,hemostat,forceps")
    ap.add_argument("--repeat", type=int, default=1, help="每类器械重复次数（重新随机摆放）")
    ap.add_argument("--pure-only", action="store_true", help="禁用兜底约束，只认纯物理成功")
    ap.add_argument("--timeout", type=int, default=120, help="单次抓取超时秒数")
    ap.add_argument("--seed-base", type=int, default=None,
                    help="固定摆放种子起点；第 i 次用 seed_base+i，便于复现单次失败")
    ap.add_argument("--json", type=str, default=None,
                    help="将结果写到指定 JSON 文件（机读，便于回归检测）")
    args = ap.parse_args()

    python = sys.executable
    _ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    script = os.path.join(_ROOT, "demo_grasp.py")
    tools = [t.strip() for t in args.tools.split(",") if t.strip() in TOOL_CN]
    if not tools:
        raise SystemExit("--tools 只能是 scalpel / hemostat / forceps 的组合")

    counts = {t: 0 for t in ALL_TAGS}
    counts[None] = 0   # 运行异常（超时/无标签等）
    rows = []
    total = len(tools) * max(1, args.repeat)
    i = 0
    for tool in tools:
        for _ in range(max(1, args.repeat)):
            i += 1
            tag, reason, out = run_one(python, script, tool, args.source,
                                       not args.pure_only, args.timeout,
                                       None if args.seed_base is None else args.seed_base + i - 1)
            if tag in counts:
                counts[tag] += 1
            else:
                counts[None] += 1
            label = tag or f"ERROR({reason})"
            rows.append((tool, label))
            print(f"[{i}/{total}] {TOOL_CN[tool]:<4} -> {label}", flush=True)
            if tag not in ("PURE_PHYSICAL", "CONSTRAINT_RESCUE"):
                # 失败时把关键阶段行带出来，否则只剩 URDF 警告，无法定位
                marks = ("[验收结果]", "下降结束", "闭合结束", "[接触]", "力闭合",
                         "提前中止", "未识别", "[错误]", "[限位]", "[调试]", "[安全]")
                keys = [ln.strip() for ln in out.splitlines() if any(m in ln for m in marks)]
                for ln in keys[-25:]:
                    print(f"      | {ln}", flush=True)

    # 汇总
    print("\n" + "=" * 50)
    for tool, label in rows:
        print(f"  {TOOL_CN[tool]:<4} {label}")
    print("-" * 50)
    print(f"  纯物理成功     {counts['PURE_PHYSICAL']}/{total}")
    print(f"  约束救回       {counts['CONSTRAINT_RESCUE']}/{total}")
    for tag in FAIL_TAGS:
        print(f"  {FAIL_CN[tag]:<10}   {counts[tag]}/{total}")
    if counts[None]:
        print(f"  运行异常       {counts[None]}/{total}")

    if args.pure_only:
        ok = counts["PURE_PHYSICAL"] == total
        print(f"\n==> 验收{'通过' if ok else '未通过'}（口径：只认纯物理抓取）")
    else:
        print("\n==> 提示：本次允许兜底约束，验收需加 --pure-only")

    # JSON 输出：机读结果便于回归检测
    if args.json:
        result = {
            "pure_only": args.pure_only,
            "total": total,
            "pass_rate": counts["PURE_PHYSICAL"] / total if total else 0.0,
            "counts": {k: counts.get(k, 0) for k in ALL_TAGS},
            "anomalies": counts[None] if counts[None] else 0,
            "rows": [{"tool": t, "label": l} for t, l in rows],
        }
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\nJSON 已写入 {args.json}")

    return 0 if counts["PURE_PHYSICAL"] + (0 if args.pure_only else counts["CONSTRAINT_RESCUE"]) == total else 1


if __name__ == "__main__":
    sys.exit(main())
