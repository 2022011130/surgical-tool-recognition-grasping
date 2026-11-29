# -*- coding: utf-8 -*-
"""批量采集仿真演示（示教数据）。

实现方式：每次用一个独立 demo_grasp 进程（AUTO_GRASP=1 + DEMO_RECORD=1），
抓成功的一幕自动落盘为 data/demos/ep_*.npz。无需真机与相机。

用法：
  python scripts/sim/collect_demos.py                     # 默认 20 幕，三类轮换
  python scripts/sim/collect_demos.py --episodes 50
  python scripts/sim/collect_demos.py --tools hemostat --episodes 10
  python scripts/sim/collect_demos.py --out data/demos_grasp
"""
import argparse
import os
import subprocess
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def run_one(seed, tool, out_dir, timeout=240):
    env = os.environ.copy()
    env.update({
        "AUTO_GRASP": "1",
        "DEMO_DIRECT": "1",
        "DEMO_RECORD": "1",
        "DEMO_RECORD_DIR": out_dir,
        "GRASP_SEED": str(seed),
        "TARGET_TOOL": tool,
        "GRASP_ALLOW_CONSTRAINT": "0",
    })
    try:
        cp = subprocess.run(
            [sys.executable, os.path.join(_ROOT, "demo_grasp.py")],
            cwd=_ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, "timeout"
    out = cp.stdout or ""
    saved = out.count("[示教] 已保存")
    success = "[验收结果] PURE_PHYSICAL" in out or "[验收结果] CONSTRAINT_RESCUE" in out
    return (success and saved > 0), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20, help="尝试采集的幕数（失败会跳过）")
    ap.add_argument("--tools", default="scalpel,hemostat,forceps",
                    help="逗号分隔的目标器械，按顺序轮换")
    ap.add_argument("--seed-base", type=int, default=0, help="第 i 幕使用 seed-base+i")
    ap.add_argument("--out", default=os.path.join(_ROOT, "data", "demos"))
    ap.add_argument("--timeout", type=int, default=240, help="单个进程超时秒数")
    args = ap.parse_args()

    tools = [t.strip() for t in args.tools.split(",") if t.strip()]
    if not tools:
        print("--tools 不能为空")
        return 2
    os.makedirs(args.out, exist_ok=True)

    ok_n = 0
    for i in range(args.episodes):
        tool = tools[i % len(tools)]
        seed = args.seed_base + i
        ok, out = run_one(seed, tool, args.out, timeout=args.timeout)
        if ok:
            ok_n += 1
        tail = "\n".join(out.strip().splitlines()[-3:]) if out else ""
        print(f"[{i + 1}/{args.episodes}] tool={tool} seed={seed} "
              f"{'OK' if ok else 'SKIP'}\n{tail}", flush=True)

    files = [f for f in os.listdir(args.out) if f.endswith(".npz")]
    print(f"\n完成：成功 {ok_n}/{args.episodes} 幕，目录 {args.out} 现有 {len(files)} 个演示文件")
    return 0 if ok_n else 1


if __name__ == "__main__":
    sys.exit(main())
