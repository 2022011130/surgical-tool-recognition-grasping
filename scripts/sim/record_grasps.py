# -*- coding: utf-8 -*-
"""批量录制真实抓取视频（无窗口，DIRECT 模式逐帧渲染）。

每次运行都是一次完整的真实抓取流程：随机摆放 -> 感知 -> 趋近/下降 ->
闭合 -> 抬升 -> 验收。成功、失败、打滑都按实际结果保留，不做筛选。

用法：
  python scripts/sim/record_grasps.py                    # 50 段，输出到 videos/
  python scripts/sim/record_grasps.py --runs 5 --out videos_demo
  python scripts/sim/record_grasps.py --tools scalpel --every 6

录制方式：
  包装 pybullet.stepSimulation，每 N 个物理步抓一帧 TINY_RENDERER 画面，
  按 240/N fps 写入 mp4，播放速度与真实仿真一致。
"""
import argparse
import os
import re
import subprocess
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

TOOLS = ("scalpel", "hemostat", "forceps")
TAGS = ("PURE_PHYSICAL", "CONSTRAINT_RESCUE", "FAIL_SLIP",
        "FAIL_NO_LIFT", "FAIL_NO_CONTACT", "FAIL_VISION", "FAIL_IK", "FAIL_SAFETY")


def _worker():
    """子进程：跑一次完整抓取，并把每一帧写成视频。"""
    import time as _time
    _time.sleep = lambda *args, **kwargs: None   # 不按实时等待，加快批量录制

    import numpy as np
    import pybullet as p
    import cv2

    import demo_grasp as dg

    out_path = os.environ["RECORD_OUT"]
    every = max(1, int(os.environ.get("RECORD_EVERY", "6")))
    width, height = 640, 480

    # 第三人称固定机位：能同时看到机械臂、桌面和器械
    view = p.computeViewMatrix([1.02, 0.16, 1.06], [0.45, 0.50, 0.18], [0, 0, 1])
    proj = p.computeProjectionMatrixFOV(62.0, width / height, 0.05, 3.0)

    writer = {"obj": None, "frames": 0}
    orig_step = p.stepSimulation
    step_count = {"n": 0}

    def _record_step(*args, **kwargs):
        results = orig_step(*args, **kwargs)
        step_count["n"] += 1
        if step_count["n"] % every:
            return results
        try:
            _, _, rgb, _, _ = p.getCameraImage(
                width, height, view, proj, renderer=p.ER_TINY_RENDERER)
        except p.error:
            return results
        frame = np.reshape(np.asarray(rgb, dtype=np.uint8), (height, width, 4))[:, :, :3]
        if writer["obj"] is None:
            writer["obj"] = cv2.VideoWriter(
                out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                240.0 / every, (width, height))
        writer["obj"].write(np.ascontiguousarray(frame[:, :, ::-1]))   # RGB -> BGR
        writer["frames"] += 1
        return results

    p.stepSimulation = _record_step
    try:
        dg.main()
    finally:
        p.stepSimulation = orig_step
        if writer["obj"] is not None:
            writer["obj"].release()
        print(f"RECORD_RESULT frames={writer['frames']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=50, help="录制段数")
    ap.add_argument("--out", default=os.path.join(_ROOT, "videos"), help="输出文件夹")
    ap.add_argument("--every", type=int, default=6, help="每 N 个物理步抓一帧（240/N fps）")
    ap.add_argument("--tools", default="all",
                    help="all = 三件器械轮流；也可写 scalpel,forceps")
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--timeout", type=int, default=600, help="单段超时秒数")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        _worker()
        return 0

    tools = list(TOOLS) if args.tools == "all" else [
        t.strip() for t in args.tools.split(",") if t.strip() in TOOLS]
    if not tools:
        raise SystemExit("--tools 只能是 scalpel / hemostat / forceps 或 all")
    os.makedirs(args.out, exist_ok=True)

    script = os.path.abspath(__file__)
    counts = {t: 0 for t in TAGS}
    errors = 0
    for i in range(args.runs):
        tool = tools[i % len(tools)]
        tmp = os.path.join(args.out, f"_tmp_{i + 1:03d}.mp4")
        env = os.environ.copy()
        env.update({
            "AUTO_GRASP": "1",
            "DEMO_DIRECT": "1",
            "DEMO_GUI": "0",
            "TARGET_TOOL": tool,
            "GRASP_SEED": str(args.seed_base + i),
            "RECORD_OUT": tmp,
            "RECORD_EVERY": str(args.every),
        })
        try:
            proc = subprocess.run(
                [sys.executable, script, "--worker"], env=env, cwd=_ROOT,
                capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=args.timeout)
            out = (proc.stdout or "") + (proc.stderr or "")
        except subprocess.TimeoutExpired:
            out = ""
            print(f"[{i + 1}/{args.runs}] {tool}: 超时，丢弃")
            errors += 1
            if os.path.exists(tmp):
                os.remove(tmp)
            continue

        match = re.search(r"\[验收结果\] (\w+)", out)
        tag = match.group(1) if match else "ERROR"
        frames = re.search(r"RECORD_RESULT frames=(\d+)", out)
        if not frames or int(frames.group(1)) == 0:
            print(f"[{i + 1}/{args.runs}] {tool}: 无有效帧，丢弃")
            errors += 1
            if os.path.exists(tmp):
                os.remove(tmp)
            continue

        final = os.path.join(args.out, f"{i + 1:03d}_{tool}_{tag}.mp4")
        os.replace(tmp, final)
        counts[tag] = counts.get(tag, 0) + 1
        print(f"[{i + 1}/{args.runs}] {tool}: {tag}  "
              f"{int(frames.group(1))} 帧 -> {os.path.basename(final)}", flush=True)

    print("\n" + "=" * 50)
    for tag, n in counts.items():
        if n:
            print(f"  {tag:<18}{n}")
    if errors:
        print(f"  {'ERROR':<18}{errors}")
    print(f"  视频已保存到 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
