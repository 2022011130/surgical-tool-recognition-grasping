#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PiPER 状态只读监视 —— 解析 0x2A1~0x2A8，绝不发送任何数据。

用法:
    python scripts\\real\\piper_read_state.py               # 监听 5 秒，每 0.5 秒刷新
    python scripts\\real\\piper_read_state.py --seconds 20 --period 1

退出: Ctrl+C（只读，退出不影响机械臂）。
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core import piper_can


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--period", type=float, default=0.5)
    ap.add_argument("--channel", default="0")
    args = ap.parse_args()

    channel = int(args.channel) if args.channel.isdigit() else args.channel
    try:
        bus = piper_can.open_bus(channel)
    except Exception as exc:
        print(f"[CAN] 打开失败 {type(exc).__name__}: {exc}")
        print("      若为 access denied，说明上位机仍占用 USB-CAN。")
        return 1

    print(f"[CAN] 已连接 channel={channel}，只读监听 {args.seconds:.0f}s（Ctrl+C 退出）")
    state = piper_can.PiperState()
    t0 = time.time()
    last_frames = 0
    try:
        while time.time() - t0 < args.seconds:
            piper_can.pump(bus, state, args.period)
            now = time.time()
            if state.frames == last_frames:
                print(f"[{now - t0:5.2f}s] 未收到新帧")
            else:
                print(f"[{now - t0:5.2f}s] frames={state.frames}")
                print(state)
            last_frames = state.frames
    except KeyboardInterrupt:
        print("\n[CAN] 用户中断")
    finally:
        bus.shutdown()

    print("\n===== 最终快照 =====")
    if state.frames == 0:
        print("未收到任何反馈帧")
        return 2
    print(state)
    print(f"本次共解析 {state.frames} 帧")
    print("\n换算到 PyBullet URDF(q) = 物理角 + DH offset：")
    offs = [0.0, -172.22, -102.78, 0.0, 0.0, 0.0]
    for i, (deg, off) in enumerate(zip(state.joints, offs)):
        if deg is None:
            continue
        print(f"  J{i + 1}: 物理 {deg:9.3f}°  ->  URDF q {deg + off:9.3f}°")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
