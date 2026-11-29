#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PiPER CAN 只读监视器 —— 只接收，绝不发送。

打开 candleLight USB-CAN（1 Mbps），打印收到的每一帧原始数据，
结束时给出按 ID 汇总的统计。脚本内不存在任何 send/transmit 调用。

用法:
    python scripts\\real\\piper_can_monitor.py                 # 监听 10 秒
    python scripts\\real\\piper_can_monitor.py --seconds 30
    python scripts\\real\\piper_can_monitor.py --raw-only       # 只打汇总，不逐帧刷屏

退出: Ctrl+C 随时退出（只读，退出不影响机械臂）。
"""

import argparse
import time

import can

BITRATE = 1_000_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=10.0, help="监听时长（秒）")
    ap.add_argument("--channel", default="0", help="candle 设备序号或序列号")
    ap.add_argument("--raw-only", action="store_true", help="不逐帧打印，只输出汇总")
    ap.add_argument("--max-print", type=int, default=80, help="逐帧打印上限，避免刷屏")
    args = ap.parse_args()

    channel = args.channel
    if channel.isdigit():
        channel = int(channel)

    print(f"[CAN] 打开 candle 设备 channel={channel} bitrate={BITRATE} ...")
    try:
        bus = can.Bus(interface="candle", channel=channel, bitrate=BITRATE)
    except Exception as exc:
        print(f"[CAN] 打开失败: {type(exc).__name__}: {exc}")
        print("      若提示 access denied，说明上位机仍占用 USB-CAN，请先断开并关闭上位机。")
        return 1

    seen = {}          # arb_id -> [count, 最后一帧数据, 首次时间, 最后时间]
    t0 = time.time()
    printed = 0
    print(f"[CAN] 已打开，开始只读监听 {args.seconds:.0f}s（Ctrl+C 停止）...")
    try:
        while time.time() - t0 < args.seconds:
            msg = bus.recv(timeout=0.5)
            if msg is None:
                continue
            now = time.time() - t0
            rec = seen.get(msg.arbitration_id)
            if rec is None:
                seen[msg.arbitration_id] = [1, bytes(msg.data), now, now]
            else:
                rec[0] += 1
                rec[1] = bytes(msg.data)
                rec[3] = now
            if not args.raw_only and printed < args.max_print:
                hexs = " ".join(f"{b:02X}" for b in msg.data)
                print(f"  t={now:7.3f}  ID=0x{msg.arbitration_id:03X}  DLC={msg.dlc}  {hexs}")
                printed += 1
    except KeyboardInterrupt:
        print("\n[CAN] 用户中断")
    finally:
        bus.shutdown()

    total = sum(v[0] for v in seen.values())
    print(f"\n[CAN] 合计 {total} 帧 / {len(seen)} 个 ID，用时 {time.time() - t0:.1f}s")
    if not seen:
        print("[CAN] 没有收到任何帧：机械臂可能处于待机（未使能）而不广播反馈。")
        return 2
    print("  ID      帧数   频率(Hz)  最后一帧数据")
    for arb in sorted(seen):
        cnt, data, first, last = seen[arb]
        span = max(last - first, 1e-6)
        rate = (cnt - 1) / span if cnt > 1 else 0.0
        hexs = " ".join(f"{b:02X}" for b in data)
        print(f"  0x{arb:03X}  {cnt:6d}  {rate:8.1f}  {hexs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
