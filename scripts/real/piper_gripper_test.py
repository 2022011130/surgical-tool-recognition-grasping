#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PiPER 夹爪回零 + 开合测试。

流程：闭合到 0 -> 设零点(0xAE) -> 开到指定行程 -> 再闭合 -> 汇总误差。

安全设计：
  * 行程以 20 mm/s 匀速插值，100 Hz 连续下发
  * 扭矩固定 1.0 N·m（1000），不做大扭矩夹紧
  * 全程硬超时，Ctrl+C 立即发夹爪失能
  * 前提：夹爪两指之间必须为空

用法:
    python scripts\\real\\piper_gripper_test.py                  # 回零 + 开到 50mm 再闭合
    python scripts\\real\\piper_gripper_test.py --open 80
    python scripts\\real\\piper_gripper_test.py --no-zero        # 只做开合，不重设零点
    python scripts\\real\\piper_gripper_test.py --dry-run
"""

import argparse
import os
import struct
import sys
import time

import can

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core import piper_can

CAN_GRIPPER_CTRL = 0x159
CMD_HZ = 100
SPEED_MM_S = 20.0
EFFORT_NM = 1.0
SET_ZERO = 0xAE


def _msg(can_id, data):
    return can.Message(arbitration_id=can_id, data=data, is_extended_id=False)


def send_gripper(bus, angle_mm, enable=True, set_zero=False, effort=EFFORT_NM):
    data = struct.pack(">iHBB",
                       int(round(angle_mm * 1000)),
                       int(round(effort * 1000)),
                       0x01 if enable else 0x00,
                       SET_ZERO if set_zero else 0x00)
    bus.send(_msg(CAN_GRIPPER_CTRL, data))


def ramp(bus, start_mm, goal_mm, deadline, label):
    """匀速插值到目标行程，返回最后读数。"""
    dt = 1.0 / CMD_HZ
    steps = max(1, int(abs(goal_mm - start_mm) / (SPEED_MM_S * dt)))
    state = piper_can.PiperState()
    for k in range(steps + 1):
        if time.time() > deadline:
            raise TimeoutError(f"{label} 超时")
        cmd = start_mm + (goal_mm - start_mm) * k / steps
        send_gripper(bus, cmd)
        piper_can.pump(bus, state, dt)
    return state


def hold(bus, angle_mm, seconds, deadline):
    end = time.time() + seconds
    state = piper_can.PiperState()
    while time.time() < end and time.time() < deadline:
        send_gripper(bus, angle_mm)
        piper_can.pump(bus, state, 1.0 / CMD_HZ)
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--open", type=float, default=50.0, help="测试开度（mm）")
    ap.add_argument("--no-zero", action="store_true", help="跳过设零点")
    ap.add_argument("--channel", default="0")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--assume-empty", action="store_true",
                    help="确认两指之间为空（无交互确认时必填，--yes 不能替代）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    channel = int(args.channel) if args.channel.isdigit() else args.channel
    try:
        bus = piper_can.open_bus(channel)
    except Exception as exc:
        print(f"[CAN] 打开失败 {type(exc).__name__}: {exc}")
        return 1

    try:
        before = piper_can.read_state(bus, 0.4)
        if before.ctrl_mode is None:
            print("[CAN] 收不到状态反馈")
            return 2
        print("=== 执行前 ===")
        print(before)
        mm0 = before.gripper_mm
        print(f"  夹爪读数 {'None' if mm0 is None else f'{mm0:.2f}'}mm  "
              f"状态位 0x{(before.gripper_status or 0):02X}"
              f"  [{before.gripper_flags()}]")
        if mm0 is None:
            print("[中止] 读不到夹爪开度反馈（0x2A8），检查夹爪接线后再试")
            return 2

        print("\n=== 计划 ===")
        print(f"  1) 闭合到 0mm（扭矩 {EFFORT_NM}N·m）")
        if not args.no_zero:
            print("  2) 把当前位置设为夹爪零点 (0xAE)")
        print(f"  3) 以 {SPEED_MM_S:.0f}mm/s 开到 {args.open:.0f}mm")
        print("  4) 再闭合回 0mm")
        if args.dry_run:
            print("\n[dry-run] 未发送任何指令")
            return 0

        # 空载确认：--yes 只跳过倒计时，不能代替"两指之间是空的"
        if not args.assume_empty:
            ans = input("[确认] 夹爪两指之间必须是空的（本测试会开满再闭死）。"
                        "已确认空载？(yes/no): ").strip().lower()
            if ans not in ("y", "yes", "是", "确认"):
                print("[取消] 未发送任何指令")
                return 0

        if not args.yes:
            print("\n[确认] 物理急停：关 24V 电源。")
            for left in range(5, 0, -1):
                print(f"  {left} 秒后开始（Ctrl+C 取消）...", end="\r", flush=True)
                time.sleep(1)
            print(" " * 40, end="\r")

        deadline = time.time() + 60
        print("[夹爪] 闭合 ...")
        state = ramp(bus, mm0, 0.0, deadline, "闭合")
        state = hold(bus, 0.0, 0.8, deadline)
        closed = state.gripper_mm
        if closed is None:
            print("[中止] 闭合后读不到开度反馈")
            return 2
        print(f"  闭合读数 {closed:.2f}mm")

        if not args.no_zero:
            print("[夹爪] 设置零点 ...")
            for _ in range(5):
                send_gripper(bus, 0.0, set_zero=True)
                time.sleep(0.02)
            time.sleep(0.3)
            piper_can.pump(bus, state, 0.4)
            mm_z = state.gripper_mm
            print(f"  设零后读数 {'None' if mm_z is None else f'{mm_z:.2f}'}mm  "
                  f"状态位 0x{(state.gripper_status or 0):02X}"
                  f"  [{state.gripper_flags()}]")
            if state.gripper_status is not None and not (state.gripper_status >> 7 & 1):
                print("  [警告] 回零状态位(bit7)仍未置 1")

        print(f"[夹爪] 开到 {args.open:.0f}mm ...")
        state = ramp(bus, 0.0, args.open, deadline, "打开")
        state = hold(bus, args.open, 0.8, deadline)
        opened = state.gripper_mm
        if opened is None:
            print("[中止] 打开后读不到开度反馈")
            return 2
        print(f"  打开读数 {opened:.2f}mm  误差 {opened - args.open:+.2f}mm")

        print("[夹爪] 闭合回 0 ...")
        state = ramp(bus, args.open, 0.0, deadline, "再闭合")
        state = hold(bus, 0.0, 0.8, deadline)
        closed2 = state.gripper_mm
        if closed2 is None:
            print("[中止] 再闭合后读不到开度反馈")
            return 2
        print(f"  再闭合读数 {closed2:.2f}mm")

        print("\n=== 执行后 ===")
        print(state)
        print(f"\n[结果] 行程 {closed2:.2f} -> {opened:.2f} -> {closed2:.2f} mm")
        if abs(opened - args.open) <= 2.0:
            print("[结果] 夹爪行程控制正常")
        else:
            print("[结果] 开度偏差偏大，检查夹爪型号或是否被阻挡")
        return 0
    except KeyboardInterrupt:
        print("\n[停止] 用户中断，已停止下发夹爪目标（固件保持最后目标开度）")
        return 130
    except (RuntimeError, TimeoutError) as exc:
        print(f"\n[停止] {exc}；已停止下发，夹爪保持最后目标开度")
        return 7
    finally:
        bus.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
