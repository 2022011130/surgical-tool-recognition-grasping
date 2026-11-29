#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PiPER 使能 / 失能 / 急停。

本脚本只发三条配置类指令，不发送任何运动目标：
  enable  : 0x471 [FF, 02]   电机使能（机械臂锁死在当前姿态，不动）
  disable : 0x471 [FF, 01]   电机失能（机械臂会失去支撑、靠自重下垂）
  estop   : 0x150 [01, ...]  快速急停

用法:
    python scripts\\real\\piper_enable.py --action enable
    python scripts\\real\\piper_enable.py --action enable --yes      # 跳过 5 秒确认
    python scripts\\real\\piper_enable.py --action disable
    python scripts\\real\\piper_enable.py --action estop

急停也可以直接在上位机点红色按钮，或断 24V 电源。
"""

import argparse
import os
import sys
import time

import can

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core import piper_can

CAN_ENABLE = 0x471
CAN_MOTION_CTRL_1 = 0x150
CAN_CTRL_MODE = 1
ARM_STATUS_NORMAL = 0

ACTIONS = {
    "enable": ([CAN_ENABLE, [0xFF, 0x02, 0, 0, 0, 0, 0, 0]], "使能"),
    "disable": ([CAN_ENABLE, [0xFF, 0x01, 0, 0, 0, 0, 0, 0]], "失能"),
    "estop": ([CAN_MOTION_CTRL_1, [0x01, 0, 0, 0, 0, 0, 0, 0]], "急停"),
}


def send_repeat(bus, payload, times=3, gap=0.05):
    can_id, data = payload
    for _ in range(times):
        bus.send(can.Message(arbitration_id=can_id, data=data, is_extended_id=False))
        time.sleep(gap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=sorted(ACTIONS), default="enable")
    ap.add_argument("--channel", default="0")
    ap.add_argument("--yes", action="store_true", help="跳过 5 秒确认倒计时")
    ap.add_argument("--hold", type=float, default=3.0, help="使能后观察多久（秒）")
    args = ap.parse_args()

    channel = int(args.channel) if args.channel.isdigit() else args.channel
    payload, name = ACTIONS[args.action]

    try:
        bus = piper_can.open_bus(channel)
    except Exception as exc:
        print(f"[CAN] 打开失败 {type(exc).__name__}: {exc}")
        print("      若为 access denied，说明上位机仍占用 USB-CAN。")
        return 1

    try:
        before = piper_can.read_state(bus, 0.4)
        if args.action == "enable":
            # 使能前必须通信正常、处于 CAN 控制模式且无异常状态
            if before.ctrl_mode is None:
                print("[CAN] 收不到状态反馈，终止")
                return 2
            print("=== 执行前 ===")
            print(before)
            if before.ctrl_mode != CAN_CTRL_MODE:
                print(f"[中止] 控制模式为 {piper_can.CTRL_MODE.get(before.ctrl_mode)}，"
                      f"不是 CAN 控制模式，使能前需先切到 CAN 控制。")
                return 3
            if before.arm_status != ARM_STATUS_NORMAL:
                print(f"[中止] 机械臂状态异常: "
                      f"{piper_can.ARM_STATUS.get(before.arm_status, before.arm_status)}")
                return 4
        else:
            # 急停/失能不被异常状态或无反馈拦住：状态越异常越要能发出去
            if before.ctrl_mode is not None:
                print("=== 执行前 ===")
                try:
                    print(before)
                except Exception as exc:
                    print(f"  （状态回显失败: {exc}）")
            else:
                print("[CAN] 未收到状态反馈；急停/失能指令仍会直接发送")

        if args.action == "enable" and not args.yes:
            print(f"\n[确认] 即将发送【{name}】指令。")
            print("  机械臂会立刻锁死在当前姿态并输出保持力矩，不会主动运动。")
            print("  请确认：四周无障碍、已松手、随时可断 24V 电源。")
            for left in range(5, 0, -1):
                print(f"  {left} 秒后执行（Ctrl+C 取消）...", end="\r", flush=True)
                time.sleep(1)
            print(" " * 40, end="\r")

        print(f"[CAN] 发送【{name}】...")
        send_repeat(bus, payload)

        if args.action != "enable":
            time.sleep(0.5)
            after = piper_can.read_state(bus, 0.4)
            print(f"\n=== 执行后（{name}）===")
            try:
                print(after)
            except Exception as exc:
                print(f"  （状态回显失败: {exc}）")
            return 0

        # 使能：观察 hold 秒，检查姿态是否漂移
        print(f"[CAN] 已发送，观察 {args.hold:.0f}s ...")
        state = piper_can.PiperState()
        t0 = time.time()
        while time.time() - t0 < args.hold:
            piper_can.pump(bus, state, 1.0)
            drift = [abs(a - b) for a, b in zip(state.joints, before.joints)
                     if a is not None and b is not None]
            flags = state.enable_flags()
            print(f"  t={time.time() - t0:4.1f}s  使能位={flags}  "
                  f"最大关节漂移={max(drift) if drift else float('nan'):.4f}°")

        print("\n=== 执行后 ===")
        print(state)
        drift = [abs(a - b) for a, b in zip(state.joints, before.joints)
                 if a is not None and b is not None]
        max_drift = max(drift) if drift else 0.0
        print(f"\n关节最大漂移 {max_drift:.3f}°")
        if all(f == 1 for f in state.enable_flags()):
            print("[结果] 6 个关节全部使能，姿态已锁定。")
        elif any(f == 1 for f in state.enable_flags()):
            print("[结果] 只有部分关节使能，请检查 err 与驱动器状态。")
        else:
            print("[结果] 使能位仍未置 1，使能失败。")
        print("退出后机械臂保持当前状态。需要释放请运行: "
              "python scripts\\real\\piper_enable.py --action disable")
        return 0
    except KeyboardInterrupt:
        print("\n[CAN] 用户中断（未发送任何额外指令）")
        return 0
    finally:
        bus.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
