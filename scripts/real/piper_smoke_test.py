#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PiperDriver 硬件冒烟测试：读状态 -> J6 +1° 再回 -> 打印结果。

只动 J6 一度，用来验证 core/piper_driver.py 的封装是否正常。
用法: python scripts\\real\\piper_smoke_test.py [--yes]
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core.piper_driver import PiperDriver, PiperError


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    try:
        with PiperDriver() as arm:
            before = arm.read(0.4)
            print("=== 执行前 ===")
            print(before)
            if any(v is None for v in before.joints):
                print(f"[失败] 关节反馈不完整 {before.joints}（检查 CAN 接线/上电）")
                return 6

            # 能动 J6 的前提：CAN 控制模式 + 已清急停 + 六轴使能
            if before.ctrl_mode != 1:
                print(f"[失败] 不在 CAN 控制模式（当前 {before.ctrl_mode}），"
                      "请先在上位机切换控制模式")
                return 6
            if before.arm_status != 0:
                print("[驱动] 清急停锁存 ...")
                arm.clear_estop()
                time.sleep(0.2)
            before = arm.enable()
            if any(f != 1 for f in before.enable_flags()):
                print(f"[失败] 使能未完成: flags={before.enable_flags()}")
                return 6

            if not args.yes:
                print("\n[确认] 即将让 J6 转 +1° 再回原位。物理急停：关 24V 电源。")
                for left in range(3, 0, -1):
                    print(f"  {left} 秒后开始（Ctrl+C 取消）...", end="\r", flush=True)
                    time.sleep(1)
                print(" " * 40, end="\r")

            print("[驱动] J6 +1° ...")
            arm.move_joint(5, 1.0, speed=2.0, hold=0.5)
            mid = arm.read(0.3)
            j6 = "None" if mid.joints[5] is None else f"{mid.joints[5]:.3f}"
            print(f"  到位 J6={j6}°")

            print("[驱动] J6 -1° ...")
            arm.move_joint(5, -1.0, speed=2.0, hold=0.6)
            after = arm.read(0.4)
            if any(v is None for v in after.joints):
                print(f"[失败] 执行后关节反馈不完整 {after.joints}，无法核对")
                return 6

            print("\n=== 执行后 ===")
            print(after)
            drift = max(abs(a - b) for a, b in zip(after.joints, before.joints))
            print(f"\n最大关节偏差 {drift:.3f}°")
            print("[结果] 驱动层冒烟测试" + ("通过" if drift <= 0.3 else "偏差偏大，需检查"))
            return 0 if drift <= 0.3 else 8
    except PiperError as exc:
        print(f"[失败] {exc}")
        return 7
    except KeyboardInterrupt:
        print("\n[急停] 用户中断")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
