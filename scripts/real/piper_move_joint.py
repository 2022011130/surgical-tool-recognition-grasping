#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PiPER 单关节微动（默认 J6 +2° 再回到原位）。

本脚本是 PiperDriver 的薄封装：速度上限、梯形插值、物理限位校验、跟随误差
超限、CAN 反馈中断、同总线双臂跳变检测、停止轮询都由驱动层统一负责，
脚本本身不再自己拼 CAN 帧。流程同样遵循：检查控制模式 → 清急停（若锁存）
→ 使能 → 校验 → 分步运动。

安全设计（由驱动层保证）：
  * speed 是峰值关节速度上限（默认 3°/s，硬上限 5°/s），任意时刻不超
  * 目标点先按手册物理限位校验（±3° 零点容差）
  * 全程硬超时；反馈中断/跟随误差超限立即停止下发（固件保持最后目标）
  * 其他关节锁定在执行前的读数，不参与运动
  * Ctrl+C 只停止下发，不发送 0x150（避免六轴失能下坠）；要卸力请关 24V

用法:
    python scripts\\real\\piper_move_joint.py                       # J6 +2° 再回原位
    python scripts\\real\\piper_move_joint.py --joint 6 --delta 2
    python scripts\\real\\piper_move_joint.py --delta 2 --dry-run   # 只打印计划不发
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core import piper_can
from core.piper_driver import PiperDriver, PiperError

MAX_SPEED = 5.0      # °/s 硬上限（与驱动层一致，仅用于参数提示）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint", type=int, default=6, help="关节号 1~6")
    ap.add_argument("--delta", type=float, default=2.0, help="移动角度（度），正负均可")
    ap.add_argument("--zero", action="store_true", help="六轴一起回零（忽略 --joint/--delta）")
    ap.add_argument("--speed", type=float, default=3.0, help=f"峰值速度 °/s（上限 {MAX_SPEED}）")
    ap.add_argument("--channel", default="0")
    ap.add_argument("--yes", action="store_true", help="跳过确认倒计时")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不发送任何指令")
    args = ap.parse_args()

    if not 1 <= args.joint <= 6:
        print("[参数] joint 必须是 1~6")
        return 1
    speed = min(abs(args.speed), MAX_SPEED)
    if speed <= 0:
        print("[参数] speed 必须 > 0")
        return 1
    ji = args.joint - 1

    channel = int(args.channel) if args.channel.isdigit() else args.channel
    driver = PiperDriver(channel=channel)
    try:
        driver.open()
    except Exception as exc:
        print(f"[CAN] 打开失败 {type(exc).__name__}: {exc}")
        print("      若为 access denied，说明上位机仍占用 USB-CAN。")
        return 1

    try:
        before = driver.read(0.4)
        print("=== 执行前 ===")
        print(before)
        if before.ctrl_mode is None:
            print("[CAN] 收不到状态反馈")
            return 2
        if before.ctrl_mode != 1:
            print(f"[中止] 不在 CAN 控制模式"
                  f"（当前 {piper_can.CTRL_MODE.get(before.ctrl_mode)}）")
            return 3
        if any(v is None for v in before.joints):
            print(f"[中止] 关节反馈不完整: {before.joints}（检查 CAN 接线/上电）")
            return 7

        start = list(before.joints)
        if args.zero:
            goal = [0.0] * 6
        else:
            goal = list(start)
            goal[ji] = start[ji] + args.delta

        # 限位预检（dry-run 也走同一套规则）
        try:
            PiperDriver._check_limits(goal)
        except PiperError as err:
            print(f"[中止] {err}")
            return 6

        span = max(abs(goal[i] - start[i]) for i in range(6))
        duration = span / speed
        print(f"\n=== 计划 ===")
        if args.zero:
            print("  六轴回零:")
            for i in range(6):
                print(f"    J{i + 1}: {start[i]:8.3f}° -> {goal[i]:7.3f}°   "
                      f"({goal[i] - start[i]:+.3f}°)")
        else:
            print(f"  J{args.joint}: {start[ji]:.3f}° -> {goal[ji]:.3f}°  "
                  f"({args.delta:+.3f}°, {speed:.1f}°/s, 约 {duration:.1f}s)")
            print("  其余关节锁定在: "
                  + " ".join(f"J{i + 1}={v:.3f}" for i, v in enumerate(start) if i != ji))
            print("  结束后回到原位并核对偏差")
        print(f"  最大行程 {span:.3f}°，峰值速度 {speed:.1f}°/s，约 {duration:.1f}s")

        if args.dry_run:
            print("\n[dry-run] 未发送任何指令")
            return 0

        if not args.yes:
            print("\n[确认] 即将驱动机械臂。物理急停：关 24V 电源开关。")
            for left in range(5, 0, -1):
                print(f"  {left} 秒后开始（Ctrl+C 取消）...", end="\r", flush=True)
                time.sleep(1)
            print(" " * 40, end="\r")

        # ---- 清急停 / 使能 / 校验 ----
        if before.arm_status != 0:
            print(f"[驱动] 清急停锁存"
                  f"（当前 {piper_can.ARM_STATUS.get(before.arm_status, before.arm_status)}）...")
            driver.clear_estop()
            time.sleep(0.2)
        state = driver.enable()
        if state.ctrl_mode != 1 or any(f != 1 for f in state.enable_flags()):
            print(f"[中止] 无法进入可运动状态: 模式={state.ctrl_mode} "
                  f"使能={state.enable_flags()}")
            return 5
        if any(v is None for v in state.joints):
            print(f"[中止] 使能后关节反馈不完整: {state.joints}")
            return 7
        # 使能瞬间可能被抱闸拉回一点，用最新读数作为运动起点
        start = list(state.joints)
        if args.zero:
            goal = [0.0] * 6
        else:
            goal = list(start)
            goal[ji] = start[ji] + args.delta
        try:
            PiperDriver._check_limits(goal)
        except PiperError as err:
            print(f"[中止] {err}")
            return 6

        timeout = 3 * duration + 10
        if args.zero:
            print("[运动] 六轴回零 ...")
            state = driver.move_joints(goal, speed=speed, hold=1.0, timeout=timeout)
            print("\n=== 执行后 ===")
            print(state)
            if any(v is None for v in state.joints):
                print("[中止] 执行后关节反馈不完整，无法核对偏差")
                return 7
            worst = max(abs(state.joints[i] - goal[i]) for i in range(6))
            if worst <= 0.2:
                print(f"[结果] 回零完成，最大偏差 {worst:.3f}°")
            else:
                print(f"[结果] 回零最大偏差 {worst:.3f}° 偏大，需检查")
            return 0

        print(f"[运动] J{args.joint} 前进 ...")
        state = driver.move_joints(goal, speed=speed, hold=0.8, timeout=timeout)
        if any(v is None for v in state.joints):
            print("[中止] 到位反馈不完整，无法核对")
            return 7
        at_target = state.joints[ji]
        print(f"  到位读数 {at_target:.3f}°  误差 {at_target - goal[ji]:+.3f}°")

        print(f"[运动] J{args.joint} 返回 ...")
        state = driver.move_joints(start, speed=speed, hold=0.8, timeout=timeout)
        if any(v is None for v in state.joints):
            print("[中止] 回位反馈不完整，无法核对")
            return 7
        print(f"  回位读数 {state.joints[ji]:.3f}°  误差 {state.joints[ji] - start[ji]:+.3f}°")

        print("\n=== 执行后 ===")
        print(state)
        err = state.joints[ji] - start[ji]
        if abs(err) <= 0.2:
            print(f"[结果] 运动链路正常，回到原位偏差 {err:+.3f}°")
        else:
            print(f"[结果] 回位偏差 {err:+.3f}° 偏大，需检查零点或负载")
        return 0
    except KeyboardInterrupt:
        print("\n[停止] 已停止下发关节目标，机械臂保持最后一个目标位置")
        print("      需要卸力请关闭 24V 电源；恢复运动需重新运行本脚本")
        return 130
    except PiperError as exc:
        print(f"\n[停止] {exc}")
        print("      已停止下发，机械臂保持最后一个目标位置（未发 0x150）")
        return 7
    finally:
        driver.close()


if __name__ == "__main__":
    raise SystemExit(main())
