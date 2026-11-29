#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PiPER 夹爪闭合标定：扭矩基线 / 停位 / 阈值测量。

只下发 0x159 夹爪指令，不动任何关节（机械臂保持当前位置）。

分两个阶段，分两次运行，避免运行中需要人工介入：
    --stage empty    夹爪空载闭合：测自由闭合的扭矩基线 + 机械零位
    --stage object   两指之间放一根约 8mm 的硬质杆：测停位、稳态扭矩、扭矩起升点

每个 effort 都按 STEP_MM 逐级下探；实测开度连续两次不再变小就判定停住，
立即停止下探（不会持续加力挤压），再分别测：
    rest  目标 = 实测停位         （静态接触扭矩）
    push  目标 = 实测停位 - 0.3mm （轻夹扭矩）
结束打开到 OPEN_BEFORE_MM 释放。

安全：effort 上限 --max-effort（默认 1.0 N·m）；全程硬超时；
      Ctrl+C 立即发夹爪失能；物理急停 = 关 24V 电源。

用法:
    python scripts\\real\\piper_gripper_calib.py --stage empty --yes
    python scripts\\real\\piper_gripper_calib.py --stage object --yes
    python scripts\\real\\piper_gripper_calib.py --stage empty --dry-run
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
STEP_MM = 0.4            # 单级下探量
DWELL_S = 0.20           # 每级停留
HOLD_REST_S = 0.4        # 静态接触保持
HOLD_PUSH_S = 0.6        # 轻夹保持
OPEN_MM_S = 20.0         # 打开速度
OPEN_BEFORE_MM = 25.0    # 每次试验前打开到该开度
STALL_EPS_MM = 0.05      # 单级位移小于此值视为没动
STALL_N = 2              # 连续 N 级没动即为停住
PUSH_MM = 0.3            # 轻夹下压量

EMPTY_EFFORTS = [0.15, 0.30, 1.00]
OBJECT_EFFORTS = [0.15, 0.30, 0.50, 1.00]


def _msg(data):
    return can.Message(arbitration_id=CAN_GRIPPER_CTRL, data=data,
                       is_extended_id=False)


def send_gripper(bus, angle_mm, effort, enable=True):
    data = struct.pack(">iHBB", int(round(angle_mm * 1000)),
                       int(round(effort * 1000)), 0x01 if enable else 0x00, 0x00)
    bus.send(_msg(data))


def hold(bus, state, angle_mm, effort, seconds):
    """按 CMD_HZ 持续下发同一目标并收帧，返回 (实测mm 序列, 扭矩序列)。"""
    mm, tq = [], []
    end = time.time() + seconds
    while time.time() < end:
        send_gripper(bus, angle_mm, effort)
        piper_can.pump(bus, state, 1.0 / CMD_HZ)
        if state.gripper_mm is not None:
            mm.append(state.gripper_mm)
        if state.gripper_torque is not None:
            tq.append(state.gripper_torque)
    return mm, tq


def open_to(bus, state, target, effort, timeout=8.0):
    """按 OPEN_MM_S 插值开到 target 并短暂保持。"""
    piper_can.pump(bus, state, 0.15)
    start = state.gripper_mm
    if start is None:
        raise RuntimeError("读不到夹爪开度")
    dt = 1.0 / CMD_HZ
    steps = max(1, int(round(abs(target - start) / (OPEN_MM_S * dt))))
    deadline = time.time() + timeout
    for k in range(steps + 1):
        if time.time() > deadline:
            raise TimeoutError("打开超时")
        send_gripper(bus, start + (target - start) * k / steps, effort)
        piper_can.pump(bus, state, dt)
    hold(bus, state, target, effort, 0.3)
    return state.gripper_mm


def close_probe(bus, state, effort, stop_mm, step_mm=STEP_MM, max_time=60.0,
                csv=None):
    """逐级下探到停住或 stop_mm，返回本次测量记录。

    每一级 dwell 内的 100Hz 采样都保留，便于区分"瞬时尖峰"和"持续扭矩"。
    """
    piper_can.pump(bus, state, 0.2)
    actual = state.gripper_mm
    if actual is None:
        raise RuntimeError("读不到夹爪开度")
    cmd = actual
    series = [(round(cmd, 3), round(actual, 3),
               None if state.gripper_torque is None else round(state.gripper_torque, 3))]
    steps = []          # 每级: cmd / mm / tq_mean / tq_max
    free_raw = []       # 自由段(cmd>3mm)全部 100Hz 扭矩绝对值
    still = 0
    stopped = False
    deadline = time.time() + max_time
    while cmd > stop_mm + 1e-6:
        if time.time() > deadline:
            raise TimeoutError("下探超时")
        cmd = max(stop_mm, cmd - step_mm)
        mm_s, tq_s = hold(bus, state, cmd, effort, DWELL_S)
        prev, actual = actual, (mm_s[-1] if mm_s else state.gripper_mm)
        if actual is None:
            raise RuntimeError("下探过程中丢失夹爪开度反馈")
        series.append((round(cmd, 3), round(actual, 3),
                       None if not tq_s else round(tq_s[-1], 3)))
        steps.append({"cmd": cmd, "mm": actual,
                      "tq_mean": _mean(tq_s),
                      "tq_max": max(abs(t) for t in tq_s) if tq_s else None})
        if cmd > 3.0:
            free_raw.extend(abs(t) for t in tq_s)
        if csv is not None:
            for t in tq_s:
                csv.write(f"{effort:.2f},{cmd:.3f},{actual:.3f},{t:.4f}\n")
        if prev - actual < STALL_EPS_MM:
            still += 1
            if still >= STALL_N:
                stopped = True
                break
        else:
            still = 0

    # 停住后的两级保持：静态接触 / 轻夹（不再继续下压，避免持续加力）
    rest_cmd = actual
    mm_rest, tq_rest = hold(bus, state, rest_cmd, effort, HOLD_REST_S)
    push_cmd = max(0.0, actual - PUSH_MM)
    mm_push, tq_push = hold(bus, state, push_cmd, effort, HOLD_PUSH_S)

    return {
        "effort": effort,
        "stalled": stopped,
        "stop_mm": actual,                      # 最终实测停位
        "rest_mm": _mean(mm_rest),
        "rest_torque": _mean(tq_rest),
        "push_mm": _mean(mm_push),
        "push_torque": _mean(tq_push),
        "free_stats": _stats(free_raw),
        "peak_torque": max([abs(t) for t in free_raw] +
                           [abs(t) for t in tq_rest + tq_push] +
                           [s["tq_max"] for s in steps if s["tq_max"] is not None]),
        "status": state.gripper_status,
        "flags": state.gripper_flags(),
        "series": series,
        "steps": steps,
    }


def _stats(vals):
    """返回 (p50, p95, p99, max, n) —— 扭矩绝对值分布。"""
    if not vals:
        return None
    s = sorted(vals)
    n = len(s)
    pick = lambda p: s[min(n - 1, int(p * n))]
    return {"p50": pick(0.5), "p95": pick(0.95), "p99": pick(0.99),
            "max": s[-1], "n": n}


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def _fmt(v, nd=3):
    return "   -  " if v is None else f"{v:.{nd}f}"


def report_trial(rec, stage):
    tag = "空载" if stage == "empty" else "夹杆"
    st = rec["free_stats"]
    print(f"\n[{tag}] effort={rec['effort']:.2f} N·m  "
          f"停住={'是' if rec['stalled'] else '否(到达下限)'}")
    print(f"       实测停位 {_fmt(rec['stop_mm'],2)}mm")
    if st:
        print(f"       自由段扭矩|N·m| p50/p95/p99/max = "
              f"{st['p50']:.3f}/{st['p95']:.3f}/{st['p99']:.3f}/{st['max']:.3f} "
              f"(n={st['n']})")
    print(f"       静态接触: {_fmt(rec['rest_mm'],2)}mm / "
          f"{_fmt(rec['rest_torque'],3)} N·m   "
          f"轻夹: {_fmt(rec['push_mm'],2)}mm / {_fmt(rec['push_torque'],3)} N·m")
    print(f"       全程扭矩峰值 {_fmt(rec['peak_torque'],3)} N·m   "
          f"状态 0x{(rec['status'] or 0):02X} [{rec['flags']}]")
    if rec["steps"]:
        tail = rec["steps"][-6:]
        print("       最后 6 级 (目标/实测/扭矩均值): " +
              "  ".join(f"{s['cmd']:g}/{s['mm']:g}/{_fmt(s['tq_mean'])}"
                        for s in tail))


def check_ready(state):
    if state.ctrl_mode != 1:
        raise RuntimeError(
            f"不在 CAN 控制模式（当前 {piper_can.CTRL_MODE.get(state.ctrl_mode)}）")
    if state.arm_status != 0:
        raise RuntimeError(
            f"机械臂状态异常: "
            f"{piper_can.ARM_STATUS.get(state.arm_status, state.arm_status)}")
    if state.gripper_mm is None:
        raise RuntimeError("读不到夹爪反馈（0x2A8）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["empty", "object"], required=True)
    ap.add_argument("--max-effort", type=float, default=1.0, help="effort 上限 N·m")
    ap.add_argument("--step", type=float, default=STEP_MM,
                    help=f"每级下探量 mm（默认 {STEP_MM}）")
    ap.add_argument("--channel", default="0")
    ap.add_argument("--yes", action="store_true", help="跳过倒计时确认")
    ap.add_argument("--csv", default=None,
                    help="把 100Hz 采样写成 CSV（effort,cmd_mm,actual_mm,torque）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    efforts = [e for e in (EMPTY_EFFORTS if args.stage == "empty"
                           else OBJECT_EFFORTS) if e <= args.max_effort + 1e-9]
    # 打开不再受 effort 上限约束（张开不挤压物体），避免低 effort 张不开
    open_effort = max(args.max_effort, 0.8)
    stage_name = "空载闭合" if args.stage == "empty" else "夹 8mm 杆"

    print(f"=== 阶段: {stage_name} ===")
    print(f"  只发夹爪指令（0x159），不动关节；机械臂保持当前位置")
    print(f"  effort 列表: {efforts} N·m（上限 {args.max_effort}）")
    print(f"  每次试验：打开到 {OPEN_BEFORE_MM:.0f}mm -> 每级 {args.step}mm 下探 -> "
          f"停住即止 -> 静态/轻夹各保持一次 -> 打开释放")
    if args.dry_run:
        print("\n[dry-run] 未连接 CAN，未发送任何指令")
        return 0

    channel = int(args.channel) if args.channel.isdigit() else args.channel
    try:
        bus = piper_can.open_bus(channel)
    except Exception as exc:
        print(f"[CAN] 打开失败 {type(exc).__name__}: {exc}")
        return 1

    try:
        before = piper_can.read_state(bus, 0.4)
        check_ready(before)
        print("\n=== 执行前 ===")
        print(before)
        print(f"  夹爪 {_fmt(before.gripper_mm, 2)}mm  "
              f"扭矩 {_fmt(before.gripper_torque, 3)}N·m  "
              f"状态 0x{(before.gripper_status or 0):02X} [{before.gripper_flags()}]")

        if args.stage == "empty":
            print("\n[确认] 两指之间必须是空的！")
        else:
            print("\n[确认] 两指之间应已放好约 8mm 硬质杆，且杆不要被任何东西挡住")
        print("  物理急停：关 24V 电源。Ctrl+C 立即夹爪失能。")
        if not args.yes:
            for left in range(5, 0, -1):
                print(f"  {left} 秒后开始（Ctrl+C 取消）...", end="\r", flush=True)
                time.sleep(1)
            print(" " * 46, end="\r")

        results = []
        csv_f = open(args.csv, "w", encoding="utf-8") if args.csv else None
        if csv_f is not None:
            csv_f.write("effort,cmd_mm,actual_mm,torque_nm\n")
        try:
            for effort in efforts:
                open_to(bus, before, OPEN_BEFORE_MM, open_effort)
                rec = close_probe(bus, before, effort, stop_mm=0.0,
                                  step_mm=args.step, csv=csv_f)
                results.append(rec)
                report_trial(rec, args.stage)
                open_to(bus, before, OPEN_BEFORE_MM, open_effort)
        finally:
            if csv_f is not None:
                csv_f.close()

        after = piper_can.read_state(bus, 0.4)
        print("\n=== 汇总 ===")
        print(f"{'effort':>7} {'停位mm':>8} {'自由p95':>8} {'自由p99':>8} "
              f"{'自由max':>8} {'静态':>7} {'轻夹':>7}")
        for rec in results:
            st = rec["free_stats"] or {}
            print(f"{rec['effort']:7.2f} {_fmt(rec['stop_mm'],2):>8} "
                  f"{_fmt(st.get('p95'),3):>8} {_fmt(st.get('p99'),3):>8} "
                  f"{_fmt(st.get('max'),3):>8} "
                  f"{_fmt(rec['rest_torque'],3):>7} "
                  f"{_fmt(rec['push_torque'],3):>7}")

        sts = [r["free_stats"] for r in results if r["free_stats"]]
        if sts:
            p99 = max(s["p99"] for s in sts)
            mx = max(s["max"] for s in sts)
            print(f"\n[基线] 自由闭合段 100Hz 扭矩 |N·m|：p99 最大 {p99:.3f}，max {mx:.3f}")
            verdict = "会误判为接触" if mx >= 0.10 else "不会误判"
            print(f"       当前 GRIP_TOUCH_TORQUE_NM=0.10 -> {verdict}")
            print(f"       建议阈值 >= {max(0.10, p99 * 1.3):.2f} N·m（p99×1.3，向上取整到 0.05）")
        peak = [r["peak_torque"] for r in results if r["peak_torque"] is not None]
        if peak:
            print(f"[上限] 全程扭矩峰值 {max(peak):.3f} N·m "
                  f"(GRIP_TORQUE_LIMIT_NM=1.0 -> "
                  f"{'会触发限幅' if max(peak) > 1.0 else '不触发'})")
        if args.stage == "object":
            for rec in results:
                if rec["stalled"]:
                    print(f"[停位] effort={rec['effort']:.2f} 停在 "
                          f"{rec['stop_mm']:.2f}mm（杆径参考）")

        print(f"\n[机械臂] 关节未下发指令，位置应保持不变：")
        print(f"  前: {' '.join(_fmt(v, 3) for v in before.joints)}")
        print(f"  后: {' '.join(_fmt(v, 3) for v in after.joints)}")
        drift_pairs = [(a, b) for a, b in zip(after.joints, before.joints)
                       if a is not None and b is not None]
        if drift_pairs:
            arm_drift = max(abs(a - b) for a, b in drift_pairs)
            print(f"  最大关节变化 {arm_drift:.3f}°  arm_status={after.arm_status}")
        else:
            print(f"  关节反馈不完整，跳过漂移核对  arm_status={after.arm_status}")
        print(f"\n[结束] 夹爪停在 {_fmt(after.gripper_mm, 2)}mm（已打开释放）")
        return 0
    except KeyboardInterrupt:
        print("\n[停止] 用户中断，已停止下发夹爪目标（固件保持最后目标开度）")
        return 130
    except Exception as exc:
        print(f"\n[停止] {type(exc).__name__}: {exc}；已停止下发，夹爪保持最后目标开度")
        return 7
    finally:
        bus.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
