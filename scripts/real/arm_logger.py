# -*- coding: utf-8 -*-
"""真机手动示教记录器（只读，不发任何运动指令）。

用途：用户手动把机械臂摆到想要的抓取位姿时，记录关节角/末端位姿/夹爪开度与
力矩/状态，作为后续高度、对中、开口微调的真实依据。

用法：
    python -u scripts/real/arm_logger.py --seconds 180
    python -u scripts/real/arm_logger.py --seconds 180 --rate 20

输出：
    real_data/logs/arm_manual_<时间戳>.csv
    real_data/logs/arm_manual_<时间戳>.txt（最后一段稳定读数的中位数摘要）

注意：只读监控，不使能、不清急停、不发 0x150/0x155/0x159 等任何指令。
"""
import argparse
import csv
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core import piper_can


FIELDS = ["t", "j1", "j2", "j3", "j4", "j5", "j6",
          "x_mm", "y_mm", "z_mm", "rx_deg", "ry_deg", "rz_deg",
          "grip_mm", "grip_torque", "arm_status", "motion_status",
          "ctrl_mode", "volt_v", "temp_c"]


def _r(v, n=3):
    return "" if v is None else round(float(v), n)


def _median(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    s = sorted(vals)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=180.0, help="记录时长（秒）")
    ap.add_argument("--rate", type=float, default=10.0, help="采样频率 Hz")
    ap.add_argument("--channel",
                    default=os.environ.get("PIPER_CAN_CHANNEL",
                                           "002B004A4648570220393831:0"))
    args = ap.parse_args(argv)

    out_dir = os.path.join(_ROOT, "real_data", "logs")
    os.makedirs(out_dir, exist_ok=True)
    tag = time.strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(out_dir, f"arm_manual_{tag}.csv")
    txt_path = os.path.join(out_dir, f"arm_manual_{tag}.txt")

    print(f"[logger] 只读记录，不使能、不发指令；通道 {args.channel}")
    print(f"[logger] 输出 {csv_path}")
    print("[logger] 开始手动移动机械臂：先经过几个位置，最后停在想要的抓取位姿 3~5 秒")

    bus = piper_can.open_bus(args.channel, piper_can.BITRATE)
    period = 1.0 / max(1.0, args.rate)
    rows = []
    t0 = time.time()
    last_print = 0.0
    try:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            while True:
                now = time.time()
                if now - t0 >= args.seconds:
                    break
                st = piper_can.PiperState()
                piper_can.pump(bus, st, min(0.08, period))
                pose = st.pose or [None] * 6
                row = {
                    "t": round(now - t0, 3),
                    "j1": _r(st.joints[0]), "j2": _r(st.joints[1]),
                    "j3": _r(st.joints[2]), "j4": _r(st.joints[3]),
                    "j5": _r(st.joints[4]), "j6": _r(st.joints[5]),
                    "x_mm": _r(pose[0], 2), "y_mm": _r(pose[1], 2),
                    "z_mm": _r(pose[2], 2),
                    "rx_deg": _r(pose[3], 2), "ry_deg": _r(pose[4], 2),
                    "rz_deg": _r(pose[5], 2),
                    "grip_mm": _r(st.gripper_mm, 2),
                    "grip_torque": _r(st.gripper_torque, 4),
                    "arm_status": st.arm_status,
                    "motion_status": st.motion_status,
                    "ctrl_mode": st.ctrl_mode,
                    "volt_v": st.motor_voltage[0],
                    "temp_c": st.motor_temp[0],
                }
                w.writerow(row)
                f.flush()
                rows.append(row)
                if now - last_print >= 1.0:
                    last_print = now
                    print(f"[logger] t={row['t']:5.1f}s "
                          f"J=({row['j1']},{row['j2']},{row['j3']},"
                          f"{row['j4']},{row['j5']},{row['j6']}) "
                          f"EE=({row['x_mm']},{row['y_mm']},{row['z_mm']}) "
                          f"grip={row['grip_mm']}mm tq={row['grip_torque']}",
                          flush=True)
    except KeyboardInterrupt:
        print("\n[logger] 手动停止")
    finally:
        try:
            bus.shutdown()
        except Exception:
            pass

    # 最后 1.5 秒视为“用户停在目标位姿”，取中位数
    tail = [r for r in rows if r["t"] >= (rows[-1]["t"] - 1.5)] if rows else []
    lines = [f"记录文件: {csv_path}",
             f"样本数: {len(rows)}  时长: {rows[-1]['t'] if rows else 0:.1f}s",
             "最后 1.5s 稳定读数（中位数）:"]
    for k in FIELDS[1:]:
        vals = []
        for r in tail:
            v = r[k]
            if v in ("", None):
                continue
            try:
                vals.append(float(v))
            except (TypeError, ValueError):
                pass
        m = _median(vals) if vals else None
        lines.append(f"  {k}: {'' if m is None else round(m, 4)}")
    text = "\n".join(lines)
    print("\n" + text)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"[logger] 摘要 {txt_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
