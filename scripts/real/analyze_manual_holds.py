# -*- coding: utf-8 -*-
"""从 arm_logger 的 CSV 中提取"手动夹住器械"的稳定保持段。

判定：夹爪开度明显小于全开（默认 <48mm），且该段内末端位置波动 <=3mm，
持续 >=1.5s。输出每段的中位数关节角 / 末端位姿 / 开度 / 力矩，写同目录 _holds.txt。

用法：
    python scripts/real/analyze_manual_holds.py real_data/logs/arm_manual_xxx.csv
"""
import csv
import os
import sys


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t = _f(r.get("t"))
            grip = _f(r.get("grip_mm"))
            if t is None or grip is None:
                continue
            row = {"t": t, "grip": grip, "tq": _f(r.get("grip_torque"))}
            for k in ("j1", "j2", "j3", "j4", "j5", "j6",
                      "x_mm", "y_mm", "z_mm", "rx_deg", "ry_deg", "rz_deg",
                      "volt_v", "temp_c"):
                row[k] = _f(r.get(k))
            rows.append(row)
    return rows


def median(vals):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    n = len(vals)
    return vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def find_holds(rows, closed_max=48.0, span_max_mm=3.0, min_dur=1.5):
    holds = []
    i = 0
    n = len(rows)
    while i < n:
        if rows[i]["grip"] >= closed_max:
            i += 1
            continue
        j = i
        while j + 1 < n and rows[j + 1]["grip"] < closed_max:
            j += 1
        seg = rows[i:j + 1]
        # 段内再按位置稳定性切分：连续窗口位置波动超阈值即断开
        k = 0
        while k < len(seg):
            m = k
            while m + 1 < len(seg):
                win = seg[k:m + 2]
                span = max(
                    max(r["x_mm"] for r in win) - min(r["x_mm"] for r in win),
                    max(r["y_mm"] for r in win) - min(r["y_mm"] for r in win),
                    max(r["z_mm"] for r in win) - min(r["z_mm"] for r in win),
                )
                if span > span_max_mm:
                    break
                m += 1
            win = seg[k:m + 1]
            dur = win[-1]["t"] - win[0]["t"]
            if dur >= min_dur:
                holds.append(win)
            k = m + 1
        i = j + 1
    return holds


def summarize(win):
    keys = ["j1", "j2", "j3", "j4", "j5", "j6",
            "x_mm", "y_mm", "z_mm", "rx_deg", "ry_deg", "rz_deg", "grip"]
    out = {k: median([r[k] for r in win]) for k in keys}
    tqs = [r["tq"] for r in win if r["tq"] is not None]
    out["tq_med"] = median(tqs)
    out["tq_min"] = min(tqs) if tqs else None
    out["tq_max"] = max(tqs) if tqs else None
    out["t0"] = win[0]["t"]
    out["t1"] = win[-1]["t"]
    out["dur"] = win[-1]["t"] - win[0]["t"]
    out["n"] = len(win)
    return out


def main(path):
    rows = load(path)
    if not rows:
        print("空文件", path)
        return 1
    holds = find_holds(rows)
    lines = [f"文件: {path}", f"样本: {len(rows)} 时长: {rows[-1]['t']:.1f}s",
             f"识别到 {len(holds)} 段夹持保持:"]
    for idx, win in enumerate(holds, 1):
        s = summarize(win)
        lines.append(
            f"\n[{idx}] t={s['t0']:.1f}~{s['t1']:.1f}s ({s['dur']:.1f}s, {s['n']}帧)")
        lines.append(
            "  J(deg) = " + ", ".join(f"{s['j%d' % i]:.2f}" for i in range(1, 7)))
        lines.append(
            f"  EE(mm) = ({s['x_mm']:.1f}, {s['y_mm']:.1f}, {s['z_mm']:.1f})  "
            f"RPY(deg) = ({s['rx_deg']:.1f}, {s['ry_deg']:.1f}, {s['rz_deg']:.1f})")
        lines.append(
            f"  夹爪 = {s['grip']:.2f}mm  扭矩(N·m) 中位={s['tq_med']:.3f} "
            f"min={s['tq_min']:.3f} max={s['tq_max']:.3f}")
    text = "\n".join(lines)
    print(text)
    out = os.path.splitext(path)[0] + "_holds.txt"
    with open(out, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\n已保存: {out}")
    return 0


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else ""
    if not src or not os.path.exists(src):
        print("用法: python scripts/real/analyze_manual_holds.py <csv>")
        sys.exit(1)
    sys.exit(main(src))
