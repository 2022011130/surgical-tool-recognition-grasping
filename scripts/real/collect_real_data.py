#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""真实 RGB-D 数据集采集脚本（P0.7）

基于 core/camera.py 的 RealSenseSource，按键触发或连续采集。
每帧保存 rgb.png (RGB uint8) + depth.npy (米制 float32) + meta.json。
目录按 日期/场景/器械组合 组织。

用法：
  python scripts/real/collect_real_data.py --out real_data/dataset/2026-11-27/lab1
  python scripts/real/collect_real_data.py --sn 263322070776 --out real_data/dataset/2026-11-27/forceps_only
  python scripts/real/collect_real_data.py --fps 5 --out real_data/dataset/2026-11-27/continuous

按键（带 --interactive 时）：
  空格 / s   存一帧
  c          连续采集模式开关（默认关）
  q / Esc    退出
  +/-        调整连续采集帧率
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
from core import hud  # noqa: E402

# 相机外参来源（calibration / camera.json / default），由 main() 写入 meta
_EXT_SRC = "unknown"


def parse_args():
    p = argparse.ArgumentParser(description="真实 RGB-D 数据集采集")
    p.add_argument("--sn", default=None, help="RealSense 序列号（可选，多相机时指定）")
    p.add_argument("--out", required=True, help="输出目录（自动创建）")
    p.add_argument("--fps", type=float, default=5.0, help="交互模式连续采集帧率（默认 5 Hz）")
    p.add_argument("--auto", action="store_true",
                   help="自动连拍模式：不开窗口、不用按键，直接存 N 帧")
    p.add_argument("--count", type=int, default=30, help="自动连拍帧数（默认 30）")
    p.add_argument("--interval", type=float, default=0.8,
                   help="自动连拍帧间隔秒（默认 0.8，方便你每次挪一下器械）")
    p.add_argument("--warmup", type=float, default=1.5, help="启动预热秒数（丢弃前若干帧）")
    p.add_argument("--max-frames", type=int, default=0,
                   help="交互模式下连续采集最多帧数（0=无限）")
    p.add_argument("--scene", default="", help="场景备注（写进 meta.json）")
    p.add_argument("--operator", default="", help="采集人（写进 meta.json）")
    p.add_argument("--notes", default="", help="额外备注（写进 meta.json）")
    return p.parse_args()


def check_environment():
    """检查 RealSense 可用；不可用直接报错退出。"""
    try:
        import pyrealsense2  # noqa
    except ImportError:
        print("❌ 缺少 pyrealsense2 SDK：pip install pyrealsense2")
        return False
    return True


def make_session_dir(out_root):
    """创建 session 目录：out_root/YYYY-MM-DD_HHMMSS/"""
    ts = time.strftime("%Y-%m-%d_%H%M%S")
    session = os.path.join(out_root, ts)
    os.makedirs(session, exist_ok=True)
    return session


def save_frame(session_dir, frame_idx, rgb, depth, src, args):
    """存一帧：rgb.png + depth.npy + meta.json。

    深度统一存米制 float32（下游 perception 直接可用）；同时打印有效深度占比，
    便于现场发现反光空洞严重/相机未对准的情况。
    """
    fname = f"frame_{frame_idx:04d}"
    rgb_path = os.path.join(session_dir, f"{fname}_rgb.png")
    depth_path = os.path.join(session_dir, f"{fname}_depth.npy")
    meta_path = os.path.join(session_dir, f"{fname}_meta.json")

    cv2.imwrite(rgb_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    np.save(depth_path, depth.astype(np.float32))

    valid = (depth > 0.05) & (depth < 2.5)
    valid_ratio = float(valid.mean()) if depth.size else 0.0

    meta = {
        "frame": frame_idx,
        "timestamp": time.time(),
        "datetime": datetime.now().isoformat(),
        "camera_sn": src.serial or "auto",
        "resolution": {"w": src.width, "h": src.height},
        "depth_scale": getattr(src, "depth_scale", 0.001),
        "depth_valid_ratio": valid_ratio,
        "color_intrinsics": src.color_intrinsics or {},
        "extrinsics_source": _EXT_SRC,
        "scene": args.scene,
        "operator": args.operator,
        "notes": args.notes,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return rgb_path, depth_path, valid_ratio


def save_session_json(session_dir, src, args, total_saved):
    """session.json 汇总（每帧的 meta 里也有，这里是顶层便于一次性读取）。"""
    sess = {
        "schema_version": 1,
        "created_at": datetime.now().isoformat(),
        "camera_sn": src.serial or "auto",
        "resolution": {"w": src.width, "h": src.height},
        "depth_scale": getattr(src, "depth_scale", 0.001),
        "color_intrinsics": src.color_intrinsics or {},
        "extrinsics_source": _EXT_SRC,
        "scene": args.scene,
        "operator": args.operator,
        "notes": args.notes,
        "total_frames": total_saved,
        "rgb_fmt": "png",
        "depth_fmt": "npy float32 米",
    }
    with open(os.path.join(session_dir, "session.json"), "w", encoding="utf-8") as f:
        json.dump(sess, f, ensure_ascii=False, indent=2)


def interactive_loop(src, session_dir, args):
    """按键交互：空格存一帧，c 切换连续，q 退出。"""
    frame_idx = 0
    continuous = False
    last_capture = 0.0
    interval = 1.0 / max(0.1, args.fps)

    print("\n========== 采集就绪 ==========")
    print(f"  输出目录: {session_dir}")
    print(f"  相机:     {'auto' if not src.serial else src.serial}  {src.width}x{src.height}")
    print(f"  帧率:     {args.fps} Hz（连续模式）")
    print("\n按键:")
    print("  [空格/s] 存一帧")
    print("  [c]      连续采集开关")
    print("  [+/-]    调整连续采集帧率")
    print("  [q/Esc]  退出")
    print("=============================\n")

    # OpenCV 窗口
    win = "Collect RGB-D (press SPACE to save, C=continuous, Q=quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    while True:
        try:
            rgb, depth = src.grab()
        except Exception as e:
            print(f"⚠️ grab 失败: {e}")
            time.sleep(0.1)
            continue

        # 显示（统一 HUD 皮肤）
        display = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
        hud.header(display, "真实数据采集",
                   f"{args.scene or '未命名场景'}  ·  {os.path.basename(session_dir)}",
                   badges=[(f"已存 {frame_idx}", hud.GREEN),
                           (f"连续 {'ON' if continuous else 'OFF'}",
                            hud.ACCENT if continuous else hud.FG_MUTED),
                           (f"{args.fps:.1f} Hz", hud.ACCENT)])
        hud.footer(display, "空格/s 存帧   ·   c 连续采集   ·   +/- 调帧率   ·   q/Esc 退出",
                   hud.FG_MUTED)
        cv2.imshow(win, display)

        key = cv2.waitKey(1) & 0xFF
        now = time.time()

        if key in (ord('q'), 27):  # q 或 Esc
            print("\n[退出] 保存 session.json 并退出...")
            break
        elif key in (ord('s'), 32):  # s 或 空格
            path = save_frame(session_dir, frame_idx, rgb, depth, src, args)
            print(f"  ✓ 存 frame_{frame_idx:04d}")
            frame_idx += 1
        elif key == ord('c'):
            continuous = not continuous
            print(f"  [连续采集] {'开启' if continuous else '关闭'}")
            last_capture = 0
        elif key == ord('+'):
            args.fps = min(30.0, args.fps + 1.0)
            interval = 1.0 / args.fps
            print(f"  帧率 → {args.fps:.1f} Hz")
        elif key == ord('-'):
            args.fps = max(0.5, args.fps - 1.0)
            interval = 1.0 / args.fps
            print(f"  帧率 → {args.fps:.1f} Hz")

        if continuous and (now - last_capture) >= interval:
            path = save_frame(session_dir, frame_idx, rgb, depth, src, args)
            print(f"  ✓ [连续] frame_{frame_idx:04d}")
            frame_idx += 1
            last_capture = now
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                print(f"\n[达到 max-frames={args.max_frames}] 自动退出")
                break

    cv2.destroyAllWindows()
    return frame_idx


def auto_loop(src, session_dir, args):
    """自动连拍：预热后按固定间隔存 N 帧，不需要按键、不开窗口。

    适合「摆一个姿态 -> 自动存一帧 -> 再摆下一个」的快速建集。
    """
    total = 0
    t_end = time.time() + max(0.0, args.warmup)
    while time.time() < t_end:          # 预热：等自动曝光/深度稳定
        src.grab()

    print("\n========== 自动连拍 ==========")
    print(f"  输出目录: {session_dir}")
    print(f"  计划帧数: {args.count}   间隔: {args.interval:.2f}s")
    print("  提示: 每存一帧就把器械挪到下一个姿态/角度")
    print("  Ctrl+C 可提前结束（已存帧保留）")
    print("==============================\n")

    try:
        for i in range(args.count):
            rgb, depth = src.grab()
            _, _, ratio = save_frame(session_dir, i, rgb, depth, src, args)
            total = i + 1
            warn = "" if ratio >= 0.30 else f"  ⚠️ 有效深度仅 {ratio * 100:.0f}%，请检查反光/距离"
            print(f"  [{total}/{args.count}] frame_{i:04d}  有效深度={ratio * 100:.0f}%{warn}",
                  flush=True)
            if i + 1 < args.count:
                time.sleep(max(0.0, args.interval))
    except KeyboardInterrupt:
        print("\n[中断] 提前结束")
    return total


def main():
    global _EXT_SRC
    args = parse_args()
    if not check_environment():
        sys.exit(1)

    from core import camera
    (rot, trans), ext_src = camera.real_extrinsics()
    _EXT_SRC = ext_src
    if ext_src != "calibration":
        print(f"[告警] 相机外参来源={ext_src}（config/calibration.json 未标记 done），"
              "本次采集的空间坐标仅供参考")

    src = camera.RealSenseSource(serial=args.sn)
    try:
        intrinsics = src.start()
    except Exception as exc:
        print(f"❌ RealSense 启动失败: {type(exc).__name__}: {exc}")
        print("   请确认：相机插在 USB3 口、未被其它程序占用（如 rs_viewer / real_detect）")
        sys.exit(1)

    print("✓ RealSense 已启动")
    print(f"  序列号: {src.serial or 'auto'}")
    print(f"  分辨率: {src.width}x{src.height}")
    print(f"  内参:   fx={intrinsics.get('fx', '?')} fy={intrinsics.get('fy', '?')}")

    session_dir = make_session_dir(args.out)
    print(f"\n✓ session 目录: {session_dir}")

    total = 0
    try:
        if args.auto:
            total = auto_loop(src, session_dir, args)
        else:
            total = interactive_loop(src, session_dir, args)
    finally:
        src.stop()
        save_session_json(session_dir, src, args, total)
        print(f"\n✓ session 已保存: {session_dir}")
        print(f"  总帧数: {total}")
        print(f"  下一步标注: python scripts/real/annotate_real.py --in \"{session_dir}\"")


if __name__ == "__main__":
    main()
