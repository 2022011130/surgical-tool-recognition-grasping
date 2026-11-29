#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""真机纯视觉识别入口（不连接机械臂、不下发动作）

相机接入 -> RGB-D 识别 -> 打印每件器械 -> 保存标注图 + JSON。
用于真机"识别"阶段验证，以及采集前的现场确认。

用法：
  python scripts/real/real_detect.py                          # 实时窗口，Esc 退出
  python scripts/real/real_detect.py --out logs/real_detect   # 同时保存标注图和 JSON
  python scripts/real/real_detect.py --frames 30 --no-show    # 无窗口跑 30 帧取统计
  python scripts/real/real_detect.py --sn 263322070776        # 多相机时指定序列号
  python scripts/real/real_detect.py --source color           # 用颜色分割（需色标器械）

依赖环境变量（可选）：
  CAMERA_CONFIG  相机内参 JSON（默认 config/camera.json）
  标定完成度看 config/calibration.json 的 _status；未完成时会告警（世界坐标不可信）
"""
import argparse
import json
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2
import numpy as np

# 覆盖层配色（BGR），按类别号取模
_PALETTE = [(0, 0, 0), (0, 200, 0), (0, 120, 255), (255, 180, 0),
            (200, 0, 200), (0, 200, 200), (255, 90, 0), (120, 120, 255)]


def parse_args():
    p = argparse.ArgumentParser(description="真机纯视觉识别（不接机械臂）")
    p.add_argument("--sn", default=None, help="RealSense 序列号（可选）")
    p.add_argument("--out", default=None, help="标注图/JSON 输出目录；不给则不落盘")
    p.add_argument("--frames", type=int, default=0, help="采集帧数（0=持续运行到 Esc）")
    p.add_argument("--interval", type=float, default=0.0, help="帧间隔秒（0=尽可能快）")
    p.add_argument("--no-show", action="store_true", help="不打开窗口（服务器/远程）")
    p.add_argument("--source", default="net", choices=["net", "color", "net-color"],
                   help="识别来源：net=分割网络（真机默认）/ color=颜色分割")
    return p.parse_args()


def _draw(frame_rgb, found, class_names, class_keys, meta):
    """在 RGB 图上叠加掩码 + 统一的 HUD 标题栏/图例/状态栏，返回 BGR 图。"""
    vis = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

    # 1) 掩膜着色
    overlay = vis.copy()
    for key, pr in found.items():
        try:
            cid = class_names.index(key) + 1
        except ValueError:
            cid = 0
        if cid <= 0:
            continue
        m = np.asarray(pr["mask"], dtype=np.uint8)
        overlay[m > 0] = _PALETTE[cid % len(_PALETTE)]
    vis = cv2.addWeighted(overlay, 0.45, vis, 0.55, 0)

    # 2) 每件器械的标签
    for key, pr in found.items():
        ys, xs = np.nonzero(pr["mask"])
        if xs.size == 0:
            continue
        u, v = int(xs.mean()), int(ys.mean())
        try:
            cid = class_names.index(key) + 1
        except ValueError:
            cid = 0
        color = _PALETTE[cid % len(_PALETTE)]
        cv2.circle(vis, (u, v), 5, color, -1)
        hud.tag(vis, (u + 8, max(58, v - 14)), f"{key} {pr['conf']:.2f}", color)

    # 3) 顶部标题栏
    ext = meta.get("ext_src", "?")
    n_cls = max(1, len(class_names))
    hud.header(
        vis, "真机视觉识别",
        f"source={meta.get('source', 'net')}   sn={meta.get('sn', 'auto')}",
        badges=[
            (f"{len(found)}/{n_cls} 检出", hud.GREEN if found else hud.AMBER),
            (f"{meta.get('fps', 0.0):.1f} FPS", hud.ACCENT),
            (f"外参 {ext}", hud.GREEN if ext == "calibration" else hud.AMBER),
        ],
    )

    # 4) 右上角类别图例
    items = [(k, _PALETTE[(i + 1) % len(_PALETTE)], k in found)
             for i, k in enumerate(class_keys)]
    hud.legend(vis, items, y=70)

    # 5) 底部状态栏
    hud.footer(vis, "Esc / q 退出    ·    纯视觉识别：不接机械臂、不下发动作", hud.FG_MUTED)
    return vis


def main():
    args = parse_args()
    from core import camera
    from core import perception
    from core import tool_registry
    from core import hud

    reg = tool_registry.REGISTRY
    class_names = list(reg.class_names(enabled_only=True))
    keys = list(reg.class_keys(enabled_only=True))

    # 1) 相机
    try:
        import pyrealsense2  # noqa: F401
    except ImportError:
        print("[错误] 缺少 pyrealsense2：pip install pyrealsense2")
        return 1
    src = camera.RealSenseSource(serial=args.sn)
    try:
        src.start()
    except Exception as exc:
        print(f"[错误] RealSense 启动失败：{type(exc).__name__}: {exc}")
        print("       请确认：相机已插在 USB3 口、未被其它程序占用（如 rs_viewer）")
        return 1

    # 2) 外参
    (rot, trans), ext_src = camera.real_extrinsics()
    if ext_src != "calibration":
        print(f"[告警] 外参来源={ext_src}（config/calibration.json 未标记 done），"
              "世界坐标只能用于检查")
    # 每帧只抓一次图：detect_tools 内部会再调一次 source，
    # 因此这里用一个"当前帧缓存"作为源，保证掩码与标注图来自同一帧。
    holder = {"frame": None}
    perception.set_source(lambda: holder["frame"])
    perception.set_extrinsics(rot, trans)

    if args.out:
        os.makedirs(args.out, exist_ok=True)
    print(f"[相机] {src.width}x{src.height}  sn={src.serial or 'auto'}  外参={ext_src}")
    print(f"[类别] {keys}（source={args.source}）")
    print("[提示] 窗口内按 Esc / q 退出\n")

    n = 0
    t0 = time.time()
    last_t = t0
    fps_ema = 0.0
    last_found = {}
    try:
        while True:
            rgb, depth = src.grab()
            holder["frame"] = (rgb, depth)   # 供 detect_tools 复用同一帧
            found = perception.detect_tools(source=args.source) or {}
            last_found = found
            n += 1
            now = time.time()
            dt = now - last_t
            last_t = now
            if dt > 0:
                inst = 1.0 / dt
                fps_ema = inst if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst

            if found:
                print(f"--- 第 {n} 帧：识别到 {len(found)} 件 ---")
                for key, pr in sorted(found.items()):
                    print(f"  {key:<10} pos=({pr['pos'][0]:.3f},{pr['pos'][1]:.3f},"
                          f"{pr['pos'][2]:.3f}) yaw={np.degrees(pr['yaw']):.1f}° "
                          f"len={pr['length']*1000:.0f}mm w={pr['width']*1000:.1f}mm "
                          f"px={pr['pixels']} conf={pr['conf']:.2f} "
                          f"depth_ratio={pr.get('depth_ratio', 1.0):.2f}")
            else:
                print(f"--- 第 {n} 帧：未识别到器械 ---")

            vis = None
            if args.out or not args.no_show:
                vis = _draw(rgb, found, class_names, keys, {
                    "source": args.source, "sn": src.serial or "auto",
                    "ext_src": ext_src, "fps": fps_ema,
                })
            if args.out:
                ts = time.strftime("%Y%m%d_%H%M%S") + f"_{n:04d}"
                cv2.imwrite(os.path.join(args.out, f"detect_{ts}.png"), vis)
                with open(os.path.join(args.out, f"detect_{ts}.json"), "w",
                          encoding="utf-8") as f:
                    json.dump({
                        "frame": n, "timestamp": time.time(),
                        "camera_sn": src.serial or "auto",
                        "extrinsics_source": ext_src,
                        "source": args.source,
                        "tools": {
                            k: {
                                "pos": [float(x) for x in pr["pos"]],
                                "yaw_rad": float(pr["yaw"]),
                                "yaw_deg": float(np.degrees(pr["yaw"])),
                                "length_m": float(pr["length"]),
                                "width_m": float(pr["width"]),
                                "pixels": int(pr["pixels"]),
                                "conf": float(pr["conf"]),
                                "depth_ratio": float(pr.get("depth_ratio", 1.0)),
                            } for k, pr in found.items()
                        },
                    }, f, ensure_ascii=False, indent=2)

            if not args.no_show:
                cv2.imshow("RealSense Detect (Esc/q quit)", vis)
                if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                    break
            if args.interval > 0:
                time.sleep(args.interval)
            if args.frames and n >= args.frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        src.stop()
        if not args.no_show:
            cv2.destroyAllWindows()

    dt = time.time() - t0
    print(f"\n[完成] {n} 帧 / {dt:.1f}s（{n / dt:.1f} FPS）最后一帧识别 "
          f"{len(last_found)} 件: {sorted(last_found)}")
    if args.out:
        print(f"[输出] {os.path.abspath(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
