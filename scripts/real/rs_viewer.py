#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RealSense 多相机实时预览 + RGB-D 采样保存。

用法（在项目根目录执行）:
    python scripts/real/rs_viewer.py
    python scripts/real/rs_viewer.py --scale 0.6          # 小屏幕缩放
    python scripts/real/rs_viewer.py --sn 263322070776    # 只开指定相机

按键:
    q / ESC   退出
    d         切换 彩色 / 深度 视图
    s         保存三路 RGB-D 快照到 real_data/camera/<SN>/
"""
import argparse
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(HERE))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from core import hud  # noqa: E402

DATA_DIR = os.path.join(_ROOT, "real_data", "camera")
W, H, FPS = 640, 480, 30
DEPTH_MAX_MM = 2000


_ENUM_CODE = (
    "import json, os\n"
    "try:\n"
    "    import pyrealsense2 as rs\n"
    "    def g(d, k):\n"
    "        try:\n"
    "            return d.get_info(k) if d.supports(k) else '?'\n"
    "        except Exception:\n"
    "            return '?'\n"
    "    print(json.dumps([{ 'serial': g(d, rs.camera_info.serial_number),\n"
    "                        'name': g(d, rs.camera_info.name),\n"
    "                        'usb': g(d, rs.camera_info.usb_type_descriptor),\n"
    "                        'firmware': g(d, rs.camera_info.firmware_version)}\n"
    "                      for d in rs.context().query_devices()]), flush=True)\n"
    "except Exception:\n"
    "    print('[]', flush=True)\n"
    # 避免 SDK 析构在拔插过的设备上卡死（否则枚举子进程只能等超时被 kill）
    "os._exit(0)\n"
)


def list_devices():
    """枚举相机（子进程 + 超时）。

    RealSense SDK 在设备拔插/驱动异常时会阻塞在 C 调用里（不放 GIL），
    直接在预览进程里调用会让整个窗口卡死，所以隔离到子进程。
    """
    try:
        out = subprocess.run([sys.executable, "-c", _ENUM_CODE],
                             capture_output=True, text=True, timeout=8)
        lines = (out.stdout or "").strip().splitlines()
        return json.loads(lines[-1]) if lines else []
    except subprocess.TimeoutExpired:
        print("[警告] 相机枚举超时：可能有相机正在拔插，或 USB/驱动异常。")
        return []
    except Exception:
        return []


def dev_info(dev):
    if isinstance(dev, dict):
        return dev
    def g(k):
        try:
            return dev.get_info(k) if dev.supports(k) else "?"
        except Exception:
            return "?"
    return {
        "serial": g(rs.camera_info.serial_number),
        "name": g(rs.camera_info.name),
        "usb": g(rs.camera_info.usb_type_descriptor),
        "firmware": g(rs.camera_info.firmware_version),
    }


def make_cfg(serial):
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
    cfg.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    return cfg


def depth_to_color(depth_mm):
    """16 位毫米深度 -> 彩色可视化。"""
    d = np.clip(depth_mm, 0, DEPTH_MAX_MM)
    d = (d.astype(np.float32) * (255.0 / DEPTH_MAX_MM)).astype(np.uint8)
    return cv2.applyColorMap(d, cv2.COLORMAP_JET)


def snapshot(cams, color_view):
    """保存三路 RGB-D：彩色 PNG + 深度 npy + 元数据 JSON。"""
    ts = time.strftime("%Y%m%d_%H%M%S")
    saved = []
    for serial, c in cams.items():
        if c.get("depth_mm") is None:
            continue
        d = os.path.join(DATA_DIR, serial)
        os.makedirs(d, exist_ok=True)
        base = os.path.join(d, f"{ts}_{'color' if color_view else 'depth'}")
        cv2.imwrite(base + ".png", c["color"])
        np.save(base + "_depth.npy", c["depth_mm"])
        meta = {
            "timestamp": ts,
            "serial": serial,
            "usb": c["info"]["usb"],
            "firmware": c["info"]["firmware"],
            "width": W, "height": H, "fps": FPS,
            "depth_scale_m": c["depth_scale"],
            "color_intrinsics": c["color_intr"],
            "depth_intrinsics": c["depth_intr"],
        }
        with open(base + "_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        saved.append(base)
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sn", default="", help="逗号分隔的序列号，只打开这些")
    ap.add_argument("--scale", type=float, default=1.0, help="窗口缩放比例")
    ap.add_argument("--selftest", action="store_true", help="抓帧存图后退出")
    args = ap.parse_args()

    # 仅在真正进入相机功能时加载可选驱动；--help 和离线导入不依赖 RealSense。
    global rs
    import pyrealsense2 as rs

    want = [s.strip() for s in args.sn.split(",") if s.strip()]
    devs = [d for d in list_devices() if not want or dev_info(d)["serial"] in want]
    if not devs:
        print(f"[错误] 未找到相机（过滤条件 {want or '无'}）")
        return 1
    devs.sort(key=lambda d: dev_info(d)["serial"])
    print(f"[相机] 发现 {len(devs)} 台: "
          + ", ".join(f"{dev_info(d)['serial']}(USB{dev_info(d)['usb']})" for d in devs))

    cams = {}
    for dev in devs:
        info = dev_info(dev)
        pipe = rs.pipeline()
        try:
            prof = pipe.start(make_cfg(info["serial"]))
        except Exception as exc:
            print(f"[跳过] {info['serial']} 启动失败: {exc}")
            continue
        ds = prof.get_device().first_depth_sensor()
        ci = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        di = prof.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
        cams[info["serial"]] = {
            "pipe": pipe, "prof": prof, "info": info,
            "depth_scale": ds.get_depth_scale(),
            "color_intr": {"fx": ci.fx, "fy": ci.fy, "cx": ci.ppx, "cy": ci.ppy,
                           "model": str(ci.model), "coeffs": list(ci.coeffs)},
            "depth_intr": {"fx": di.fx, "fy": di.fy, "cx": di.ppx, "cy": di.ppy},
            "fps": 0.0, "t_last": None,
            "color": None, "depth_mm": None,
        }
        print(f"[就绪] {info['serial']} USB{info['usb']} FW{info['firmware']}")

    if not cams:
        print("[错误] 没有可用相机")
        return 1

    for _ in range(5):
        for c in cams.values():
            try:
                c["pipe"].wait_for_frames(1000)
            except Exception:
                pass

    color_view = True
    snaps = 0
    n = len(cams)
    cols = 1 if n == 1 else 2
    rows = (n + cols - 1) // cols
    win = "RealSense x%d" % n

    try:
        while True:
            for serial, c in cams.items():
                try:
                    fs = c["pipe"].wait_for_frames(1000)
                except Exception:
                    continue
                now = time.time()
                if c["t_last"] is not None:
                    inst = 1.0 / max(now - c["t_last"], 1e-6)
                    c["fps"] = inst if c["fps"] == 0 else 0.9 * c["fps"] + 0.1 * inst
                c["t_last"] = now
                c["color"] = np.asanyarray(fs.get_color_frame().get_data()).copy()
                c["depth_mm"] = np.asanyarray(fs.get_depth_frame().get_data()).copy()

            TOP, BOT = 54, 30
            grid_w, grid_h = cols * W, rows * H
            canvas = np.zeros((TOP + grid_h + BOT, grid_w, 3), np.uint8)
            canvas[:] = hud.BG
            for i, (serial, c) in enumerate(cams.items()):
                if c["color"] is None:
                    continue
                if color_view:
                    img = c["color"].copy()
                else:
                    img = depth_to_color(c["depth_mm"])
                img = cv2.resize(img, (W, H))
                z = int(c["depth_mm"][H // 2, W // 2]) * c["depth_scale"] * 1000.0
                hud.tag(img, (10, 10),
                        f"{serial}  USB{c['info']['usb']}  {c['fps']:.1f}fps  "
                        f"center {z:.0f}mm", hud.GREEN)
                r, q = divmod(i, cols)
                y0, x0 = TOP + r * H, q * W
                canvas[y0:y0 + H, x0:x0 + W] = img
                cv2.rectangle(canvas, (x0, y0), (x0 + W - 1, y0 + H - 1), hud.BORDER, 1)

            hud.header(canvas, "RealSense 多相机预览",
                       f"{n} 台在线 · {'彩色 RGB' if color_view else '深度 Depth'}",
                       badges=[(f"{n} 台", hud.GREEN),
                               ("彩色" if color_view else "深度", hud.ACCENT)])
            hud.footer(canvas, "q / Esc 退出    ·    d 切换彩色/深度    ·    s 保存 RGB-D 快照",
                       hud.FG_MUTED)

            if args.scale != 1.0:
                canvas = cv2.resize(
                    canvas, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)

            if args.selftest:
                out = os.path.join(DATA_DIR, "_selftest.png")
                cv2.imwrite(out, canvas)
                print(f"[selftest] 已保存 {out}")
                saved = snapshot(cams, color_view)
                for p in saved:
                    print(f"[selftest] 已保存 {p}")
                return 0

            cv2.imshow(win, canvas)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("d"):
                color_view = not color_view
            if k == ord("s"):
                for p in snapshot(cams, color_view):
                    print(f"[保存] {p}")
                snaps += 1
    except KeyboardInterrupt:
        pass
    finally:
        for c in cams.values():
            try:
                c["pipe"].stop()
            except Exception:
                pass
        cv2.destroyAllWindows()
    print(f"[退出] 本次保存 {snaps} 组快照，目录 {DATA_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
