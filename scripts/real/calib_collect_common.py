# -*- coding: utf-8 -*-
"""三个现场标定采集脚本共用的小工具（相机取流、点击取样、外参读取）。

与 calib_common.py 的区别：这里允许依赖硬件（RealSense），并提供交互窗口的
点击/深度取样；几何求解仍全部在 calib_common.py，采集脚本不重复实现公式。
"""
import json
import os
import sys

import cv2
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core import camera  # noqa: E402
from calib_common import apply_rigid  # noqa: E402
from calib_camera_extrinsics import camera_points_from_pixels  # noqa: E402

DEPTH_MIN_M = 0.10
DEPTH_MAX_M = 2.00
PATCH_HALF = 2   # 5x5 取中值，抗深度空洞/噪点


def open_camera(serial=None):
    """启动 RealSense，返回 (src, intrinsics)；失败给出可操作的提示。"""
    src = camera.RealSenseSource(serial=serial)
    try:
        intr = src.start()
    except Exception as exc:
        raise SystemExit(
            f"❌ RealSense 启动失败: {type(exc).__name__}: {exc}\n"
            "   请确认：相机插在 USB3 口、未被其它程序占用（rs_viewer / real_detect 等）")
    print(f"✓ RealSense 已启动  SN={src.serial or 'auto'}  "
          f"{src.width}x{src.height}  fx={intr['fx']:.1f} fy={intr['fy']:.1f}")
    return src, intr


def load_world_from_camera(ext_json=None):
    """读 world <- camera 外参：优先 --ext-json（求解器输出），其次
    config/calibration.json 的 camera_extrinsics（须 _status=done）。"""
    calib = camera.load_calibration()
    if ext_json:
        with open(ext_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        R = np.asarray(data["rotation"], dtype=float)
        t = np.asarray(data["translation"], dtype=float)
        return R, t, f"--ext-json {ext_json}"
    if calib and str(calib.get("_status", "")).lower() == "done":
        cam = calib.get("camera_extrinsics") or {}
        if cam.get("rotation") and cam.get("translation"):
            R = np.asarray(cam["rotation"], dtype=float)
            t = np.asarray(cam["translation"], dtype=float)
            return R, t, "config/calibration.json"
    raise SystemExit(
        "❌ 尚无可用相机外参：本步骤依赖外参先把像素+深度换算成世界坐标。\n"
        "   先完成外参标定并把结果写进 config/calibration.json（_status=done），\n"
        "   或用 --ext-json 指定 calib_camera_extrinsics.py --out 的结果文件")


def sample_depth(depth, u, v, half=PATCH_HALF):
    """(u, v) 处 (2*half+1)^2 邻域的有效深度中值（米）；无有效值返回 None。"""
    h, w = depth.shape[:2]
    u, v = int(round(u)), int(round(v))
    if not (0 <= u < w and 0 <= v < h):
        return None
    patch = depth[max(0, v - half):v + half + 1, max(0, u - half):u + half + 1]
    valid = patch[(patch > DEPTH_MIN_M) & (patch < DEPTH_MAX_M)]
    return float(np.median(valid)) if valid.size else None


def pixel_to_camera(intr, u, v, z):
    """像素 + 前向深度 -> 相机系 3D 点 (x 右 / y 上 / z 前)。"""
    return camera_points_from_pixels(np.array([[u, v]], float),
                                     np.array([z]), intr)[0]


def camera_to_world(R, t, cam_xyz):
    """相机系单点 -> 世界系。"""
    return apply_rigid(R, t, np.asarray(cam_xyz, float).reshape(1, 3))[0]


class ClickPicker(object):
    """OpenCV 窗口点击取样：wait_click() 阻塞到用户点一下或按 q 放弃。"""

    def __init__(self, window):
        self.window = window
        self._click = None
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window, self._on_mouse)

    def _on_mouse(self, event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self._click = (x, y)

    def wait_click(self, grab, overlay=None):
        """grab() 取帧显示，直到点击；返回 ((u, v), rgb, depth) 或 None（q/Esc）。"""
        self._click = None
        while True:
            try:
                rgb, depth = grab()
            except Exception as exc:
                print(f"⚠️ grab 失败: {exc}")
                continue
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if overlay is not None:
                overlay(frame)
            cv2.imshow(self.window, frame)
            if self._click is not None:
                uv, self._click = self._click, None
                return uv, rgb, depth
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                return None

    def close(self):
        cv2.destroyWindow(self.window)


def read_points_file(path):
    """读取预定义世界点 CSV/TXT（每行 x,y,z，米），返回 list[(x,y,z)]。"""
    pts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            vals = [float(v) for v in line.replace(";", ",").split(",")]
            if len(vals) != 3:
                raise SystemExit(f"❌ {path} 行格式应为 x,y,z：{line!r}")
            pts.append(tuple(vals))
    return pts


def prompt_point(idx):
    """控制台输入一个世界坐标（米，x y z 空格分隔）；空行取消。"""
    raw = input(f"  第 {idx} 点世界坐标（米，x y z，回车取消）: ").strip()
    if not raw:
        return None
    vals = [float(v) for v in raw.replace(",", " ").split()]
    if len(vals) != 3:
        print("  ⚠️ 需要 3 个数，重新输入")
        return prompt_point(idx)
    return tuple(vals)


def save_npz(path, **arrays):
    """覆盖式落盘（采集脚本每记一点都保存，崩溃不丢数据）。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, **arrays)
