# -*- coding: utf-8 -*-
"""相机参数配置（仿真默认值 + 真实相机接入）

配置优先级：环境变量 CAMERA_CONFIG > 项目根 config/camera.json > 内置默认。
内置默认与 perception.py 原先的硬编码值逐位一致，不配置时行为完全不变。

JSON 字段（全部可选，缺省即用内置默认）：
  eye / target / up   相机外参（世界坐标）
  fov_y               垂直视场角（度），未给 fx/fy 时用于推焦距
  width / height      图像分辨率
  near / far          深度裁剪范围（米）
  fx / fy             真实相机像素焦距（优先于 fov_y）
  cx / cy             主点像素坐标（去畸变用，默认图像中心）
  k1 / k2             径向畸变系数（非零时离线入口可按内参去畸变）
"""
import json
import math
import os

import cv2
import numpy as np

# 项目根（core/ 的上一层），配置文件在根目录 config/camera.json
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(_ROOT, "config", "camera.json")

# 内置默认：与原 perception.py 顶层硬编码一致
DEFAULTS = {
    "eye": [0.72, 0.50, 1.10],
    "target": [0.50, 0.50, 0.15],
    "up": [0.0, 1.0, 0.0],
    "fov_y": 55.0,
    "width": 640,
    "height": 480,
    "near": 0.05,
    "far": 3.0,
    "fx": None,
    "fy": None,
    "cx": None,
    "cy": None,
    "k1": 0.0,
    "k2": 0.0,
}


def resolve_path(path=None):
    """按优先级解析配置路径：显式 path > 环境变量 > 项目根 config/camera.json。"""
    if path:
        return path
    env = os.environ.get("CAMERA_CONFIG")
    if env:
        return env
    return DEFAULT_PATH if os.path.exists(DEFAULT_PATH) else None


def _merge(raw):
    """JSON 原始字段合并到默认值上（只覆盖出现的字段）。"""
    cfg = dict(DEFAULTS)
    for key in DEFAULTS:
        if key not in raw or raw[key] is None:
            continue
        val = raw[key]
        if key in ("eye", "target", "up"):
            cfg[key] = [float(v) for v in val]
        elif key in ("width", "height"):
            cfg[key] = int(val)
        else:
            cfg[key] = float(val)
    return cfg


def load(path=None):
    """读取配置，返回 (cfg, source)；source 为配置文件绝对路径或 'default'。"""
    p = resolve_path(path)
    if not p:
        return _merge({}), "default"
    if not os.path.exists(p):
        raise FileNotFoundError(f"相机配置文件不存在: {p}")
    with open(p, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return _merge(raw), os.path.abspath(p)


CFG, SOURCE = load()
EYE = CFG["eye"]
TARGET = CFG["target"]
UP = CFG["up"]
FOV_Y = CFG["fov_y"]
WIDTH = CFG["width"]
HEIGHT = CFG["height"]
NEAR = CFG["near"]
FAR = CFG["far"]
FX = CFG["fx"]
FY = CFG["fy"]
CX = CFG["cx"]
CY = CFG["cy"]
K1 = CFG["k1"]
K2 = CFG["k2"]


def reload(path=None):
    """重新读取配置并覆盖模块级常量，改 camera.json 后不必重启进程。

    perception 里另有同名副本，需同时调用 perception.reload_camera()。
    """
    global CFG, SOURCE, EYE, TARGET, UP, FOV_Y, WIDTH, HEIGHT, NEAR, FAR
    global FX, FY, CX, CY, K1, K2
    cfg, src = load(path)
    CFG, SOURCE = cfg, src
    EYE, TARGET, UP = cfg["eye"], cfg["target"], cfg["up"]
    FOV_Y, WIDTH, HEIGHT = cfg["fov_y"], cfg["width"], cfg["height"]
    NEAR, FAR = cfg["near"], cfg["far"]
    FX, FY, CX, CY = cfg["fx"], cfg["fy"], cfg["cx"], cfg["cy"]
    K1, K2 = cfg["k1"], cfg["k2"]
    return cfg


def list_cameras():
    """枚举已连接的 RealSense 设备：[(serial, name)]；SDK 不可用时返回 []。"""
    try:
        import pyrealsense2 as rs
    except Exception:
        return []
    out = []
    try:
        for dev in rs.context().query_devices():
            out.append((dev.get_info(rs.camera_info.serial_number),
                        dev.get_info(rs.camera_info.name)))
    except Exception:
        pass
    return out


def focal(width=None, height=None):
    """(fx, fy)：配置了 fx/fy 时优先使用，否则按 fov_y 推算（与 perception._focal 一致）。"""
    h = HEIGHT if height is None else height
    if FX is not None or FY is not None:
        fx = FX if FX is not None else FY
        fy = FY if FY is not None else FX
        return float(fx), float(fy)
    f = (h / 2.0) / math.tan(math.radians(FOV_Y / 2.0))
    return f, f


def principal_point(width=None, height=None):
    """(cx, cy)：主点未配置时取图像中心。"""
    w = WIDTH if width is None else width
    h = HEIGHT if height is None else height
    cx = CX if CX is not None else w / 2.0
    cy = CY if CY is not None else h / 2.0
    return float(cx), float(cy)


def intrinsics(width=None, height=None):
    """3x3 内参矩阵（去畸变用）；主点未配置时取图像中心。"""
    w = WIDTH if width is None else width
    h = HEIGHT if height is None else height
    fx, fy = focal(w, h)
    cx, cy = principal_point(w, h)
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], np.float64)


def undistort(rgb, depth=None):
    """按 k1/k2 去畸变（离线入口用）；未配置畸变时原样返回。
    注意：在线仿真路径不调用此函数。"""
    if not (K1 or K2):
        return rgb, depth
    h, w = rgb.shape[:2]
    K = intrinsics(w, h)
    dist = np.array([K1, K2, 0.0, 0.0, 0.0], np.float64)
    rgb_u = cv2.undistort(np.asarray(rgb), K, dist)
    depth_u = None if depth is None else cv2.undistort(np.asarray(depth, np.float32), K, dist)
    return rgb_u, depth_u


class RealSenseSource(object):
    """Intel RealSense 采集封装，对外只给 (RGB uint8, 米制深度 float32)。

    在这里统一做两件容易出错的事：
      * 彩色流 BGR -> RGB（perception 全链路按 RGB 处理，直接喂 BGR 会让 HSV
        阈值和分割网络通道错位）
      * 深度按 depth_scale 换成米
    内参直接从设备读取，D435 的 cy 比图像中心偏下 8~16px，不能按中心假定。
    """

    def __init__(self, serial=None, width=None, height=None, fps=30):
        self.serial = serial
        self.width = int(width or WIDTH)
        self.height = int(height or HEIGHT)
        self.fps = int(fps)
        self._rs = None
        self._pipe = None
        self.depth_scale = 0.001
        self.color_intrinsics = None

    def start(self):
        """启动取流，返回彩色内参 dict(fx, fy, cx, cy)。"""
        import pyrealsense2 as rs
        self._rs = rs
        cfg = rs.config()
        if self.serial:
            cfg.enable_device(self.serial)
        cfg.enable_stream(rs.stream.depth, self.width, self.height,
                          rs.format.z16, self.fps)
        cfg.enable_stream(rs.stream.color, self.width, self.height,
                          rs.format.bgr8, self.fps)
        self._pipe = rs.pipeline()
        prof = self._pipe.start(cfg)
        # 深度对齐到彩色：D435 深度 fx≈389、彩色 fx≈605，不对齐就用彩色内参
        # 反投影深度会系统性偏移（越靠边越严重）。
        self._align = rs.align(rs.stream.color)
        self.depth_scale = prof.get_device().first_depth_sensor().get_depth_scale()
        ci = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.color_intrinsics = {"fx": ci.fx, "fy": ci.fy, "cx": ci.ppx, "cy": ci.ppy}
        return self.color_intrinsics

    def grab(self):
        """返回 (RGB uint8[H,W,3], 深度 float32[H,W] 米)。"""
        if self._pipe is None:
            raise RuntimeError("RealSenseSource 未启动：先调用 start()")
        fs = self._pipe.wait_for_frames()
        fs = self._align.process(fs)
        color = np.asanyarray(fs.get_color_frame().get_data())
        depth = (np.asanyarray(fs.get_depth_frame().get_data()).astype(np.float32)
                 * self.depth_scale)
        return cv2.cvtColor(color, cv2.COLOR_BGR2RGB), depth

    def stop(self):
        if self._pipe is not None:
            try:
                self._pipe.stop()
            except Exception:
                pass
            self._pipe = None


# ---------------- 真机外参：标定结果优先，回退 camera.json ----------------
CALIB_PATH = os.path.join(_ROOT, "config", "calibration.json")


def load_calibration(path=None):
    """读取真机标定汇总（默认 config/calibration.json）；文件不存在返回 None。"""
    p = path or CALIB_PATH
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def extrinsics_from_pose(eye, target, up):
    """eye/target/up -> (R, t)。R 三列依次为相机 x(右)/y(上)/z(前)，t 为光心位置。"""
    eye = np.asarray(eye, dtype=float).reshape(3)
    fwd = np.asarray(target, dtype=float).reshape(3) - eye
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, np.asarray(up, dtype=float).reshape(3))
    right = right / np.linalg.norm(right)
    return np.column_stack([right, np.cross(right, fwd), fwd]), eye


def real_extrinsics(path=None):
    """真机相机外参：config/calibration.json 完成标定则优先，否则回退 camera.json。

    判定「完成标定」需同时满足：``_status == "done"`` 且 rotation/translation 非空。
    返回 ``((R, t), source)``，source 为 ``calibration`` / ``camera.json`` / ``default``。
    """
    data = load_calibration(path)
    if data:
        ce = data.get("camera_extrinsics") or {}
        rot, trans = ce.get("rotation"), ce.get("translation")
        status = str(data.get("_status", "")).strip().lower()
        if status == "done" and rot is not None and trans is not None:
            return (np.asarray(rot, dtype=float).reshape(3, 3),
                    np.asarray(trans, dtype=float).reshape(3)), "calibration"
    R, t = extrinsics_from_pose(EYE, TARGET, UP)
    return (R, t), ("camera.json" if SOURCE != "default" else "default")
