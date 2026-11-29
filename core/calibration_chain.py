# -*- coding: utf-8 -*-
"""识别点 → 机械臂基座坐标 的端到端标定变换链（离线，无硬件依赖）。

三个求解器（scripts/real/calib_camera_extrinsics.py / calib_table_plane.py /
calib_base_alignment.py）各自产出标定参数并写入 config/calibration.json；
本模块把其中两节（相机外参 + 基座对齐）串成抓取真正需要的链：

    像素(u,v)+深度z --内参--> 相机系点 --world<-camera--> 世界系点
                     --base<-world--> 机械臂基座系点

坐标约定（与 scripts/real/calib_common.py 一致）：
  相机系 (x 右 / y 上 / z 前)，相对世界是左手系，故 world<-camera 的 det(R)=-1。
  world = R_wc @ cam + t_wc   （R_wc 三列 = right/up/forward，t_wc = 光心世界位置）
  world = R_wb @ base + t_wb  （基座对齐正变换）
  base  = R_bw @ world + t_bw （上式的逆，calibration.json 里 base_from_world 字段）

本模块只做"已标定参数的组合变换 + 端到端自测"，不重复求解器。
"""
import math

import numpy as np

__all__ = [
    "CalibrationChain",
    "camera_points_from_pixels",
    "apply_rigid",
    "invert_rigid",
]


def apply_rigid(R, t, points):
    """逐行点 p -> R @ p + t。"""
    pts = np.asarray(points, dtype=float)
    return pts @ np.asarray(R, dtype=float).T + np.asarray(t, dtype=float)


def invert_rigid(R, t):
    """刚体逆变换 (R^T, -R^T t)。"""
    R = np.asarray(R, dtype=float)
    t = np.asarray(t, dtype=float)
    Ri = R.T
    return Ri, -(Ri @ t)


def camera_points_from_pixels(pixels, depth, intrinsics):
    """像素 + 相机前向深度 -> 相机系 3D 点（x 右 / y 上 / z 前）。

    与 scripts/real/calib_camera_extrinsics.camera_points_from_pixels 同公式；
    这里自包含以便 core 独立可测。intrinsics = (fx, fy, cx, cy)。
    """
    fx, fy, cx, cy = [float(v) for v in intrinsics]
    pix = np.asarray(pixels, dtype=float).reshape(-1, 2)
    z = np.asarray(depth, dtype=float).reshape(-1)
    if len(pix) != len(z):
        raise ValueError(f"pixels({len(pix)}) 与 depth({len(z)}) 数量不一致")
    if np.any(z <= 0):
        raise ValueError("depth 必须为正（相机前向深度，米）")
    xc = (pix[:, 0] - cx) / fx * z
    yc = -(pix[:, 1] - cy) / fy * z
    return np.column_stack([xc, yc, z])


def _as_rt(rotation, translation, name):
    if rotation is None or translation is None:
        raise ValueError(f"标定未完成：{name} 的 rotation/translation 为空，"
                         f"请先运行对应 calib 脚本并填入 config/calibration.json")
    return np.asarray(rotation, dtype=float), np.asarray(translation, dtype=float)


class CalibrationChain(object):
    """相机外参 + 基座对齐的组合，把识别点换算到机械臂基座系。"""

    def __init__(self, R_wc, t_wc, R_wb, t_wb, intrinsics):
        self.R_wc, self.t_wc = _as_rt(R_wc, t_wc, "camera_extrinsics")
        self.R_wb, self.t_wb = _as_rt(R_wb, t_wb, "base_alignment(world_from_base)")
        self.R_bw, self.t_bw = invert_rigid(self.R_wb, self.t_wb)
        self.intrinsics = tuple(float(v) for v in intrinsics)

    @classmethod
    def from_dict(cls, cal):
        """从 config/calibration.json 的结构构造；缺字段即视为未标定。"""
        cam = cal.get("camera_extrinsics", {})
        base = cal.get("base_alignment", {})
        intr = cam.get("intrinsics", {})
        R_wc, t_wc = _as_rt(cam.get("rotation"), cam.get("translation"),
                            "camera_extrinsics")
        # base_from_world 若已填则直接用，否则用 world_from_base 的逆。
        if base.get("rotation_world_from_base") is not None:
            R_wb = np.asarray(base["rotation_world_from_base"], dtype=float)
            t_wb = np.asarray(base["translation_world_from_base"], dtype=float)
        elif base.get("rotation_base_from_world") is not None:
            R_bw = np.asarray(base["rotation_base_from_world"], dtype=float)
            t_bw = np.asarray(base["translation_base_from_world"], dtype=float)
            R_wb, t_wb = invert_rigid(R_bw, t_bw)
        else:
            raise ValueError("标定未完成：base_alignment 为空")
        intrinsics = (intr.get("fx"), intr.get("fy"),
                      intr.get("cx"), intr.get("cy"))
        if any(v is None for v in intrinsics):
            raise ValueError("标定未完成：camera_extrinsics.intrinsics 为空")
        return cls(R_wc, t_wc, R_wb, t_wb, intrinsics)

    def pixel_depth_to_world(self, pixels, depth):
        cam = camera_points_from_pixels(pixels, depth, self.intrinsics)
        return apply_rigid(self.R_wc, self.t_wc, cam)

    def pixel_depth_to_base(self, pixels, depth):
        """识别点（像素+深度）-> 机械臂基座系 3D 点 (N,3)，单位米。"""
        world = self.pixel_depth_to_world(pixels, depth)
        return apply_rigid(self.R_bw, self.t_bw, world)


def _euler_rot(rx, ry, rz):
    """本模块自测用的欧拉角旋转（与 calib_common.euler_rot 同约定 ZYX）。"""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def selftest():
    """合成真值，验证 识别点->基座 端到端误差 < 1mm，且未标定会报错。"""
    print("[selftest] 合成外参+基座对齐，验证 识别点→基座 端到端误差 < 1mm ...")
    intr = (600.0, 600.0, 320.0, 240.0)
    # world<-camera：左手系 det=-1
    R_wc = _euler_rot(math.pi + math.radians(3), math.radians(-6),
                      math.radians(12)) @ np.diag([1.0, -1.0, 1.0])
    t_wc = np.array([0.68, 0.50, 1.08])
    # world<-base：正常右手系 det=+1
    R_wb = _euler_rot(math.radians(-4), math.radians(7), math.radians(25))
    t_wb = np.array([0.42, 0.51, 0.08])
    chain = CalibrationChain(R_wc, t_wc, R_wb, t_wb, intr)

    rng = np.random.default_rng(7)
    base_true = rng.uniform([0.05, 0.05, 0.12], [0.45, 0.35, 0.40], size=(20, 3))
    # 正算：基座->世界->相机->像素，模拟感知输出
    world = apply_rigid(R_wb, t_wb, base_true)
    R_cw, t_cw = invert_rigid(R_wc, t_wc)
    cam = apply_rigid(R_cw, t_cw, world)
    fx, fy, cx, cy = intr
    pixels = np.column_stack([fx * cam[:, 0] / cam[:, 2] + cx,
                              -fy * cam[:, 1] / cam[:, 2] + cy])
    depth = cam[:, 2]

    base_est = chain.pixel_depth_to_base(pixels, depth)
    err = np.linalg.norm(base_est - base_true, axis=1)
    max_mm = float(err.max() * 1000.0)
    print(f"  点对={len(base_true)}  端到端最大误差={max_mm:.6f} mm")

    # 未标定（模板全 null）必须报错，不能假装已标定
    import json, os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "config", "calibration.json"), encoding="utf-8") as f:
        template = json.load(f)
    unfilled_blocked = False
    try:
        CalibrationChain.from_dict(template)
    except ValueError:
        unfilled_blocked = True
    print(f"  未标定模板被正确拒绝：{unfilled_blocked}")

    ok = max_mm < 1.0 and unfilled_blocked
    print("[selftest] " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(selftest())
