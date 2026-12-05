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

固定相机部分做已标定参数的组合变换 + 端到端自测；随臂相机部分提供
眼在手上标定与像素到基座的纯变换，均无硬件依赖。
"""
import math

import numpy as np

__all__ = [
    "CalibrationChain",
    "camera_points_from_pixels",
    "apply_rigid",
    "invert_rigid",
    "solve_eye_in_hand",
    "wrist_pixels_to_base",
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


def _validated_transform(T, name):
    """校验右手刚体齐次矩阵，返回独立的 float64 数组。"""
    T = np.asarray(T, dtype=float)
    if T.shape != (4, 4):
        raise ValueError(f"{name} 必须为 4x4，实际 {T.shape}")
    if not np.all(np.isfinite(T)):
        raise ValueError(f"{name} 含 NaN/Inf")
    if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError(f"{name} 最后一行必须为 [0,0,0,1]")
    R = T[:3, :3]
    if (not np.allclose(R.T @ R, np.eye(3), atol=1e-5)
            or not math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1e-5)):
        raise ValueError(f"{name} 的旋转块必须是右手正交旋转矩阵")
    return T.copy()


def _solve_handeye_numpy(R_gripper2base, t_gripper2base,
                         R_target2cam, t_target2cam):
    """AX=XB 的线性后备求解：Kronecker/SVD 求旋转，再最小二乘求平移。

    用于精简 OpenCV 构建缺少 calibrateHandEye 的环境。输入与 OpenCV 相同，
    返回相机->夹爪的 R,t。正式现场标定仍应同时报告残差并人工复核。
    """
    rows_r, rows_t = [], []
    n = len(R_gripper2base)
    for j in range(n):
        Rgj, tgj = R_gripper2base[j], np.asarray(t_gripper2base[j]).reshape(3)
        Rcj, tcj = R_target2cam[j], np.asarray(t_target2cam[j]).reshape(3)
        for i in range(n):
            if i == j:
                continue
            Rgi, tgi = R_gripper2base[i], np.asarray(t_gripper2base[i]).reshape(3)
            Rci, tci = R_target2cam[i], np.asarray(t_target2cam[i]).reshape(3)
            # G_j^-1 G_i X = X C_j C_i^-1（固定标定板约束）
            Ra = Rgj.T @ Rgi
            ta = Rgj.T @ (tgi - tgj)
            Rb = Rcj @ Rci.T
            tb = tcj - Rb @ tci
            rows_r.append(np.kron(np.eye(3), Ra) - np.kron(Rb.T, np.eye(3)))
            rows_t.append(Ra - np.eye(3))
    M = np.concatenate(rows_r, axis=0)
    _, _, vt = np.linalg.svd(M, full_matrices=False)
    raw = vt[-1].reshape((3, 3), order="F")
    if np.linalg.det(raw) < 0:
        raw = -raw
    u, _, rv = np.linalg.svd(raw)
    R = u @ rv
    if np.linalg.det(R) < 0:
        raise ValueError("手眼标定后备求解未得到有效旋转")

    rhs = []
    for j in range(n):
        Rgj, tgj = R_gripper2base[j], np.asarray(t_gripper2base[j]).reshape(3)
        Rcj, tcj = R_target2cam[j], np.asarray(t_target2cam[j]).reshape(3)
        for i in range(n):
            if i == j:
                continue
            Rgi, tgi = R_gripper2base[i], np.asarray(t_gripper2base[i]).reshape(3)
            Rci, tci = R_target2cam[i], np.asarray(t_target2cam[i]).reshape(3)
            Ra = Rgj.T @ Rgi
            ta = Rgj.T @ (tgi - tgj)
            Rb = Rcj @ Rci.T
            tb = tcj - Rb @ tci
            rhs.append(R @ tb - ta)
    t = np.linalg.lstsq(np.concatenate(rows_t, axis=0),
                        np.concatenate(rhs), rcond=None)[0]
    if not np.all(np.isfinite(t)):
        raise ValueError("手眼标定后备求解得到非有限平移")
    return R, t.reshape(3, 1)


def solve_eye_in_hand(gripper_from_base_poses, camera_from_target_poses):
    """用 ``cv2.calibrateHandEye`` 求眼在手上的 ``T_gripper_camera``。

    所有齐次矩阵采用 T_目标_源 记法，平移单位为米：
      gripper_from_base_poses: T_gripper_base，基座系点 -> 夹爪系；
      camera_from_target_poses: T_camera_target，固定标定板系点 -> 相机系；
      返回 T_gripper_camera，相机系点 -> 夹爪系，即 OpenCV cam2gripper。

    至少提供 3 组同步位姿，且夹爪姿态必须有旋转变化；只平移无法求解。
    相机系使用本模块统一的 x 右 / y 上 / z 前约定。输入矩阵形状、有限数、
    旋转正交性和求解输出都会校验，异常以 ValueError 明确报告。
    """
    gripper_from_base = [
        _validated_transform(T, f"gripper_from_base_poses[{i}]")
        for i, T in enumerate(gripper_from_base_poses)
    ]
    camera_from_target = [
        _validated_transform(T, f"camera_from_target_poses[{i}]")
        for i, T in enumerate(camera_from_target_poses)
    ]
    if len(gripper_from_base) != len(camera_from_target):
        raise ValueError("手眼标定两组位姿数量不一致")
    if len(gripper_from_base) < 3:
        raise ValueError("手眼标定至少需要 3 组有位姿旋转变化的同步样本")

    rotations = [T[:3, :3] for T in gripper_from_base]
    max_rotation = 0.0
    for i in range(len(rotations)):
        for j in range(i + 1, len(rotations)):
            relative = rotations[i].T @ rotations[j]
            cosine = min(1.0, max(-1.0, (float(np.trace(relative)) - 1.0) / 2.0))
            max_rotation = max(max_rotation, math.acos(cosine))
    if max_rotation <= 1e-6:
        raise ValueError("手眼标定样本只有平移或旋转变化不足，无法可靠求解")

    # OpenCV 第一个输入是 gripper2base，恰为 T_gripper_base 的逆；
    # 第二个输入 target2cam 与 T_camera_target 相同。
    R_gripper2base, t_gripper2base = [], []
    for T in gripper_from_base:
        R, t = invert_rigid(T[:3, :3], T[:3, 3])
        R_gripper2base.append(R)
        t_gripper2base.append(t.reshape(3, 1))
    R_target2cam = [T[:3, :3] for T in camera_from_target]
    t_target2cam = [T[:3, 3].reshape(3, 1) for T in camera_from_target]

    try:
        import cv2
    except ImportError as err:
        raise ImportError("solve_eye_in_hand 需要 opencv-python") from err
    calibrate_hand_eye = getattr(cv2, "calibrateHandEye", None)
    method = getattr(cv2, "CALIB_HAND_EYE_TSAI", None)
    if calibrate_hand_eye is None or method is None:
        R_cam2gripper, t_cam2gripper = _solve_handeye_numpy(
            R_gripper2base, t_gripper2base, R_target2cam, t_target2cam)
    else:
        try:
            R_cam2gripper, t_cam2gripper = calibrate_hand_eye(
                R_gripper2base, t_gripper2base, R_target2cam, t_target2cam,
                method=method)
        except cv2.error as err:
            raise ValueError(f"OpenCV 手眼标定失败：{err}") from err
    T_gripper_camera = np.eye(4, dtype=float)
    T_gripper_camera[:3, :3] = R_cam2gripper
    T_gripper_camera[:3, 3] = np.asarray(t_cam2gripper, dtype=float).reshape(3)
    return _validated_transform(T_gripper_camera, "T_gripper_camera")


def wrist_pixels_to_base(pixels, depth, intrinsics, T_base_gripper,
                         T_gripper_camera):
    """腕部相机像素+深度 -> 基座系点 (N,3)，只做刚体变换，单位米。

    ``pixels`` 为 (u,v)，``depth`` 是相机前向 z（不是欧氏距离），
    ``intrinsics=(fx,fy,cx,cy)``。依次应用相机->夹爪、夹爪->基座：
    ``p_base = T_base_gripper @ T_gripper_camera @ p_camera``。
    """
    T_base_gripper = _validated_transform(T_base_gripper, "T_base_gripper")
    T_gripper_camera = _validated_transform(T_gripper_camera, "T_gripper_camera")
    cam = camera_points_from_pixels(pixels, depth, intrinsics)
    T_base_camera = T_base_gripper @ T_gripper_camera
    return apply_rigid(T_base_camera[:3, :3], T_base_camera[:3, 3], cam)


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

    # 用独立 fixture 验证未标定输入会被拒绝，不依赖现场标定文件的完成状态。
    template = {
        "_status": "unfilled",
        "camera_extrinsics": {"rotation": None, "translation": None},
        "base_alignment": {},
    }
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
