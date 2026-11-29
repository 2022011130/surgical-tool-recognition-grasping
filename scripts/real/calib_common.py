# -*- coding: utf-8 -*-
"""三个离线标定脚本共用的几何工具（不依赖硬件/相机）。

提供：
    fit_rigid     最小二乘刚体变换（SVD / Umeyama，无缩放、无反射）
    apply_rigid   用 (R, t) 变换点集
    residuals     每对点残差（米）
    invert_rigid  求逆变换（世界 <- 基座 的反向）
    fit_plane     鲁棒平面拟合（eigh 初值 + 内点迭代）
    rotation_angle_deg  两个旋转矩阵之间的夹角（度）
    matmul / det3 / svd / eigh  线性代数封装（统一入口，便于替换后端）
    load_array    读取 .npz / .npy / .csv / .txt 里的点数据
    save_json     结果落盘（脚本默认不写文件，只有显式 --out 才调用）
"""
import json
import math

import numpy as np


def matmul(a, b):
    """矩阵乘。"""
    return np.asarray(a, dtype=float) @ np.asarray(b, dtype=float)


def det3(a):
    """3x3 行列式。"""
    return float(np.linalg.det(np.asarray(a, dtype=float)))


def svd(a):
    """返回 (U, S, Vh)，均为 numpy 数组。"""
    return np.linalg.svd(np.asarray(a, dtype=float))


def eigh(a):
    """对称矩阵特征分解，返回升序 (特征值, 特征向量列) numpy 数组。"""
    return np.linalg.eigh(np.asarray(a, dtype=float))


def fit_rigid(src, dst, allow_reflection=False):
    """求刚体变换 (R, t)，使 dst ≈ R @ src + t。

    Umeyama/SVD 最小二乘解；不做缩放。默认强制 det(R)=+1（排除镜像解）。
    相机外参必须传 ``allow_reflection=True``：相机系 (右/上/前) 相对世界是
    左手系，真实解 det(R)=-1，强行取 +1 会把结果镜像化（重投影误差也会变大）。
    """
    P = np.asarray(src, dtype=float)
    Q = np.asarray(dst, dtype=float)
    if P.shape != Q.shape or P.ndim != 2 or P.shape[1] != 3:
        raise ValueError(f"点对形状必须一致且为 (N,3)：src={P.shape} dst={Q.shape}")
    if P.shape[0] < 3:
        raise ValueError(f"至少需要 3 组点对，当前 {P.shape[0]} 组")

    centroid_p = P.mean(axis=0)
    centroid_q = Q.mean(axis=0)
    H = matmul((P - centroid_p).T, Q - centroid_q)   # 3x3 互协方差
    U, _, Vh = svd(H)
    V = Vh.T
    if allow_reflection:
        R = matmul(V, U.T)
    else:
        S = np.eye(3)
        if det3(matmul(V, U.T)) < 0:
            S[2, 2] = -1.0
        R = matmul(matmul(V, S), U.T)
    t = centroid_q - np.sum(R * centroid_p[None, :], axis=1)
    return R, t


def apply_rigid(R, t, points):
    """返回 R @ p + t（逐行点）。"""
    pts = np.asarray(points, dtype=float)
    return matmul(pts, np.asarray(R, dtype=float).T) + np.asarray(t, dtype=float)


def residuals(R, t, src, dst):
    """每对点的残差范数（米）。"""
    err = apply_rigid(R, t, src) - np.asarray(dst, dtype=float)
    return np.sqrt(np.sum(err * err, axis=1))


def invert_rigid(R, t):
    """刚体逆变换：base <- world 对应的 (R^T, -R^T t)。"""
    R = np.asarray(R, dtype=float)
    t = np.asarray(t, dtype=float)
    R_inv = R.T
    return R_inv, -np.sum(R_inv * t[None, :], axis=1)


def rotation_angle_deg(R):
    """旋转矩阵对应的转角（度），用于比较两个位姿的差异。"""
    c = (float(np.trace(np.asarray(R, dtype=float))) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def fit_plane(points, tol=0.003, iters=5):
    """鲁棒拟合平面 n·x = d（n 为单位法向且 n_z ≥ 0）。

    points 为 (N,3)。先用全部点做协方差 eigh 初值（最小特征向量为法向），
    再按 |n·x-d| ≤ tol 迭代筛内点重拟合。
    返回 (n, d, inlier_mask, abs_residuals)；内点不足 3 个时抛 ValueError。
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points 形状必须为 (N,3)，当前 {pts.shape}")
    if len(pts) < 3:
        raise ValueError(f"至少需要 3 个点，当前 {len(pts)} 个")

    def _plane_from(subset):
        center = subset.mean(axis=0)
        cov = matmul((subset - center).T, subset - center) / max(1, len(subset))
        _, vecs = eigh(cov)
        normal = vecs[:, 0]                     # 最小特征值对应的特征向量
        if normal[2] < 0:
            normal = -normal
        # 偏移用中位数而不是均值：离群点（器械/手）只占少数时中位数不会被拉偏
        proj = np.sum(subset * normal[None, :], axis=1)
        return normal, float(np.median(proj))

    normal, d = _plane_from(pts)
    mask = np.ones(len(pts), dtype=bool)
    for _ in range(max(1, int(iters))):
        mask = np.abs(np.sum(pts * normal[None, :], axis=1) - d) <= tol
        if int(mask.sum()) < 3:
            raise ValueError(f"内点不足（{int(mask.sum())} 个），检查 --tol 或点云质量")
        normal, d = _plane_from(pts[mask])

    mask = np.abs(np.sum(pts * normal[None, :], axis=1) - d) <= tol
    return normal, d, mask, np.abs(np.sum(pts * normal[None, :], axis=1) - d)


def load_array(path, key):
    """从 .npz（按 key）/ .npy / .csv / .txt 读取数组。"""
    lower = path.lower()
    if lower.endswith(".npz"):
        with np.load(path) as data:
            if key not in data:
                raise KeyError(f"{path} 中没有 '{key}'，可用键: {list(data.keys())}")
            return np.asarray(data[key], dtype=float)
    if lower.endswith(".npy"):
        return np.asarray(np.load(path), dtype=float)
    if lower.endswith(".csv"):
        return np.loadtxt(path, delimiter=",", dtype=float)
    return np.loadtxt(path, dtype=float)


def save_json(path, payload):
    """把结果写成 UTF-8 JSON（保留缩进，便于人工检查）。"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def euler_rot(rx, ry, rz):
    """RPY（弧度）-> 旋转矩阵（Rz @ Ry @ Rx，走 torch）。"""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return matmul(matmul(Rz, Ry), Rx)
