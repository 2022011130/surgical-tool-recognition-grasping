# -*- coding: utf-8 -*-
"""RGB-D 视觉识别模块

原则：只使用相机渲染出来的 RGB + 深度图，不读取 PyBullet 里的物体句柄/真值位姿。
流程：拍摄 -> 逐像素类别（分割网络，默认）/ 颜色分割 -> 连通域 ->
      二维中心 + 深度反投影 -> 三维位置 -> PCA 估计长轴 -> 输出掩码

两种器械识别来源（环境变量 SEG_SOURCE 切换）：
  net   RGB-D 分割网络（seg_net.py），训练时颜色已随机化，不依赖器械色标
  color 颜色分割（需要器械带色标，适合快速对照）

真机替换点（保持函数签名不变）：
  capture() 换成 RealSense / 海康 相机的取图；其余流程不用改
"""
import math
import os

import cv2
import numpy as np
import pybullet as p

from core import camera

DEBUG = os.environ.get("PERCEPTION_DEBUG") == "1"

# ---------------- 相机参数（外参 + 内参，取自 camera 模块） ----------------
# 默认值与原先硬编码逐位一致；换真实相机时用 CAMERA_CONFIG 指定 JSON 即可，无需改代码
CAM_EYE = camera.EYE
CAM_TARGET = camera.TARGET
CAM_UP = camera.UP
FOV_Y = camera.FOV_Y
IMG_W, IMG_H = camera.WIDTH, camera.HEIGHT


def reload_camera():
    """重新读取 camera.json 并同步本模块的相机常量（改配置后调用即可生效）。"""
    global CAM_EYE, CAM_TARGET, CAM_UP, FOV_Y, IMG_W, IMG_H, NEAR, FAR
    camera.reload()
    CAM_EYE = camera.EYE
    CAM_TARGET = camera.TARGET
    CAM_UP = camera.UP
    FOV_Y = camera.FOV_Y
    IMG_W, IMG_H = camera.WIDTH, camera.HEIGHT
    NEAR, FAR = camera.NEAR, camera.FAR
    return camera.CFG
NEAR, FAR = camera.NEAR, camera.FAR

# 器械识别来源：color = 颜色分割（仿真里 A/B 档器械都有区分色标，实测最稳）
#               net   = RGB-D 分割网络（为真机金属器械准备，需真实相机数据做域自适应）
# 注意：B 档分割网络（seg_net_b.pt）会把握把相近的镊子/手术刀混淆，端到端验收失败，
# 因此仿真默认用 color；换真机时用 SEG_SOURCE=net 并补充真实数据。
# 自动默认：ARM_BACKEND=real 时自动选 net，否则选 color，避免真机忘记设置 SEG_SOURCE 导致金属全漏检。
_DEFAULT_SEG = "net" if os.environ.get("ARM_BACKEND", "").lower() == "real" else "color"
SEG_SOURCE = os.environ.get("SEG_SOURCE", _DEFAULT_SEG)
SEG_CLASSES = {1: "scalpel", 2: "hemostat", 3: "forceps"}   # 与 seg_net 类别号一致

# ---------------- 颜色分割阈值（HSV，OpenCV 口径 H:0-180） ----------------
# 工具采用色标区分（真实手术器械也常用颜色编码手柄）：
#   手术刀 暗钢   H≈120 S≈27  V≈114
#   止血钳 蓝色柄 H≈110 S≈150
#   镊子   金色   H≈42(实测 B 档 0.72/0.62/0.38 → H≈42.3)  S≈120
#   绿色手术单/托架 H≈73 S≈154 → 与以上三类都不重叠
GRAY_LO, GRAY_HI = (0, 0, 55), (180, 45, 255)      # 暗钢（手术刀）
BLUE_LO, BLUE_HI = (100, 60, 40), (130, 255, 255)  # 蓝色柄（止血钳）
# 金色上限留在 42 会漏掉 B 档金色（H≈42.3），放宽到 50 且仍远离手术单绿(H≈73)；
# V 下限从 110 降到 70：器械侧面被遮挡/背光时会变暗，过严会把细长镊子切成碎片
GOLD_LO, GOLD_HI = (18, 45, 70), (50, 225, 255)   # 金色（镊子）
MIN_BLOB_AREA = 300    # 像素，过滤噪点（分割网络用，网络掩膜通常更完整）
# 颜色分割的器械投影只有 300~450px，开运算后细长器械常跌破 300 被静默丢弃，
# 单独放宽；后续还有 z 门限、长度 50~350mm、位姿与宽度校验兜底。
COLOR_MIN_AREA = 120

# 按类别色标分别做连通域：若先把"非绿布"像素合成一张掩膜再分类，
# 相邻的不同颜色器械会粘成一块，整块被投成同一类（实测止血钳+镊子合并成 859px 镊子）
CLASS_COLORS = (
    ("scalpel", GRAY_LO, GRAY_HI),
    ("hemostat", BLUE_LO, BLUE_HI),
    ("forceps", GOLD_LO, GOLD_HI),
)
MIN_LENGTH = 0.05      # 米，短于此视为噪点
MAX_LENGTH = 0.35      # 米，长于此视为背景/地面
MAX_SINGLE_LEN = 0.20  # 米，单件器械最长约 0.17m；超过说明两件粘在一起，需拆分
MIN_CONF = 0.80        # 分割网络平均类别置信度下限：背景误检普遍低于真实器械
Z_RANGE = (0.160, 0.300)  # 米，工具上表面高度范围（桌面0.150、托架顶0.170）
# 工作区域（世界坐标），排除机械臂等非目标物体
ROI_X = (0.20, 0.80)
ROI_Y = (0.18, 0.82)


# ---------------- 真实相机接入（默认不启用，仿真行为不变） ----------------
# fn() 须返回 (RGB uint8[H,W,3], 深度 float32[H,W] 米)。注意是 RGB，不是 BGR。
_REAL_SOURCE = None
# (eye, right, up, fwd)：世界系下的相机位姿，相机约定 x 右 / y 上 / z 前
_REAL_BASIS = None


def set_source(fn):
    """接入真实 RGB-D 源；fn() 返回 (RGB uint8, 米制深度 float32)。

    接入后 capture() 不再走 PyBullet 渲染，内参改用 camera 配置（fx/fy/cx/cy），
    并且必须再调用 set_extrinsics()，否则反投影会直接报错而不是算错。
    """
    global _REAL_SOURCE
    _REAL_SOURCE = fn


def clear_source():
    """恢复仿真渲染路径。"""
    global _REAL_SOURCE, _REAL_BASIS
    _REAL_SOURCE = None
    _REAL_BASIS = None


def set_extrinsics(rotation, translation):
    """设置真实相机外参 world <- camera。

    rotation 三列依次为相机 x(右) / y(上) / z(前) 在世界系下的方向。
    """
    global _REAL_BASIS
    R = np.asarray(rotation, dtype=float).reshape(3, 3)
    t = np.asarray(translation, dtype=float).reshape(3)
    _REAL_BASIS = (t, R[:, 0].copy(), R[:, 1].copy(), R[:, 2].copy())


def is_real_camera():
    return _REAL_SOURCE is not None


def _cam_basis():
    if _REAL_SOURCE is not None:
        if _REAL_BASIS is None:
            raise RuntimeError(
                "已启用真实相机但未设置外参：请先调用 perception.set_extrinsics()")
        return _REAL_BASIS
    eye = np.array(CAM_EYE, dtype=float)
    tgt = np.array(CAM_TARGET, dtype=float)
    fwd = tgt - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array(CAM_UP, dtype=float))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return eye, right, up, fwd


def capture():
    """返回 (rgb[H,W,3] uint8, depth_linear[H,W] float 米)。

    默认固定使用 TINY_RENDERER（软件渲染）：训练数据与运行时用同一个渲染器，
    避免 GUI 的硬件 OpenGL 阴影/受光差异造成域偏移。
    SIM_DOMAIN_RAND=1 时（默认关闭）再叠加真机成像差异。
    调用 set_source() 后改为读真实相机，此时返回值直接来自相机，不做域随机化。
    """
    if _REAL_SOURCE is not None:
        return _REAL_SOURCE()
    view = p.computeViewMatrix(CAM_EYE, CAM_TARGET, CAM_UP)
    proj = p.computeProjectionMatrixFOV(FOV_Y, IMG_W / IMG_H, NEAR, FAR)
    _, _, rgb, dep, _ = p.getCameraImage(IMG_W, IMG_H, view, proj,
                                         renderer=p.ER_TINY_RENDERER)
    rgb = np.reshape(np.array(rgb, dtype=np.uint8), (IMG_H, IMG_W, 4))[:, :, :3]
    dep = np.reshape(np.array(dep, dtype=np.float32), (IMG_H, IMG_W))
    lin = FAR * NEAR / (FAR - (FAR - NEAR) * dep)
    if DOMAIN_RAND:
        rgb, lin = domain_randomize(rgb, lin, _domain_rng())
    return rgb, lin


# ---------------- 成像域随机化（真机鲁棒性，默认关闭） ----------------
# 环境变量 SIM_DOMAIN_RAND=1 时才启用；默认关闭，保证既有数据与 18/18 抓取结果完全不变。
# 种子由 SIM_DOMAIN_SEED 派生（默认 0），同一进程内调用序列可复现。
DOMAIN_RAND = os.environ.get("SIM_DOMAIN_RAND") == "1"
_DR_RNG = None


def _domain_rng():
    global _DR_RNG
    if _DR_RNG is None:
        _DR_RNG = np.random.RandomState(int(os.environ.get("SIM_DOMAIN_SEED", "0")))
    return _DR_RNG


def domain_randomize(rgb, depth, rng):
    """对渲染 RGB-D 施加真机成像差异，返回 (uint8 RGB, float32 深度 米)。

    模拟项：轻量径向畸变、深度噪声与随机空洞、RGB 高斯噪声、
    亮度/对比度/伽马/色温偏移、局部高光饱和斑（金属反光）。
    rng 为 np.random.RandomState / np.random，便于按场景 seed 复现。
    """
    depth = np.asarray(depth, np.float32).copy()
    rgb = np.asarray(rgb, np.uint8)
    h, w = depth.shape

    # 1) 轻量径向畸变（k1 小量级）：工作区裁剪靠近光心，掩膜错位仅 1~2 像素
    k1 = float(rng.uniform(-0.08, 0.08))
    f = (h / 2.0) / math.tan(math.radians(FOV_Y / 2.0))
    cx, cy = w / 2.0, h / 2.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx - cx) / f
    yn = (yy - cy) / f
    scale = 1.0 + k1 * (xn * xn + yn * yn)
    map_x = cx + xn * scale * f
    map_y = cy + yn * scale * f
    rgb = cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    depth = cv2.remap(depth, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)

    # 2) 深度噪声（σ≈0.5~2mm）+ 少量随机空洞（反光/遮挡导致的无效像素）
    valid = depth > 0
    n_valid = int(valid.sum())
    if n_valid:
        sigma = float(rng.uniform(0.0005, 0.002))
        depth[valid] += rng.normal(0.0, sigma, n_valid).astype(np.float32)
        n_hole = int(n_valid * float(rng.uniform(0.002, 0.02)))
        if n_hole:
            flat = depth.reshape(-1)
            idx = rng.choice(np.flatnonzero(flat > 0), n_hole, replace=False)
            flat[idx] = 0.0

    # 3) RGB 高斯噪声（σ≈2~8）+ 亮度/对比度/伽马/色温偏移
    img = rgb.astype(np.float32)
    img += rng.normal(0.0, float(rng.uniform(2.0, 8.0)), img.shape).astype(np.float32)
    img = (img - 128.0) * float(rng.uniform(0.85, 1.15)) + 128.0
    img *= float(rng.uniform(0.85, 1.15))
    img *= np.array([rng.uniform(0.92, 1.08), rng.uniform(0.96, 1.04),
                     rng.uniform(0.92, 1.08)], np.float32)
    img = np.clip(img, 0.0, 255.0) / 255.0
    img = np.power(img, 1.0 / float(rng.uniform(0.80, 1.25))) * 255.0

    # 4) 局部高光饱和斑（金属反光）
    for _ in range(int(rng.randint(1, 4))):
        bx, by = float(rng.uniform(0, w)), float(rng.uniform(0, h))
        rad = float(rng.uniform(5.0, 20.0))
        x0, x1 = max(0, int(bx - 3 * rad)), min(w, int(bx + 3 * rad) + 1)
        y0, y1 = max(0, int(by - 3 * rad)), min(h, int(by + 3 * rad) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        gy = np.arange(y0, y1, dtype=np.float32)[:, None] - by
        gx = np.arange(x0, x1, dtype=np.float32)[None, :] - bx
        g = np.exp(-(gx * gx + gy * gy) / (2.0 * rad * rad))
        patch = img[y0:y1, x0:x1]
        patch += (255.0 - patch) * g[:, :, None] * float(rng.uniform(0.4, 0.9))
    return np.clip(img, 0.0, 255.0).astype(np.uint8), depth.astype(np.float32)


def _focal():
    """像素焦距。

    仿真：始终由 fov_y 推算 —— 渲染用的就是 computeProjectionMatrixFOV(FOV_Y)，
            即使配置里填了 fx 也不能用，否则"渲染用 fov、反投影用 fx"会整体错位。
    真机：用配置里的实测 fx/fy。
    """
    if _REAL_SOURCE is not None:
        return camera.focal(IMG_W, IMG_H)
    f = (IMG_H / 2.0) / math.tan(math.radians(FOV_Y / 2.0))
    return f, f


def _principal_point():
    """主点：仿真渲染的主点恒在图像中心；真机用实测值（D435 的 cy 比中心偏下 8~16px）。"""
    if _REAL_SOURCE is not None:
        return camera.principal_point(IMG_W, IMG_H)
    return IMG_W / 2.0, IMG_H / 2.0


def backproject(uu, vv, zz):
    """像素 + 相机深度 -> 世界坐标。uu/vv 为 float 数组，zz 为相机坐标系下的前向深度。"""
    eye, right, up, fwd = _cam_basis()
    fpx, fpy = _focal()
    cx, cy = _principal_point()
    xc = (uu - cx) / fpx * zz
    yc = -(vv - cy) / fpy * zz
    pts = eye[None, :] + xc[:, None] * right[None, :] + yc[:, None] * up[None, :] + zz[:, None] * fwd[None, :]
    return pts


def project(points):
    """世界坐标 -> 像素。返回 (u, v, zc)：u/v 为像素坐标（float），zc 为相机前向深度（米）。"""
    eye, right, up, fwd = _cam_basis()
    fpx, fpy = _focal()
    cx, cy = _principal_point()
    pts = np.asarray(points, dtype=float).reshape(-1, 3) - eye[None, :]
    # 逐元素点积，避免 BLAS 矩阵乘（本机 OpenBLAS 会原生崩溃）
    xc = pts[:, 0] * right[0] + pts[:, 1] * right[1] + pts[:, 2] * right[2]
    yc = pts[:, 0] * up[0] + pts[:, 1] * up[1] + pts[:, 2] * up[2]
    zc = pts[:, 0] * fwd[0] + pts[:, 1] * fwd[1] + pts[:, 2] * fwd[2]
    u = xc / zc * fpx + cx
    v = -yc / zc * fpy + cy
    return u, v, zc


def _color_blobs(hsv, gate, self_mask=None):
    """按类别色标分别提取连通域，返回 [(类别, blob), ...]。"""
    out = []
    for cls, lo, hi in CLASS_COLORS:
        m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        m = cv2.bitwise_and(m, gate.astype(np.uint8) * 255)
        if self_mask is not None:
            m = cv2.bitwise_and(m, cv2.bitwise_not(self_mask))
        for blob, _ in _component_blobs(_clean(m), min_area=COLOR_MIN_AREA):
            out.append((cls, blob))
    return out


def _pose_from_mask(mask, depth, min_px=MIN_BLOB_AREA):
    """由掩码 + 深度估计三维位置与朝向。返回 dict 或 None。
    min_px 与上游连通域阈值保持一致，否则会被更严的内部阈值二次丢弃
    （颜色分割的细长器械只有 100~300px，会表现为"位姿失败"）。"""
    ys, xs = np.nonzero(mask)
    if len(xs) < min_px:
        return None
    d = depth[ys, xs]
    ok = (d > 0.05) & (d < 2.5)
    if ok.sum() < min_px:
        return None
    xs, ys, d = xs[ok].astype(np.float32), ys[ok].astype(np.float32), d[ok]
    pts = backproject(xs, ys, d)

    # 用 2%~98% 分位裁剪，抑制边缘飞点
    for ax in range(3):
        lo, hi = np.percentile(pts[:, ax], [2, 98])
        keep = (pts[:, ax] >= lo) & (pts[:, ax] <= hi)
        pts = pts[keep]
    if len(pts) < 50:
        return None

    center = np.median(pts, axis=0)
    xy = pts[:, :2] - center[:2]
    # 2x2 协方差矩阵的主方向解析解（避免调用 LAPACK，现场机器上会崩）
    a = float(np.mean(xy[:, 0] * xy[:, 0]))
    b = float(np.mean(xy[:, 0] * xy[:, 1]))
    c = float(np.mean(xy[:, 1] * xy[:, 1]))
    theta = 0.5 * math.atan2(2.0 * b, a - c)
    axis = np.array([math.cos(theta), math.sin(theta)])
    perp = np.array([-axis[1], axis[0]])         # 短轴
    # 逐元素投影，避免 BLAS 矩阵乘（本机 OpenBLAS 会原生崩溃）
    t = xy[:, 0] * axis[0] + xy[:, 1] * axis[1]
    s = xy[:, 0] * perp[0] + xy[:, 1] * perp[1]
    length = np.percentile(t, 98) - np.percentile(t, 2)
    width = np.percentile(s, 98) - np.percentile(s, 2)
    yaw = math.atan2(axis[1], axis[0])
    return {
        "pos": center,
        "yaw": yaw,
        "length": float(length),
        "width": float(width),
        "pixels": int(len(xs)),
    }


def _z_gate(depth):
    """桌面高度附近的像素（排除地面/墙面/远处背景）。"""
    yy, xx = np.mgrid[0:IMG_H, 0:IMG_W]
    pts = backproject(xx.reshape(-1).astype(np.float32), yy.reshape(-1).astype(np.float32),
                      depth.reshape(-1))
    zmap = pts[:, 2].reshape(IMG_H, IMG_W)
    return (zmap > Z_RANGE[0]) & (zmap < Z_RANGE[1]) & (depth > 0.1)


def _clean(mask_u8, k=7):
    m = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))


def _component_blobs(mask_u8, min_area=MIN_BLOB_AREA):
    """(blob_bool, area) 生成器，过滤小噪点。"""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            yield (labels == i), int(stats[i, cv2.CC_STAT_AREA])


# ---------------- 机械臂自身遮挡掩码 ----------------
# 机械臂的颜色/轮廓常被分割网络误判成器械，或与器械连成一个大连通域把器械"吞掉"。
# 机器人知道自己的运动学，因此把各连杆 AABB 投影成掩码并从前景中扣掉（自模型，非真值）。
ROBOT_ID = None


def set_robot(robot_id):
    global ROBOT_ID
    ROBOT_ID = robot_id


_REAL_ROBOT_MASK = None


def set_robot_mask_source(fn):
    """真机手臂遮挡掩码：fn() -> uint8[H,W]，255=机械臂；返回 None 表示不遮挡。

    真机历史图像里没有 PyBullet 的 link id，仿真投影出来的掩码对真实图像
    毫无意义（还会把真实手臂放过去当成器械），所以未注册时直接不遮挡。
    """
    global _REAL_ROBOT_MASK
    _REAL_ROBOT_MASK = fn


def _robot_mask():
    """机械臂各连杆 AABB 投影到图像上的掩码（uint8, 255=机械臂）。"""
    if _REAL_SOURCE is not None:
        if _REAL_ROBOT_MASK is None:
            return None
        mask = _REAL_ROBOT_MASK()
        return None if mask is None else np.asarray(mask, dtype=np.uint8)
    if ROBOT_ID is None:
        return None
    m = np.zeros((IMG_H, IMG_W), np.uint8)
    links = [-1] + list(range(p.getNumJoints(ROBOT_ID)))
    for link in links:
        try:
            aabb = p.getAABB(ROBOT_ID, link)
        except p.error:
            continue
        lo, hi = aabb
        corners = np.array([[x, y, z] for x in (lo[0], hi[0])
                            for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
        u, v, zc = project(corners)
        if np.all(zc <= 0.02):
            continue
        pts = np.stack([u, v], 1)
        pts = pts[np.isfinite(pts).all(1)]
        if len(pts) < 3:
            continue
        hull = cv2.convexHull(pts.astype(np.int32))
        cv2.fillConvexPoly(m, hull, 255)
    return cv2.dilate(m, np.ones((3, 3), np.uint8))


def detect_tools(source=None):
    """识别桌面上的工具。返回 {类别: {pos, yaw, length, width, pixels, mask}}。
    每类取面积最大的连通域；未检出则不返回该类。

    source="net"        : RGB-D 分割网络（默认，不依赖颜色）
    source="color"      : 颜色分割 + PCA（需要器械带色标）
    source="net-color"  : 先跑网络，缺的类用颜色分割补（demo 部署场景推荐）
    """
    source = source or SEG_SOURCE
    rgb, depth = capture()
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gate = _z_gate(depth)
    self_mask = _robot_mask()

    want_fallback = source == "net-color"
    if source == "net-color":
        source = "net"

    cands = []   # [(类别, 掩码, 平均置信度)]
    if source == "net":
        from core import seg_net
        # ensemble：默认权重 + metal 权重 logits 融合（metal 占 40%，实测 forceps 70%→80%）
        cls_map, conf_map = seg_net.infer_ensemble(rgb, depth, with_conf=True)
        # 前景并集 + 投票（恢复简单方案，forceps 问题交给 ensemble 解决）
        fg = ((cls_map > 0) & gate).astype(np.uint8) * 255
        if self_mask is not None:
            fg = cv2.bitwise_and(fg, cv2.bitwise_not(self_mask))
        for blob, _ in _component_blobs(_clean(fg), min_area=100):
            votes = np.bincount(cls_map[blob], minlength=4)
            votes[0] = 0
            area = int(np.count_nonzero(blob))
            pose = _pose_from_mask(blob, depth)
            # 粘连触发：长轴超单件上限 OR 多类各占 >15%（投票过不了 50%）OR 面积 > 300（可能吞了另一件）
            multi_class = sum(1 for i in range(1, 4) if votes[i] > 0.15 * area) >= 2
            stuck = (pose is not None and pose["length"] > MAX_SINGLE_LEN) or multi_class or area > 300
            if stuck:
                for i in range(1, 4):
                    if votes[i] < 0.10 * area:
                        continue
                    sub = (blob & (cls_map == i)).astype(np.uint8) * 255
                    # 拆分后 min_area 降低（forceps 在粘连里只剩几十像素）
                    for sb, _ in _component_blobs(sub, min_area=20):
                        cands.append((SEG_CLASSES[i], sb, float(conf_map[sb].mean())))
            else:
                idx = int(np.argmax(votes))
                if idx > 0 and votes[idx] > 0.5 * area:
                    cands.append((SEG_CLASSES[idx], blob, float(conf_map[blob].mean())))
    else:
        for cls, blob in _color_blobs(hsv, gate, self_mask):
            cands.append((cls, blob, None))

    found = {}
    for cls, blob, conf in cands:
        area = int(np.count_nonzero(blob))
        pose = _pose_from_mask(blob, depth, min_px=COLOR_MIN_AREA)
        reason = ""
        if conf is not None and conf < MIN_CONF:
            reason = f"置信度低{conf:.2f}"
        elif pose is None:
            reason = "位姿失败"
        elif not (MIN_LENGTH <= pose["length"] <= MAX_LENGTH):
            reason = f"长度异常{pose['length']*1000:.0f}mm"
        else:
            px, py, pz = pose["pos"][0], pose["pos"][1], pose["pos"][2]
            if not (ROI_X[0] <= px <= ROI_X[1] and ROI_Y[0] <= py <= ROI_Y[1]):
                reason = "超出工作区"
            elif not (Z_RANGE[0] <= pz <= Z_RANGE[1]):
                reason = f"高度异常{pz:.2f}"
        if DEBUG:
            pos_s = "None" if pose is None else f"({pose['pos'][0]:.3f},{pose['pos'][1]:.3f},{pose['pos'][2]:.3f})"
            len_s = "None" if pose is None else f"{pose['length']*1000:.0f}mm"
            print(f"    [调试] area={area} cls={cls} pos={pos_s} len={len_s} "
                  f"conf={'None' if conf is None else f'{conf:.2f}'} "
                  f"{'通过' if not reason else '过滤:' + reason}", flush=True)
        if reason:
            continue
        pose["pixels"] = area
        pose["mask"] = blob
        pose["conf"] = 0.0 if conf is None else conf
        # 同类多候选取置信度更高者（同类器械每场只该有一件）
        if cls not in found or (pose["conf"], pose["pixels"]) > (found[cls]["conf"], found[cls]["pixels"]):
            found[cls] = pose

    # --- net-color fallback：颜色分割也能检出的类，对比位置 ---
    if want_fallback:
        color_all = {}
        for cls, blob in _color_blobs(hsv, gate, self_mask):
            area = int(np.count_nonzero(blob))
            pose = _pose_from_mask(blob, depth, min_px=COLOR_MIN_AREA)
            if pose is None or not (MIN_LENGTH <= pose["length"] <= MAX_LENGTH):
                continue
            pose["pixels"] = area
            pose["mask"] = blob
            pose["conf"] = 0.0
            color_all[cls] = pose

        # 1. 网络漏掉的类 → 颜色补
        for cls, pose in color_all.items():
            if cls not in found:
                found[cls] = pose
                print(f"    [fallback] 补 {cls} (网络漏检)  pos=({pose['pos'][0]:.3f},{pose['pos'][1]:.3f},{pose['pos'][2]:.3f})",
                      flush=True)

        # 2. 网络检出但位置偏 → 颜色替换（两者中心距离 > 30mm）
        for cls, net_pose in list(found.items()):
            if cls in color_all:
                c_pose = color_all[cls]
                dxy = math.hypot(net_pose["pos"][0] - c_pose["pos"][0],
                                 net_pose["pos"][1] - c_pose["pos"][1])
                if dxy > 0.030:
                    found[cls] = c_pose
                    print(f"    [fallback] 替换 {cls} (偏差 {dxy * 1000:.0f}mm)  "
                          f"网络=({net_pose['pos'][0]:.3f},{net_pose['pos'][1]:.3f}) "
                          f"颜色=({c_pose['pos'][0]:.3f},{c_pose['pos'][1]:.3f})",
                          flush=True)
    return found
