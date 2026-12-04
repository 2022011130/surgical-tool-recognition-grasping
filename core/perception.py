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
from core import tool_model
from core import tool_registry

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

# ---------------- 类别注册表驱动（P0 改造） ----------------
# 一切类别/颜色提示/抓取段从 config/tools.json 读，不再硬编码。
_REG = tool_registry.REGISTRY
# SEG_CLASSES: {类别号: key} 映射，与 seg_net 输出维度一致（0=背景不算入）
SEG_CLASSES = {cid: key for key, cid in _REG.class_ids().items() if key != "background"}

# 颜色分割阈值：从注册表 color_hint 动态生成；无 color_hint 的类自动跳过。
# 真实不锈钢器械（三类全是低饱和金属），颜色路径默认不再作为主路径 —— 设 SEG_SOURCE=net。
CLASS_COLORS = tuple(_REG.color_hints(enabled_only=True))

# ---------------- 颜色分割默认值（注册表缺失时的回退） ----------------
# 保留这些常量以便旧脚本直接引用；注册表存在时以 CLASS_COLORS 为准。
GRAY_LO, GRAY_HI = (0, 0, 55), (180, 45, 255)      # 暗钢（手术刀）
BLUE_LO, BLUE_HI = (100, 60, 40), (130, 255, 255)  # 蓝色柄（止血钳）
GOLD_LO, GOLD_HI = (18, 45, 70), (50, 225, 255)   # 金色（镊子）
MIN_BLOB_AREA = 300    # 像素，过滤噪点（分割网络用，网络掩膜通常更完整）
# 颜色分割的器械投影只有 300~450px，开运算后细长器械常跌破 300 被静默丢弃，
# 单独放宽；后续还有 z 门限、长度 50~350mm、位姿与宽度校验兜底。
COLOR_MIN_AREA = 120
MIN_LENGTH = 0.05      # 米，短于此视为噪点
MAX_LENGTH = 0.35      # 米，长于此视为背景/地面
# T1 感知长度可信门：掩码截断（forceps 金色细尖端被颜色分割+形态学切断）会使感知长度
# 偏短、质心向手柄端漂移。各器械期望感知长度 = 真实 x 跨度 × 0.80（尖端/手柄处像素
# 稀疏，正常感知也略短于全长）；感知长度 < MIN_RATIO × 期望即标 FAIL_LENGTH_ABNORMAL，
# 供抓取层换候选或沿长轴补正。PERCEPTION_LEN_GUARD=0 可关闭对照。
PERCEPTION_LEN_GUARD_ON = os.environ.get("PERCEPTION_LEN_GUARD", "1") != "0"
# 0.72 为 2026-11-28 已验证基线（forceps 阈值约 101mm，与正常簇无交集）。提到 0.80
# 可覆盖 forceps 截断簇（实测 73~110mm，阈值 113mm，正常簇 ≥117mm 不误报），但它所
# 驱动的截断恢复经 A/B 为净负（见 demo_grasp.py PERCEPTION_TRUNC_RECOVER 注释），故
# 默认保持 0.72；需要诊断截断时可显式 PERCEPTION_LEN_MIN_RATIO=0.80。
PERCEPTION_LEN_MIN_RATIO = float(os.environ.get("PERCEPTION_LEN_MIN_RATIO", "0.72"))
EXPECTED_PERCEIVED_LEN = {
    key: (tool_model.tool_bounds(spec)[0][1] - tool_model.tool_bounds(spec)[0][0]) * 0.80
    for key, spec in tool_model.TOOL_SPECS_B.items()
}
MAX_SINGLE_LEN = 0.20  # 米，单件器械最长约 0.17m；超过说明两件粘在一起，需拆分
MIN_CONF = 0.80        # 分割网络平均类别置信度下限：背景误检普遍低于真实器械
# 有效深度像素占比门限：一个连通域里有效深度（>0.05m 且 <2.5m）的像素占比
# 低于此值说明镜面反光严重，位姿估计不可靠，直接标 FAIL_NO_DEPTH
MIN_VALID_DEPTH_RATIO = 0.15
# 实例有效像素数下限：低于此值说明分割网络只检出了一个小点，
# 可能是反光残点或噪点，直接丢弃
MIN_INSTANCE_PX = 120
def _env_pair(name, default):
    """从环境变量读一对 (min,max)，格式 "a,b"；解析失败用默认。"""
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        a, b = (float(v) for v in raw.split(","))
        return (min(a, b), max(a, b))
    except (ValueError, TypeError):
        return default


# 工具上表面高度范围（米）。
# 优先级：PERCEPTION_Z_RANGE 环境变量 > 标定结果里的真实桌面高度 > 仿真默认。
# 真机桌面通常远高于仿真桌面（仿真 0.15m），沿用仿真值会把所有检出判成"高度异常"。
Z_RANGE = _env_pair("PERCEPTION_Z_RANGE", (0.160, 0.300))
if os.environ.get("PERCEPTION_Z_RANGE") is None:
    try:
        _table_h = ((camera.load_calibration() or {}).get("table") or {}).get("table_height")
        if isinstance(_table_h, (int, float)) and _table_h > 0:
            Z_RANGE = (float(_table_h) + 0.003, float(_table_h) + 0.150)
    except Exception:
        pass
# 工作区域（世界坐标），排除机械臂等非目标物体；真机可用环境变量覆盖
ROI_X = _env_pair("PERCEPTION_ROI_X", (0.20, 0.80))
ROI_Y = _env_pair("PERCEPTION_ROI_Y", (0.18, 0.82))

# ---------------- 失败标签（P2 改造） ----------------
# detect_tools 返回的 dict 里可能包含这些失败原因，用于上层明确分类统计
FAIL_VISION_LOWCONF = "FAIL_VISION_LOWCONF"      # 置信度不足 < 0.80
FAIL_NO_DEPTH = "FAIL_NO_DEPTH"                  # 有效深度像素不足（反光空洞）
FAIL_OVERLAP = "FAIL_OVERLAP"                    # 实例粘连无法拆分
FAIL_POSE_FAILED = "FAIL_POSE_FAILED"            # 位姿估计失败
FAIL_LENGTH_ABNORMAL = "FAIL_LENGTH_ABNORMAL"    # 长度异常（过长/过短）
FAIL_OUT_OF_ROI = "FAIL_OUT_OF_ROI"              # 超出工作区域
FAIL_HEIGHT_ABNORMAL = "FAIL_HEIGHT_ABNORMAL"    # 高度异常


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


_LAST_DEPTH = None


def last_depth():
    """最近一次 capture() 返回的深度图（与同帧 RGB/掩码对齐），未采集时为 None。

    只读视图：调用方不得原地修改。抓取参数推断优先用它，避免"掩码来自 A 帧、
    深度取自 B 帧"的跨帧错位（真机相机/机械臂移动时尤其明显）。
    """
    return _LAST_DEPTH


def capture():
    """返回 (rgb[H,W,3] uint8, depth_linear[H,W] float 米)。

    默认固定使用 TINY_RENDERER（软件渲染）：训练数据与运行时用同一个渲染器，
    避免 GUI 的硬件 OpenGL 阴影/受光差异造成域偏移。
    SIM_DOMAIN_RAND=1 时（默认关闭）再叠加真机成像差异。
    调用 set_source() 后改为读真实相机，此时返回值直接来自相机，不做域随机化。
    """
    global _LAST_DEPTH
    if _REAL_SOURCE is not None:
        rgb, depth = _REAL_SOURCE()
        _LAST_DEPTH = depth
        return rgb, depth
    view = p.computeViewMatrix(CAM_EYE, CAM_TARGET, CAM_UP)
    proj = p.computeProjectionMatrixFOV(FOV_Y, IMG_W / IMG_H, NEAR, FAR)
    # 默认 TINY_RENDERER（与训练数据渲染器一致）。新版 PyBullet 下 TINY 对
    # urdf 材质颜色渲染失真/偏灰，会导致仿真视觉识别失败；此时设
    # SIM_CAM_RENDERER=hw 改用硬件 OpenGL（需 GUI 连接）即可恢复彩色。
    # 真机不受影响（走真实相机分支，不经过这里）。
    _rend = (p.ER_BULLET_HARDWARE_OPENGL
             if os.environ.get("SIM_CAM_RENDERER", "").lower() in ("hw", "hardware", "gl")
             else p.ER_TINY_RENDERER)
    _, _, rgb, dep, _ = p.getCameraImage(IMG_W, IMG_H, view, proj, renderer=_rend)
    rgb = np.reshape(np.array(rgb, dtype=np.uint8), (IMG_H, IMG_W, 4))[:, :, :3]
    dep = np.reshape(np.array(dep, dtype=np.float32), (IMG_H, IMG_W))
    lin = FAR * NEAR / (FAR - (FAR - NEAR) * dep)
    if DOMAIN_RAND:
        rgb, lin = domain_randomize(rgb, lin, _domain_rng())
    _LAST_DEPTH = lin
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
    # 逐元素点积：点数少，避免为一次投影构造矩阵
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
    （颜色分割的细长器械只有 100~300px，会表现为"位姿失败"）。

    返回 dict 额外字段:
      - depth_ratio: 有效深度像素占比（>0.05m 且 <2.5m）；可用于 FAIL_NO_DEPTH 判定
    """
    ys, xs = np.nonzero(mask)
    if len(xs) < min_px:
        return None
    d = depth[ys, xs]
    ok = (d > 0.05) & (d < 2.5)
    n_total = len(ok)
    n_valid = int(ok.sum())
    depth_ratio = float(n_valid) / n_total if n_total > 0 else 0.0
    if n_valid < min_px:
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
    # 逐元素投影：点数少，避免为一次投影构造矩阵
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
        "depth_ratio": depth_ratio,
    }


def fill_depth_holes(depth, mask=None, k=5):
    """对深度图做形态学闭运算补洞（镜面反光/空洞）。

    仅在 mask 指定的区域内补洞；mask=None 时补全图。
    补洞只用于位姿估计，不回写原 depth，避免影响其他计算。
    返回补洞后的深度图（与输入同 dtype/shape）。
    """
    d = np.asarray(depth, dtype=np.float32).copy()
    if mask is not None:
        # 用掩码内的有效深度值做局部闭运算
        m = np.asarray(mask, dtype=np.uint8) * 255
        valid = (d > 0.05) & (d < 2.5)
        to_fill = m.astype(bool) & (~valid)
        if np.any(to_fill):
            # 仅在掩码内做闭运算：用有效深度填充空洞
            d_copy = d.copy()
            d_copy[~valid] = 0
            # 对掩码区域内的空洞，用形态学闭运算填充
            kernel = np.ones((k, k), np.uint8)
            d_uint16 = (d_copy * 1000).astype(np.uint16)  # 米→毫米整数
            closed = cv2.morphologyEx(d_uint16, cv2.MORPH_CLOSE, kernel)
            # 只把闭运算结果填到原先的空洞位置
            d[to_fill] = closed[to_fill].astype(np.float32) / 1000.0
    else:
        # 全图补洞
        valid = (d > 0.05) & (d < 2.5)
        if not np.all(valid):
            kernel = np.ones((k, k), np.uint8)
            d_uint16 = (d * 1000).astype(np.uint16)
            closed = cv2.morphologyEx(d_uint16, cv2.MORPH_CLOSE, kernel)
            d[~valid] = closed[~valid].astype(np.float32) / 1000.0
    return d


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


def image_quality(rgb):
    """图像亮度 / 对比度估计，返回 (mean_luma, std_luma)。"""
    if rgb is None or getattr(rgb, "size", 0) == 0:
        return 0.0, 0.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return float(gray.mean()), float(gray.std())


def _enhance_low_light(rgb):
    """可选 CLAHE 低光增强；默认关闭，避免改变历史基线。"""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def _warn_image_quality(rgb):
    """真机画面偏暗 / 低对比时打印告警；只提示，不改变识别结果。"""
    mean, std = image_quality(rgb)
    dark = float(os.environ.get("PERCEPTION_DARK_MEAN", "45"))
    low = float(os.environ.get("PERCEPTION_LOW_CONTRAST_STD", "18"))
    if mean < dark or std < low:
        print(f"  [感知] 画面质量偏低：亮度={mean:.1f} 对比度={std:.1f}"
              f"（阈值 {dark:.0f}/{low:.0f}）；偏暗/偏绿可能导致整帧漏检，"
              f"可开 PERCEPTION_AUTO_CLAHE=1 或改用量测 JSON 兜底", flush=True)


def detect_tools(source=None, query=None):
    """识别桌面上的工具。返回 {类别: {pos, yaw, length, width, pixels, mask, depth_ratio, conf, score?, fail_tag?}}。

    每类取面积最大的连通域；未检出则不返回该类。
    检出失败时会明确标 fail_tag（供上层统计 FAIL_* 指标）。

    source="net"        : RGB-D 分割网络（默认，不依赖颜色）
    source="color"      : 颜色分割 + PCA（需要器械带色标；真实不锈钢场景建议不用）
    source="net-color"  : 先跑网络，缺的类用颜色分割补（demo 部署场景推荐）
    source="open-vocab" : 开放词汇定位（core/open_vocab.py），可用自然语言指代；
                          后端依赖/权重不可用时自动回退到 net 或 color
    query="..."         : 自然语言指代（"那个带环的钳子"），传入且未指定 source
                          时自动走 open-vocab
    """
    if query is not None and source is None:
        source = "open-vocab"
    source = source or SEG_SOURCE

    rgb, depth = capture()
    if is_real_camera():
        _warn_image_quality(rgb)
        if os.environ.get("PERCEPTION_AUTO_CLAHE", "0") == "1":
            rgb = _enhance_low_light(rgb)
            print("  [感知] 已应用 CLAHE 低光增强（PERCEPTION_AUTO_CLAHE=1）",
                  flush=True)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gate = _z_gate(depth)
    self_mask = _robot_mask()

    # ---------------- 开放词汇路径 ----------------
    cands = []   # [(类别, 掩码, 平均置信度[, 开放词汇分数])]
    if source == "open-vocab":
        from core import open_vocab
        # 规则回退用哪种底层掩码：真机默认网络，仿真默认颜色
        _fallback = "net" if os.environ.get("ARM_BACKEND", "").lower() == "real" else "color"
        _per_class = os.environ.get("OPEN_VOCAB_PER_CLASS", "0") == "1"
        try:
            if _per_class:
                # 【实验路径，默认关闭】逐类单 query：能提高召回，但破坏了 gdino 的
                # 类间区分，实测张冠李戴（scalpel 检出止血钳、forceps 检出手术刀）。
                # 真机勿用，仅保留作对照实验。默认走下方组合区分性多短语。
                _saved_allc = os.environ.get("OPEN_VOCAB_ALL_CLASSES")
                os.environ["OPEN_VOCAB_ALL_CLASSES"] = "0"
                _res = []
                for _cls in ("scalpel", "hemostat", "forceps"):
                    _r = open_vocab.detect(rgb, depth, _cls, mask_source=_fallback)
                    if _r:
                        _res.extend(_r)
                if _saved_allc is None:
                    os.environ.pop("OPEN_VOCAB_ALL_CLASSES", None)
                else:
                    os.environ["OPEN_VOCAB_ALL_CLASSES"] = _saved_allc
            else:
                # 默认：组合区分性多短语（ALL_CLASSES=1）。gdino 一次送入三类区分性
                # 描述，内部做文本-区域对齐与类间区分，类别对应准确（真机叠加图验证：
                # scalpel→深色柄手术刀、hemostat→双指环止血钳均正确）。
                os.environ["OPEN_VOCAB_ALL_CLASSES"] = "1"
                _res = open_vocab.detect(rgb, depth, query or "", mask_source=_fallback)
        except Exception as exc:
            if is_real_camera():
                raise RuntimeError(f"真机 open-vocab 后端异常，拒绝静默回退：{exc}") from exc
            print(f"  [开放词汇] 后端异常({exc})，回退 {_fallback}", flush=True)
            _res = None
        if _res is None:
            if is_real_camera():
                raise RuntimeError("真机 open-vocab 后端不可用，拒绝回退到其他视觉源")
            # 仿真仍允许回退；真机显式 open-vocab 必须 fail-closed。
            source = _fallback
        else:
            cands = [(it["label"], it["mask"], None, float(it.get("score", 0.0)))
                     for it in _res]
            source = "open-vocab-done"

    want_fallback = source == "net-color"
    if source == "net-color":
        source = "net"

    # 深度预补洞：对整张深度图做一次形态学闭运算，减少镜面反光导致的空洞
    depth_filled = fill_depth_holes(depth)

    if source == "net":
        from core import seg_net
        # ensemble：默认权重 + metal 权重 logits 融合（metal 占 40%，实测 forceps 70%→80%）
        cls_map, conf_map = seg_net.infer_ensemble(rgb, depth, with_conf=True)
        n_cls_map = cls_map.max() + 1
        # 前景并集 + 投票
        fg = ((cls_map > 0) & gate).astype(np.uint8) * 255
        if self_mask is not None:
            fg = cv2.bitwise_and(fg, cv2.bitwise_not(self_mask))
        for blob, _ in _component_blobs(_clean(fg), min_area=100):
            votes = np.bincount(cls_map[blob], minlength=max(4, n_cls_map))
            votes[0] = 0
            area = int(np.count_nonzero(blob))
            # 先用补洞深度做位姿估计
            pose = _pose_from_mask(blob, depth_filled)
            # 粘连触发：长轴超单件上限 OR 多类各占 >15%（投票过不了 50%）OR 面积过大
            valid_cls_range = range(1, n_cls_map)
            multi_class = sum(1 for i in valid_cls_range if votes[i] > 0.15 * area) >= 2
            stuck = (pose is not None and pose["length"] > MAX_SINGLE_LEN) or multi_class or area > 500
            if stuck:
                # 标记为 FAIL_OVERLAP 供上层统计
                for i in valid_cls_range:
                    if votes[i] < 0.10 * area:
                        continue
                    sub = (blob & (cls_map == i)).astype(np.uint8) * 255
                    for sb, _ in _component_blobs(sub, min_area=20):
                        key = SEG_CLASSES.get(i, f"class_{i}")
                        cands.append((key, sb, float(conf_map[sb].mean())))
            else:
                idx = int(np.argmax(votes))
                if idx > 0 and votes[idx] > 0.5 * area:
                    key = SEG_CLASSES.get(idx, f"class_{idx}")
                    cands.append((key, blob, float(conf_map[blob].mean())))
    elif source == "color":
        for cls, blob in _color_blobs(hsv, gate, self_mask):
            cands.append((cls, blob, None))

    found = {}
    for item in cands:
        cls, blob, conf = item[0], item[1], item[2]
        ov_score = item[3] if len(item) > 3 else None
        area = int(np.count_nonzero(blob))
        if area < MIN_INSTANCE_PX:
            if DEBUG:
                print(f"    [调试] area={area} cls={cls} 实例太小(<{MIN_INSTANCE_PX}px)，跳过", flush=True)
            continue
        # 用补洞深度做位姿估计
        pose = _pose_from_mask(blob, depth_filled, min_px=COLOR_MIN_AREA)
        reason = ""
        fail_tag = None
        # 每类置信度下限：forceps 细镊子是分割网络最强检出（实测 conf~0.75、像素最多、
        # 质心位置正确），但全局 MIN_CONF=0.80 会误滤；forceps 单独放宽，其余类仍用 MIN_CONF。
        _min_conf = MIN_CONF
        if cls == "forceps":
            _min_conf = float(os.environ.get("PERCEPTION_FORCEPS_MIN_CONF", "0.70"))
        if conf is not None and conf < _min_conf:
            reason = f"置信度低{conf:.2f}"
            fail_tag = FAIL_VISION_LOWCONF
        elif pose is None:
            reason = "位姿失败"
            fail_tag = FAIL_NO_DEPTH
        elif pose.get("depth_ratio", 1.0) < MIN_VALID_DEPTH_RATIO:
            reason = f"有效深度占比低{pose['depth_ratio']:.2f}"
            fail_tag = FAIL_NO_DEPTH
        elif not (MIN_LENGTH <= pose["length"] <= MAX_LENGTH):
            reason = f"长度异常{pose['length']*1000:.0f}mm"
            fail_tag = FAIL_LENGTH_ABNORMAL
        else:
            px, py, pz = pose["pos"][0], pose["pos"][1], pose["pos"][2]
            if not (ROI_X[0] <= px <= ROI_X[1] and ROI_Y[0] <= py <= ROI_Y[1]):
                reason = "超出工作区"
                fail_tag = FAIL_OUT_OF_ROI
            elif not (Z_RANGE[0] <= pz <= Z_RANGE[1]):
                reason = f"高度异常{pz:.2f}"
                fail_tag = FAIL_HEIGHT_ABNORMAL
        # T1 软标记：通过硬校验但感知长度明显偏短 → 疑似掩码截断，保留候选但打标，
        # 供抓取层换候选/沿长轴补正（不在这里丢弃，避免无候选可用）。
        if (PERCEPTION_LEN_GUARD_ON and not reason and cls in EXPECTED_PERCEIVED_LEN
                and pose["length"] < PERCEPTION_LEN_MIN_RATIO * EXPECTED_PERCEIVED_LEN[cls]):
            fail_tag = FAIL_LENGTH_ABNORMAL
            print(f"    [感知] {cls} 感知长度偏短 {pose['length']*1000:.0f}mm "
                  f"(阈值 {PERCEPTION_LEN_MIN_RATIO*EXPECTED_PERCEIVED_LEN[cls]*1000:.0f}mm)，"
                  f"疑似掩码截断 → 标 FAIL_LENGTH_ABNORMAL", flush=True)
        if DEBUG:
            pos_s = "None" if pose is None else f"({pose['pos'][0]:.3f},{pose['pos'][1]:.3f},{pose['pos'][2]:.3f})"
            len_s = "None" if pose is None else f"{pose['length']*1000:.0f}mm"
            dep_s = "None" if pose is None else f"{pose.get('depth_ratio',1.0):.2f}"
            print(f"    [调试] area={area} cls={cls} pos={pos_s} len={len_s} depth_ratio={dep_s} "
                  f"conf={'None' if conf is None else f'{conf:.2f}'} "
                  f"{'通过' if not reason else f'过滤({fail_tag}):' + reason}", flush=True)
        if reason:
            continue
        pose["pixels"] = area
        pose["mask"] = blob
        pose["conf"] = 0.0 if conf is None else conf
        pose["fail_tag"] = fail_tag
        if ov_score is not None:
            pose["score"] = float(ov_score)
        # 同类多候选取开放词汇分数 > 置信度 > 像素数更高者（同类器械每场只该有一件）
        if cls not in found:
            found[cls] = pose
        else:
            prev = found[cls]
            if (pose.get("score", 0.0), pose["conf"], pose["pixels"]) > \
                    (prev.get("score", 0.0), prev["conf"], prev["pixels"]):
                found[cls] = pose

    # --- net-color fallback：颜色分割也能检出的类，对比位置 ---
    if want_fallback:
        color_all = {}
        for cls, blob in _color_blobs(hsv, gate, self_mask):
            area = int(np.count_nonzero(blob))
            pose = _pose_from_mask(blob, depth_filled, min_px=COLOR_MIN_AREA)
            if pose is None or not (MIN_LENGTH <= pose["length"] <= MAX_LENGTH):
                continue
            pose["pixels"] = area
            pose["mask"] = blob
            pose["conf"] = 0.0
            pose["fail_tag"] = None
            if (PERCEPTION_LEN_GUARD_ON and cls in EXPECTED_PERCEIVED_LEN
                    and pose["length"] < PERCEPTION_LEN_MIN_RATIO * EXPECTED_PERCEIVED_LEN[cls]):
                pose["fail_tag"] = FAIL_LENGTH_ABNORMAL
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
