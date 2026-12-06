# -*- coding: utf-8 -*-
"""器械模型参数与几何工具。

A 档：原来的少量长方体，仅用于对照/回退。
B 档：按真实器械比例重建的中保真模型——多部件、变截面、圆环手柄、
      锥形钳口/镊尖，仍由 PyBullet 原生图元组成，不依赖 CAD。

部件格式（parts[i]）：
  type    box / cylinder / capsule / sphere
  box       half=[hx,hy,hz]
  cylinder  radius, height（默认轴沿局部 z）
  capsule   radius, height（height 为圆柱段长度）
  sphere    radius
  pos       [x,y,z] 相对工具基座
  euler     [rx,ry,rz] 部件在图元坐标系里的朝向（可选）
  color     [r,g,b,a]

约定：parts[0] 必须位于 [0,0,0]，作为 createMultiBody 的 base 部件；
所有部件关于 z=0 对称，这样用 height/2 摆放不会悬空。
"""
import colorsys
import math

import pybullet as p

from core.config import CFG


TOOL_SPECS_A = {
    "scalpel": {
        "name_cn": "手术刀",
        "mass": 0.025,
        "parts": [
            {"type": "box", "half": [0.055, 0.006, 0.0025], "pos": [0, 0, 0], "color": [0.45, 0.45, 0.50, 1.0]},
            {"type": "box", "half": [0.025, 0.006, 0.0002], "pos": [0.08, 0, 0], "color": [0.85, 0.85, 0.90, 1.0]},
        ],
        "width": 0.012,
        "height": 0.005,
    },
    "hemostat": {
        "name_cn": "止血钳",
        "mass": 0.035,
        "parts": [
            {"type": "box", "half": [0.065, 0.0055, 0.006], "pos": [0, 0, 0], "color": [0.22, 0.38, 0.68, 1.0]},
            {"type": "box", "half": [0.005, 0.0011, 0.001], "pos": [0.07, 0, 0], "color": [0.26, 0.42, 0.72, 1.0]},
        ],
        "width": 0.011,
        "height": 0.012,
    },
    "forceps": {
        "name_cn": "镊子",
        "mass": 0.025,
        "parts": [
            {"type": "box", "half": [0.08, 0.006, 0.0015], "pos": [0, 0, 0], "color": [0.78, 0.74, 0.55, 1.0]},
            {"type": "box", "half": [0.005, 0.002, 0.001], "pos": [0.085, 0, 0], "color": [0.82, 0.78, 0.60, 1.0]},
        ],
        "width": 0.012,
        "height": 0.003,
    },
    # 低保真合成数据个体；不是 CAD 模型，且注册表仍保持剪刀禁用。
    "scissors": {
        "name_cn": "手术剪",
        "mass": 0.040,
        "parts": [
            {"type": "box", "half": [0.044, 0.004, 0.0025], "pos": [0, 0, 0], "color": [0.42, 0.43, 0.46, 1.0]},
            {"type": "cylinder", "radius": 0.009, "height": 0.003, "pos": [-0.050, -0.009, 0], "color": [0.42, 0.43, 0.46, 1.0]},
            {"type": "cylinder", "radius": 0.009, "height": 0.003, "pos": [-0.050, 0.009, 0], "color": [0.42, 0.43, 0.46, 1.0]},
            {"type": "box", "half": [0.006, 0.006, 0.003], "pos": [0.047, 0, 0], "color": [0.74, 0.76, 0.80, 1.0]},
            {"type": "box", "half": [0.030, 0.0022, 0.0015], "pos": [0.074, -0.0025, 0], "color": [0.74, 0.76, 0.80, 1.0]},
            {"type": "box", "half": [0.030, 0.0022, 0.0015], "pos": [0.074, 0.0025, 0], "color": [0.74, 0.76, 0.80, 1.0]},
            {"type": "box", "half": [0.008, 0.0016, 0.0012], "pos": [0.110, -0.0012, 0], "color": [0.74, 0.76, 0.80, 1.0]},
            {"type": "box", "half": [0.008, 0.0016, 0.0012], "pos": [0.110, 0.0012, 0], "color": [0.74, 0.76, 0.80, 1.0]},
        ],
        "width": 0.010,
        "height": 0.006,
    },
}

# ---------------- B 档：中保真器械 ----------------
_B_STEEL_DARK = [0.38, 0.40, 0.43, 1.0]
_B_STEEL_BRIGHT = [0.76, 0.78, 0.82, 1.0]
_B_STEEL_BLUE = [0.30, 0.38, 0.52, 1.0]
_B_GOLD = [0.72, 0.62, 0.38, 1.0]
_B_GOLD_TIP = [0.80, 0.70, 0.45, 1.0]
# 剪刀评审专用色标（HSV 约 132~150），与灰/蓝/金三类分离；仅在临时启用评审时出现
_B_SCISSORS_PURPLE = [0.52, 0.20, 0.66, 1.0]
_B_SCISSORS_LIGHT = [0.70, 0.50, 0.86, 1.0]

TOOL_SPECS_B = {
    # 3 号刀柄 + 10 号刀片，总长 170mm
    "scalpel": {
        "name_cn": "手术刀",
        "mass": 0.025,
        "width": 0.010,      # 刀柄宽，也是主要抓取宽度
        "height": 0.005,
        "friction": 3.0,
        "parts": [
            {"type": "box", "half": [0.058, 0.005, 0.0025], "pos": [0, 0, 0], "color": _B_STEEL_DARK},
            {"type": "box", "half": [0.008, 0.0035, 0.0015], "pos": [0.062, 0, 0], "color": _B_STEEL_DARK},
            {"type": "box", "half": [0.022, 0.006, 0.0002], "pos": [0.090, 0, 0], "color": _B_STEEL_BRIGHT},
        ],
    },
    # 环形手柄 + 箱锁 + 双钳口，总长 179mm
    "hemostat": {
        "name_cn": "止血钳",
        "mass": 0.035,
        "width": 0.008,      # 钳杆宽
        "height": 0.007,
        "friction": 3.0,
        "parts": [
            {"type": "box", "half": [0.050, 0.004, 0.003], "pos": [0, 0, 0], "color": _B_STEEL_BLUE},
            {"type": "cylinder", "radius": 0.009, "height": 0.003, "pos": [-0.060, -0.009, 0], "color": _B_STEEL_BLUE},
            {"type": "cylinder", "radius": 0.009, "height": 0.003, "pos": [-0.060, 0.009, 0], "color": _B_STEEL_BLUE},
            {"type": "box", "half": [0.007, 0.006, 0.0035], "pos": [0.054, 0, 0], "color": _B_STEEL_BLUE},
            {"type": "box", "half": [0.022, 0.0022, 0.002], "pos": [0.079, -0.0028, 0], "color": _B_STEEL_BRIGHT},
            {"type": "box", "half": [0.022, 0.0022, 0.002], "pos": [0.079, 0.0028, 0], "color": _B_STEEL_BRIGHT},
            {"type": "box", "half": [0.006, 0.0015, 0.0015], "pos": [0.104, -0.0028, 0], "color": _B_STEEL_BRIGHT},
            {"type": "box", "half": [0.006, 0.0015, 0.0015], "pos": [0.104, 0.0028, 0], "color": _B_STEEL_BRIGHT},
        ],
    },
    # 双弹臂镊子，总长 176mm
    "forceps": {
        "name_cn": "镊子",
        "mass": 0.025,
        "width": 0.011,      # 两臂总宽
        "height": 0.004,
        "friction": 3.0,
        "parts": [
            {"type": "box", "half": [0.005, 0.005, 0.002], "pos": [0, 0, 0], "color": _B_GOLD},
            {"type": "box", "half": [0.008, 0.004, 0.0012], "pos": [-0.010, 0, 0], "color": _B_GOLD},
            # 近端加一段中央连接筋：刚体模型无法像真实镊子那样弹性张开，
            # 没有它时夹爪只能夹到两根细臂的外缘，远端点会打滑/扭转
            {"type": "box", "half": [0.040, 0.0018, 0.0012], "pos": [0.060, 0, 0], "color": _B_GOLD},
            {"type": "box", "half": [0.070, 0.0025, 0.0012], "pos": [0.075, -0.0032, 0], "color": _B_GOLD},
            {"type": "box", "half": [0.070, 0.0025, 0.0012], "pos": [0.075, 0.0032, 0], "color": _B_GOLD},
            {"type": "box", "half": [0.008, 0.0018, 0.001], "pos": [0.150, -0.0032, 0], "color": _B_GOLD_TIP},
            {"type": "box", "half": [0.008, 0.0018, 0.001], "pos": [0.150, 0.0032, 0], "color": _B_GOLD_TIP},
        ],
    },
    # Mayo 剪近似：环形手柄 + 轴体 + 交叉剪刃，总长 187mm。
    # 注意：当前分割网络是 3 类权重（背景+手术刀/止血钳/镊子），
    # 本几何已就绪但注册表里 enabled=false，待 4 类权重重训后再启用。
    "scissors": {
        "name_cn": "手术剪",
        "mass": 0.040,
        "width": 0.010,      # 握持轴体宽，也是主要抓取宽度
        "height": 0.007,
        "friction": 3.0,
        # 仿真评审色标：紫色系与另外三类的灰/蓝/金在 HSV 上完全分离，供颜色分割
        # 在 GRASP_REVIEW_ENABLE=scissors 时识别（默认 disabled，不进入正式域）。
        "parts": [
            {"type": "box", "half": [0.045, 0.0045, 0.0028], "pos": [0, 0, 0], "color": _B_SCISSORS_PURPLE},
            {"type": "cylinder", "radius": 0.010, "height": 0.003, "pos": [-0.052, -0.0095, 0], "color": _B_SCISSORS_PURPLE},
            {"type": "cylinder", "radius": 0.010, "height": 0.003, "pos": [-0.052, 0.0095, 0], "color": _B_SCISSORS_PURPLE},
            {"type": "box", "half": [0.006, 0.007, 0.0035], "pos": [0.048, 0, 0], "color": _B_SCISSORS_LIGHT},
            {"type": "box", "half": [0.033, 0.0022, 0.0016], "pos": [0.079, -0.0026, 0], "color": _B_SCISSORS_LIGHT},
            {"type": "box", "half": [0.033, 0.0022, 0.0016], "pos": [0.079, 0.0026, 0], "color": _B_SCISSORS_LIGHT},
            {"type": "box", "half": [0.008, 0.0016, 0.0012], "pos": [0.117, -0.0012, 0], "color": _B_SCISSORS_LIGHT},
            {"type": "box", "half": [0.008, 0.0016, 0.0012], "pos": [0.117, 0.0012, 0], "color": _B_SCISSORS_LIGHT},
        ],
    },
}


def random_metal_colors(spec, rng, v_lo=0.45, v_hi=0.78, s_hi=0.08):
    """金属灰系配色（低饱和、中高明度），各部件带轻微随机明暗，模拟不锈钢器械。"""
    base_v = float(rng.uniform(v_lo, v_hi))
    out = []
    for _ in spec["parts"]:
        v = min(0.88, max(0.32, base_v + float(rng.uniform(-0.08, 0.08))))
        s = float(rng.uniform(0.0, s_hi))
        h = float(rng.uniform(0.0, 1.0))
        out.append(list(colorsys.hsv_to_rgb(h, s, v)) + [1.0])
    return out


# ===================== 部件几何 =====================
def part_quat(part):
    return p.getQuaternionFromEuler(part.get("euler", [0.0, 0.0, 0.0]))


def part_half_local(part):
    """部件在图元自身坐标系里的半尺寸。"""
    t = part.get("type", "box")
    if t == "box":
        return tuple(part["half"])
    if t == "cylinder":
        r = float(part["radius"])
        return (r, r, float(part["height"]) / 2.0)
    if t == "capsule":
        r = float(part["radius"])
        return (r, r, float(part["height"]) / 2.0 + r)
    if t == "sphere":
        r = float(part["radius"])
        return (r, r, r)
    raise ValueError(f"未知部件类型: {t}")


def _circle(n=12):
    return [(math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n))
            for i in range(n)]


def part_points_local(part):
    """部件表面的采样点（图元坐标系），用于包围盒和投影掩码。"""
    t = part.get("type", "box")
    hx, hy, hz = part_half_local(part)
    if t == "box":
        return [(sx * hx, sy * hy, sz * hz)
                for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    if t == "cylinder":
        return [(cx * hx, cy * hy, sz * hz)
                for cx, cy in _circle() for sz in (-1, 1)]
    if t == "capsule":
        r = hx
        zc = float(part["height"]) / 2.0
        pts = [(cx * r, cy * r, sz * zc) for cx, cy in _circle() for sz in (-1, 1)]
        pts += [(0.0, 0.0, zc + r), (0.0, 0.0, -zc - r)]
        return pts
    if t == "sphere":
        r = hx
        pts = [(sx * r, 0.0, 0.0) for sx in (-1, 1)]
        pts += [(0.0, sy * r, 0.0) for sy in (-1, 1)]
        pts += [(0.0, 0.0, sz * r) for sz in (-1, 1)]
        d = r / math.sqrt(3.0)
        pts += [(sx * d, sy * d, sz * d)
                for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        return pts
    raise ValueError(f"未知部件类型: {t}")


def _rotate(pt, quat):
    m = p.getMatrixFromQuaternion(quat)
    x, y, z = pt
    return [m[0] * x + m[1] * y + m[2] * z,
            m[3] * x + m[4] * y + m[5] * z,
            m[6] * x + m[7] * y + m[8] * z]


def part_points_oriented(part):
    """部件表面点（已应用部件 euler 和 pos，仍在工具局部坐标系）。"""
    q = part_quat(part)
    px, py, pz = part["pos"]
    return [[x + px, y + py, z + pz] for x, y, z in
            (_rotate(pt, q) for pt in part_points_local(part))]


def part_bounds(part):
    pts = part_points_oriented(part)
    xs = [pt[0] for pt in pts]
    ys = [pt[1] for pt in pts]
    zs = [pt[2] for pt in pts]
    return ((min(xs), max(xs)), (min(ys), max(ys)), (min(zs), max(zs)))


def tool_bounds(spec):
    x0 = y0 = z0 = 1e9
    x1 = y1 = z1 = -1e9
    for part in spec["parts"]:
        (xa, xb), (ya, yb), (za, zb) = part_bounds(part)
        x0, x1 = min(x0, xa), max(x1, xb)
        y0, y1 = min(y0, ya), max(y1, yb)
        z0, z1 = min(z0, za), max(z1, zb)
    return (x0, x1), (y0, y1), (z0, z1)


def tool_center_local(spec):
    (x0, x1), (y0, y1), (z0, z1) = tool_bounds(spec)
    return [(x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0]


def tool_spans(spec):
    """每个部件在工具长轴上的跨度与 z 向中心/半厚：[(x0,x1,zc,hz)]。"""
    out = []
    for part in spec["parts"]:
        (xa, xb), _, (za, zb) = part_bounds(part)
        out.append((xa, xb, (za + zb) / 2.0, (zb - za) / 2.0))
    return out


def tool_com_local(spec):
    """工具质心（局部坐标）：各部件质量 × 几何中心的质量加权和。

    质量分配与 create_body 一致（按部件体积），因此仿真里可直接用；
    这是“均匀密度”假设下的质心，真实器械若有不同材质（塑料柄/钢刀片），
    应以 CAD 质量属性或实测重心替换。
    """
    parts = spec["parts"]
    masses = _part_masses(spec)
    total = sum(masses) or 1.0
    cx = cy = cz = 0.0
    for part, m in zip(parts, masses):
        (xa, xb), (ya, yb), (za, zb) = part_bounds(part)
        cx += m * (xa + xb) / 2.0
        cy += m * (ya + yb) / 2.0
        cz += m * (za + zb) / 2.0
    return [cx / total, cy / total, cz / total]


def tool_com_norm(spec):
    """质心沿工具长轴（X）的归一化位置 s∈[0,1]：0=最小 x 端，1=最大 x 端。

    仅作离线分析/后续重心先验使用，当前不参与抓取决策。
    """
    (x0, x1), _, _ = tool_bounds(spec)
    span = x1 - x0
    if span <= 1e-9:
        return 0.5
    s = (tool_com_local(spec)[0] - x0) / span
    return float(min(1.0, max(0.0, s)))


# ===================== 形状与刚体创建 =====================
def _shape_kwargs(part, visual=False):
    """碰撞形状用 height，视觉形状用 length（PyBullet 两个 API 参数名不同）。"""
    t = part.get("type", "box")
    if t == "box":
        return dict(shapeType=p.GEOM_BOX, halfExtents=part["half"])
    if t in ("cylinder", "capsule"):
        key = "length" if visual else "height"
        return dict(shapeType=p.GEOM_CYLINDER if t == "cylinder" else p.GEOM_CAPSULE,
                    radius=part["radius"], **{key: part["height"]})
    if t == "sphere":
        return dict(shapeType=p.GEOM_SPHERE, radius=part["radius"])
    raise ValueError(f"未知部件类型: {t}")


def create_shapes(part, color):
    """返回 (collisionShapeId, visualShapeId)，部件 euler 通过 frame orientation 应用。"""
    q = part_quat(part)
    col = p.createCollisionShape(**_shape_kwargs(part, visual=False),
                                 collisionFramePosition=[0, 0, 0],
                                 collisionFrameOrientation=q)
    vis = p.createVisualShape(**_shape_kwargs(part, visual=True), rgbaColor=color,
                              visualFramePosition=[0, 0, 0],
                              visualFrameOrientation=q)
    return col, vis


def _part_volume(part):
    """部件体积估计，用于按体积分配质量。"""
    t = part.get("type", "box")
    hx, hy, hz = part_half_local(part)
    if t == "box":
        return 8.0 * hx * hy * hz
    if t == "cylinder":
        return math.pi * hx * hy * float(part["height"])
    if t == "capsule":
        return math.pi * hx * hy * float(part["height"]) + 4.0 / 3.0 * math.pi * hx ** 3
    if t == "sphere":
        return 4.0 / 3.0 * math.pi * hx ** 3
    return 8.0 * hx * hy * hz


def _part_masses(spec):
    """把总质量按部件体积分配到 base 和各 link。

    注意：PyBullet 中零质量 link 的接触只生成接触点、不产生接触力，
    夹到这些部件时会出现"闭合了但抓不住"。必须让每个 link 都有质量。
    """
    parts = spec["parts"]
    vols = [_part_volume(pt) for pt in parts]
    total_v = sum(vols) or 1.0
    masses = [max(1e-4, spec["mass"] * v / total_v) for v in vols]
    # 兜底：让总质量与 spec 一致（极小部件的下限会带来微小偏差，
    # 这里按比例回缩 base 质量修正）
    scale = spec["mass"] / sum(masses)
    return [m * scale for m in masses]


def create_body(spec, pos, yaw=0.0, colors=None):
    """按 spec 创建器械刚体（base 部件为 parts[0]）。"""
    parts = spec["parts"]
    colors = colors or [part.get("color", [0.6, 0.6, 0.6, 1.0]) for part in parts]
    masses = _part_masses(spec)
    base_col, base_vis = create_shapes(parts[0], colors[0])
    link_cols, link_vis, link_pos = [], [], []
    for part, color in zip(parts[1:], colors[1:]):
        col, vis = create_shapes(part, color)
        link_cols.append(col)
        link_vis.append(vis)
        link_pos.append(part["pos"])
    n_links = len(link_cols)
    tid = p.createMultiBody(
        masses[0], base_col, base_vis, pos,
        p.getQuaternionFromEuler([0.0, 0.0, yaw]),
        linkMasses=masses[1:],
        linkCollisionShapeIndices=link_cols,
        linkVisualShapeIndices=link_vis,
        linkPositions=link_pos,
        linkOrientations=[[0, 0, 0, 1]] * n_links,
        linkInertialFramePositions=[[0, 0, 0]] * n_links,
        linkInertialFrameOrientations=[[0, 0, 0, 1]] * n_links,
        linkParentIndices=[0] * n_links,
        linkJointTypes=[p.JOINT_FIXED] * n_links,
        linkJointAxis=[[0, 0, 0]] * n_links)
    lat = float(spec.get("friction", 3.0))
    apply_dynamics(tid, lat, n_links)
    return tid


def apply_dynamics(tid, lateral_friction=3.0, n_links=0):
    """器械动力学参数统一从 CFG 取（SIM_TOOL_* 可覆盖），侧向摩擦按材质单独给。"""
    dyn = CFG.tool_dynamics()
    dyn["lateralFriction"] = lateral_friction
    for link in [-1] + list(range(n_links)):
        p.changeDynamics(tid, link, **dyn)
