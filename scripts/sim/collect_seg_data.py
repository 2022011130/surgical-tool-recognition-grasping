# -*- coding: utf-8 -*-
"""采集器械分割数据集（RGB-D + 逐像素类别标签）

关键点：每次摆放都把器械、托架、手术单、台面的颜色随机化，
       网络只能靠形状/高度/轮廓区分器械，不再依赖"色标"。
标签不是靠渲染器给的分割缓冲，而是把每个部件的表面采样点投影后取凸包并
填充（box 用 8 角点，cylinder/capsule/sphere 用圆周采样点）。

每场景存 1 个文件：
  rgb    256x256x3 uint8
  depth  256x256 float16（米）
  mask   256x256 uint8（0 背景 / 类别 ID 1..4，保持旧语义标签）
  instance_mask 256x256 uint16（0 背景 / 帧内实例 ID，从 1 递增）
  instances 结构化数组：instance_id, class_id, tool_key, pose_bin 等
  cls_labels (N,5) float32：u, v, phi, width, cls —— 仅作诊断参考，
           第 5 列是注册表类别号，不是抓取质量，不能拿去训练抓取网络
  每帧另有同名 JSON：session_id/tool_instance/split_tool_instance/split_lighting/pose_bin/coverage_flags。

用法：
  python scripts/sim/collect_seg_data.py --scenes 400
"""
import argparse
import colorsys
import copy
import json
import math
import os
import sys

# --- 迁移后：确保项目根在 sys.path 内（直接运行 python scripts/xxx.py 时需要）
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import cv2
import pybullet as p
import pybullet_data

import demo_grasp as dg
from core import grasp_net as gn
from core import perception
from core import tool_model
from core import tool_registry

CLS_ID = {key: cid for key, cid in tool_registry.REGISTRY.class_ids().items()
          if key != "background"}


def resolve_classes(classes=None):
    """解析逗号分隔或 iterable 类别；显式选择可包含 staged 器械。"""
    if classes is None:
        keys = [c["key"] for c in tool_registry.REGISTRY.classes(enabled_only=True)
                if c["key"] in dg.TOOL_SPECS]
    else:
        if isinstance(classes, str):
            classes = classes.split(",")
        keys = list(dict.fromkeys(k.strip() for k in classes if k.strip()))
    if not keys:
        raise ValueError("--classes 至少需要一个器械类别")
    unknown = [k for k in keys if k not in CLS_ID]
    if unknown:
        raise ValueError(f"未知器械类别: {', '.join(unknown)}；可选: {', '.join(sorted(CLS_ID))}")
    missing = [k for k in keys if k not in dg.TOOL_SPECS]
    if missing:
        raise ValueError(f"类别缺少 TOOL_SPECS 几何: {', '.join(missing)}")
    return tuple(sorted(keys, key=CLS_ID.__getitem__))


def configure_sim_camera(out):
    """仿真采集默认使用内置俯视相机，避免项目里的真机外参导致器械偏出视野。"""
    explicit = os.environ.get("CAMERA_CONFIG")
    if explicit:
        return os.path.abspath(explicit)
    path = os.path.join(out, "_sim_camera.json")
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("{}\n")
    os.environ["CAMERA_CONFIG"] = os.path.abspath(path)
    perception.reload_camera()
    return os.path.abspath(path)


def n_class_for(classes=None):
    """标签 ID 直接来自注册表，因此维度必须覆盖最大 ID，而非简单计数。"""
    return max(CLS_ID[k] for k in resolve_classes(classes)) + 1


def class_name_map(classes=None):
    """返回实际参与场景的 {类别 ID: 中文名}，含背景。"""
    return {0: "背景", **{CLS_ID[k]: dg.TOOL_SPECS[k]["name_cn"]
                         for k in resolve_classes(classes)}}


def rand_color(rng, s_lo=0.0, s_hi=1.0, v_lo=0.2, v_hi=0.95):
    h, s, v = rng.uniform(0, 1), rng.uniform(s_lo, s_hi), rng.uniform(v_lo, v_hi)
    return list(colorsys.hsv_to_rgb(h, s, v)) + [1.0]


def build_env(rng, demo=False):
    """重建整个场景。demo=True 时用 demo_grasp 的固定配色并加载机械臂，
    让训练分布覆盖实际部署场景（域自适应）。"""
    p.resetSimulation()
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.8)
    p.setTimeStep(1 / 240.)
    p.setPhysicsEngineParameter(numSolverIterations=100, enableFileCaching=0)

    p.loadURDF("plane.urdf")
    wall_h, wall_t = 1.5, 0.05
    wc = [0.97, 0.97, 0.98, 1.0] if demo else rand_color(rng, 0.0, 0.06, 0.75, 1.0)
    p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=[2.0, wall_t / 2, wall_h / 2]),
                      p.createVisualShape(p.GEOM_BOX, halfExtents=[2.0, wall_t / 2, wall_h / 2], rgbaColor=wc),
                      [0.5, 1.5, wall_h / 2])
    p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=[wall_t / 2, 2.0, wall_h / 2]),
                      p.createVisualShape(p.GEOM_BOX, halfExtents=[wall_t / 2, 2.0, wall_h / 2], rgbaColor=wc),
                      [-0.5, 0.5, wall_h / 2])

    top_thick = 0.05
    tx, ty = dg.TABLE_CENTER
    tc = [0.72, 0.75, 0.78, 1.0] if demo else rand_color(rng, 0.0, 0.10, 0.45, 0.90)
    p.createMultiBody(0,
                      p.createCollisionShape(p.GEOM_BOX, halfExtents=[dg.TABLE_HALF, dg.TABLE_HALF, top_thick / 2]),
                      p.createVisualShape(p.GEOM_BOX, halfExtents=[dg.TABLE_HALF, dg.TABLE_HALF, top_thick / 2],
                                          rgbaColor=tc),
                      [tx, ty, dg.TABLE_HEIGHT - top_thick / 2])
    # 手术单颜色（demo 模式与 demo_grasp 一致，训练模式随机化）
    dc = (list(dg.CFG.DRAPE_RGB) + [1.0]) if demo else rand_color(rng, 0.15, 1.0, 0.12, 0.75)
    p.createMultiBody(0, -1,
                      p.createVisualShape(p.GEOM_BOX,
                                          halfExtents=[dg.TABLE_HALF - 0.01, dg.TABLE_HALF - 0.01, 0.0005],
                                          rgbaColor=dc),
                      [tx, ty, dg.TABLE_HEIGHT - 0.0003])

    if not demo:
        return
    from core.robot import UR5Robotiq85, UR5Robotiq140
    _gmodel = os.environ.get("GRIPPER_MODEL", "85").lower()
    _RobotCls = UR5Robotiq140 if _gmodel in ("140", "robotiq140", "robotiq_140") else UR5Robotiq85
    robot = _RobotCls((0, 0.5, 0), (0, 0, 0))
    robot.load()
    for jid, ang in zip(robot.arm_controllable_joints, [0, -1.57, 1.57, -1.57, -1.57, 0]):
        p.resetJointState(robot.id, jid, ang)
        p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, ang, force=500, maxVelocity=3.0)
    for _ in range(60):
        p.stepSimulation()
    perception.set_robot(robot.id)


def create_tool_colored(tool_type, pos, yaw, rng, demo=False, metal=False):
    """同 dg.create_tool。demo=True 用真实颜色；metal=True 用统一金属灰系；否则随机化。"""
    spec = dg.TOOL_SPECS[tool_type]
    if metal and not demo:
        colors = tool_model.random_metal_colors(spec, rng)
    else:
        colors = ([part["color"] for part in spec["parts"]] if demo else
                  [rand_color(rng, 0.0, 1.0, 0.15, 0.98) for _ in spec["parts"]])
    return dg.create_tool(tool_type, pos, yaw, colors=colors)


def _scissors_spec(pose):
    """返回独立剪刀几何；open 真正绕铰链旋转两刀片，不只是写元信息。"""
    spec = copy.deepcopy(dg.TOOL_SPECS["scissors"])
    if pose != "open":
        return spec
    pivot_x = 0.048
    for index, sign in ((4, 1.0), (5, -1.0), (6, 1.0), (7, -1.0)):
        part = spec["parts"][index]
        angle = math.radians(14.0) * sign
        dx, dy = part["pos"][0] - pivot_x, part["pos"][1]
        part["pos"][0] = pivot_x + math.cos(angle) * dx - math.sin(angle) * dy
        part["pos"][1] = math.sin(angle) * dx + math.cos(angle) * dy
        euler = list(part.get("euler", [0.0, 0.0, 0.0]))
        euler[2] += angle
        part["euler"] = euler
    return spec


def spawn_instances(rng, demo=False, metal=False, classes=None, multi_instance=False,
                    contact=False, scissor_pose="original", compact=False):
    """摆放实例列表。multi_instance/contact 时每类两件，contact 构造同类相邻遮挡。"""
    records, placed = [], []
    compact = compact or multi_instance or contact
    placement_scale = 0.28 if compact else 0.6
    min_separation = 0.075 if compact else 0.15
    for tool_type in resolve_classes(classes):
        count = 2 if (multi_instance or contact) else 1
        first = None
        for instance_index in range(count):
            pose = scissor_pose
            if tool_type == "scissors" and pose == "random":
                pose = str(rng.choice(["open", "closed"]))
            spec = (_scissors_spec(pose) if tool_type == "scissors" and pose != "original"
                    else dg.TOOL_SPECS[tool_type])
            x = y = yaw = 0.0
            if contact and instance_index == 1 and first is not None:
                # 横向靠近并留少量纵向错位；投影标签可粘连，刚体仍会按接触动力学稳定。
                fx, fy, fyaw = first
                side = -1.0 if rng.rand() < 0.5 else 1.0
                offset = max(0.006, float(spec["width"]) * 0.8) * side
                x = fx - math.sin(fyaw) * offset + math.cos(fyaw) * 0.006
                y = fy + math.cos(fyaw) * offset + math.sin(fyaw) * 0.006
                yaw = fyaw + rng.uniform(-0.12, 0.12)
            else:
                for _ in range(200):
                    x = dg.TABLE_CENTER[0] + rng.uniform(-dg.TABLE_HALF * placement_scale,
                                                        dg.TABLE_HALF * placement_scale)
                    y = dg.TABLE_CENTER[1] + rng.uniform(-dg.TABLE_HALF * placement_scale,
                                                        dg.TABLE_HALF * placement_scale)
                    yaw = rng.uniform(0, 2 * np.pi)
                    if all(math.hypot(x - px, y - py) > min_separation for px, py in placed):
                        break
            if instance_index == 0:
                first = (x, y, yaw)
            stand_half = [dg.REST_HALF[0], dg.REST_HALF[1], dg.REST_HEIGHT / 2]
            sx, sy = dg.rest_position(tool_type, x, y, yaw)
            p.createMultiBody(0,
                              p.createCollisionShape(p.GEOM_BOX, halfExtents=stand_half),
                              p.createVisualShape(p.GEOM_BOX, halfExtents=stand_half,
                                                  rgbaColor=[0.30, 0.45, 0.34, 1.0] if demo
                                                  else rand_color(rng, 0.0, 0.8, 0.10, 0.55)),
                              [sx, sy, dg.TABLE_HEIGHT + dg.REST_HEIGHT / 2],
                              p.getQuaternionFromEuler([0, 0, yaw]))
            pos = [x, y, dg.TABLE_HEIGHT + dg.REST_HEIGHT + spec["height"] / 2 + 0.002]
            tool_id = tool_model.create_body(
                spec, pos, yaw,
                colors=([part["color"] for part in spec["parts"]] if demo else
                        tool_model.random_metal_colors(spec, rng) if metal else
                        [rand_color(rng, 0.0, 1.0, 0.15, 0.98) for _ in spec["parts"]]))
            records.append({"tool_key": tool_type, "tool_id": tool_id, "spec": spec,
                            "pose_bin": ("scissors_" + ("closed" if pose == "original" else pose))
                                        if tool_type == "scissors" else "rigid"})
            placed.append((x, y))
    for _ in range(150):
        p.stepSimulation()
    return records


def spawn_tools(rng, demo=False, metal=False, classes=None):
    """旧接口：每类一件的 {tool_key: body_id}，供原有分割评估继续使用。"""
    records = spawn_instances(rng, demo=demo, metal=metal, classes=classes)
    return {r["tool_key"]: r["tool_id"] for r in records}


def tool_records(tools):
    if isinstance(tools, dict):
        return [{"tool_key": key, "tool_id": body_id, "spec": dg.TOOL_SPECS[key],
                 "pose_bin": "scissors_closed" if key == "scissors" else "rigid"}
                for key, body_id in tools.items()]
    return list(tools)


def project_tool_mask(tool_type, tool_id, spec=None):
    """把工具各部件投影成像素掩码；spec 可携带采集专用剪刀开合几何。"""
    m = np.zeros((perception.IMG_H, perception.IMG_W), np.uint8)
    base_pos, base_orn = p.getBasePositionAndOrientation(tool_id)
    yaw = p.getEulerFromQuaternion(base_orn)[2]
    cy, sy = math.cos(yaw), math.sin(yaw)
    for part in (spec or dg.TOOL_SPECS[tool_type])["parts"]:
        corners = [[base_pos[0] + cy * lx - sy * ly,
                    base_pos[1] + sy * lx + cy * ly,
                    base_pos[2] + lz]
                   for lx, ly, lz in tool_model.part_points_oriented(part)]
        u, v, _ = perception.project(np.array(corners))
        pts = np.stack([u, v], 1).astype(np.int32)
        cv2.fillConvexPoly(m, cv2.convexHull(pts), 1)
    return m.astype(bool)


def labels_for(tools, depth, classes=None):
    """抓取标签（供抓取网络复用）：(u, v, phi, width, cls)，网络裁剪坐标。"""
    out = []
    selected = None if classes is None else set(resolve_classes(classes))
    for record in tool_records(tools):
        tool_type = record["tool_key"]
        if selected is not None and tool_type not in selected:
            continue
        tool_id = record["tool_id"]
        spec = record.get("spec", dg.TOOL_SPECS[tool_type])
        base_pos, base_orn = p.getBasePositionAndOrientation(tool_id)
        yaw = p.getEulerFromQuaternion(base_orn)[2]
        center = dg.get_tool_center(tool_id, tool_type)
        c_top = np.array([center[0], center[1], base_pos[2] + spec["height"]])
        axis = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        uu, vv, zc = perception.project(np.stack([c_top, c_top + 0.04 * axis]))
        if not (4 <= uu[0] < perception.IMG_W - 4 and 4 <= vv[0] < perception.IMG_H - 4):
            continue
        if abs(float(depth[int(round(vv[0])), int(round(uu[0]))]) - zc[0]) > 0.03:
            continue
        phi = math.atan2(vv[1] - vv[0], uu[1] - uu[0])
        un, vn = gn.to_net_pixel(uu[0], vv[0])
        if not (4 <= un < gn.NET_W - 4 and 4 <= vn < gn.NET_H - 4):
            continue
        out.append((un, vn, phi, spec["width"], CLS_ID[tool_type]))
    return out


def build_instance_map(tools):
    """按已摆放实例直接标注，后写实例遮住先写实例；绝不对同类区域做连通域合并。"""
    instance_map = np.zeros((perception.IMG_H, perception.IMG_W), np.uint16)
    records, raw_masks = [], []
    for instance_id, source in enumerate(tool_records(tools), 1):
        record = dict(source)
        record.pop("spec", None)       # spec 只用于几何投影，不写入 NPZ
        raw = project_tool_mask(record["tool_key"], record["tool_id"],
                                spec=source.get("spec"))
        instance_map[raw] = instance_id
        record.update(instance_id=instance_id, class_id=CLS_ID[record["tool_key"]],
                      raw_pixels=int(raw.sum()))
        records.append(record)
        raw_masks.append(raw)
    overlap = same_class_overlap = 0
    for i in range(len(raw_masks)):
        for j in range(i):
            pixels = int(np.logical_and(raw_masks[i], raw_masks[j]).sum())
            overlap += pixels
            if records[i]["tool_key"] == records[j]["tool_key"]:
                same_class_overlap += pixels
    return instance_map, records, overlap, same_class_overlap


def crop_instance_maps(instance_full, records):
    """裁剪并重编号可见实例，保证每帧 ID 为 1..N，同时生成兼容类别 mask。"""
    y0, x0 = gn.CROP_Y0, gn.CROP_X0
    cropped = instance_full[y0:y0 + gn.NET_H, x0:x0 + gn.NET_W]
    lut = np.zeros(int(instance_full.max()) + 1, np.uint16)
    visible = []
    for old_id, source in enumerate(records, 1):
        count = int((cropped == old_id).sum())
        if count == 0:
            continue
        record = dict(source)
        record["source_instance_id"] = old_id
        record["instance_id"] = len(visible) + 1
        record["visible_pixels"] = count
        record["score"] = 1.0
        visible.append(record)
        lut[old_id] = record["instance_id"]
    instance_c = lut[cropped]
    cls_c = np.zeros(instance_c.shape, np.uint8)
    for record in visible:
        cls_c[instance_c == record["instance_id"]] = record["class_id"]
    return instance_c, cls_c, visible


def instances_array(records):
    dtype = [("instance_id", "i4"), ("class_id", "i4"), ("tool_key", "U32"),
             ("pose_bin", "U24"), ("visible_pixels", "i4"), ("raw_pixels", "i4"),
             ("score", "f4")]
    values = [(int(r["instance_id"]), int(r["class_id"]), r["tool_key"], r["pose_bin"],
               int(r["visible_pixels"]), int(r["raw_pixels"]), float(r["score"]))
              for r in records]
    return np.array(values, dtype=dtype)


def apply_specular_highlight(rgb, target_mask, rng):
    """在可见器械上真实生成饱和高光，返回高光像素数供保存门禁使用。"""
    candidates = np.flatnonzero(target_mask.ravel())
    if not len(candidates):
        return rgb, 0
    cy, cx = np.unravel_index(int(candidates[rng.randint(len(candidates))]), target_mask.shape)
    radius = float(rng.uniform(3.0, 7.0))
    yy, xx = np.ogrid[:rgb.shape[0], :rgb.shape[1]]
    glow = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * radius ** 2)).astype(np.float32)
    before = rgb.copy()
    out = rgb.astype(np.float32)
    out += (255.0 - out) * glow[..., None]
    out[cy, cx] = 255.0
    out = np.clip(out, 0, 255).astype(np.uint8)
    changed_white = target_mask & np.all(out >= 250, axis=2) & ~np.all(before >= 250, axis=2)
    return out, int(changed_white.sum())


def apply_depth_holes(depth, target_mask, rng):
    """在可见器械上挖真实零深度孔洞，返回孔洞像素数。"""
    candidates = np.flatnonzero((target_mask & (depth > 0)).ravel())
    if not len(candidates):
        return depth, 0
    cy, cx = np.unravel_index(int(candidates[rng.randint(len(candidates))]), target_mask.shape)
    radius = int(rng.randint(2, 6))
    yy, xx = np.ogrid[:depth.shape[0], :depth.shape[1]]
    hole = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
    out = depth.copy()
    out[hole] = 0.0
    return out, int((hole & target_mask & (depth > 0)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=400)
    ap.add_argument("--classes", default=None,
                    help="逗号分隔的器械类别；默认启用类，可显式包含 staged scissors")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--start", type=int, default=0, help="文件序号起点（追加数据时避免覆盖）")
    ap.add_argument("--session-id", default=None,
                    help="正式划分的场次 ID；默认 seed{seed}_start{start}，同批全部帧共享")
    ap.add_argument("--demo", action="store_true",
                    help="用 demo_grasp 的固定配色 + 机械臂采集（域自适应，覆盖实际部署场景）")
    ap.add_argument("--metal-tools", action="store_true",
                    help="器械统一为金属灰系并发启用成像域随机化（真机鲁棒性数据）")
    ap.add_argument("--multi-instance", action="store_true",
                    help="每类摆放两件；实例 mask 保留同类分离 ID")
    ap.add_argument("--contact", action="store_true",
                    help="每类两件并近距离摆放，生成同类粘连/遮挡；含 --multi-instance 语义")
    ap.add_argument("--scissor-pose", choices=["original", "open", "closed", "random", "cycle"],
                    default=None, help="剪刀开合几何；cycle 按场景交替，--coverage 默认启用")
    ap.add_argument("--coverage", action="store_true",
                    help="确定性覆盖高光/深度孔洞，并在保存后强制检查覆盖与实例标注")
    ap.add_argument("--min-instance-pixels", type=int, default=1,
                    help="严格模式下每个已摆放实例的最少可见像素")
    ap.add_argument("--out", default=None,
                    help="输出目录（默认 data/seg_net；金属模式默认 data/seg_net_b_metal）")
    ap.add_argument("--retry", type=int, default=2,
                    help="单个坏场景的重采样次数上限（默认 2）；仍失败则跳过并继续，不中止整批")
    ap.add_argument("--resume", action="store_true",
                    help="断点续采：输出目录里已存在的 epXXXX.npz/json 直接跳过并计入统计")
    args = ap.parse_args()
    if args.scenes < 1 or args.min_instance_pixels < 1:
        ap.error("--scenes 和 --min-instance-pixels 必须为正数")
    session_id = f"seed{args.seed}_start{args.start}" if args.session_id is None else args.session_id.strip()
    if not session_id:
        ap.error("--session-id 不能为空")
    classes = resolve_classes(args.classes)
    n_class = n_class_for(classes)
    class_names = class_name_map(classes)
    selected_ids = [CLS_ID[k] for k in classes]
    metal = args.metal_tools or args.coverage
    scissor_pose = args.scissor_pose or ("cycle" if args.coverage else "original")
    strict = args.multi_instance or args.contact or args.coverage
    if args.out is None:
        args.out = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                                "seg_net_b_metal" if metal else "seg_net")

    rng = np.random.RandomState(args.seed)
    os.makedirs(args.out, exist_ok=True)
    configure_sim_camera(args.out)
    p.connect(p.DIRECT)
    px_stat = np.zeros(n_class, np.int64)
    coverage_totals = {"specular_highlight": 0, "depth_holes": 0,
                       "scissors_open": 0, "scissors_closed": 0}
    n_lab = 0
    def _scene_once(ep):
        """采集并落盘一个场景；任何质量门禁失败都抛 RuntimeError 交由调用方处理。"""
        build_env(rng, demo=args.demo)
        pose_mode = scissor_pose
        if pose_mode == "cycle":
            pose_mode = "open" if ep % 2 == 0 else "closed"
        tools = spawn_instances(rng, demo=args.demo, metal=metal, classes=classes,
                                multi_instance=args.multi_instance or args.contact,
                                contact=args.contact, scissor_pose=pose_mode, compact=strict)
        rgb, depth = perception.capture()
        rgb_raw, depth_raw = rgb.copy(), depth.copy()
        labels = labels_for(tools, depth_raw, classes=classes)
        instance_full, planned, overlap, same_overlap = build_instance_map(tools)
        if args.demo:
            rm = perception._robot_mask()  # 被机械臂挡住的像素不能标成器械
            if rm is not None:
                instance_full[rm > 0] = 0

        dr_rng = np.random.RandomState((args.seed * 100003 + args.start + ep) % (2 ** 31 - 1))
        if metal:
            rgb, depth = perception.domain_randomize(rgb, depth, dr_rng)
        want_highlight = args.coverage and ep % 2 == 0
        want_holes = args.coverage and ep % 2 == 1
        target = instance_full > 0
        if want_highlight:
            rgb, _ = apply_specular_highlight(rgb, target, dr_rng)
        if want_holes:
            depth, _ = apply_depth_holes(depth, target, dr_rng)

        y0, x0 = gn.CROP_Y0, gn.CROP_X0
        crop = np.s_[y0:y0 + gn.NET_H, x0:x0 + gn.NET_W]
        white = np.all(rgb >= 250, axis=2) & ~np.all(rgb_raw >= 250, axis=2)
        highlight_count = int((white & target)[crop].sum())
        hole_count = int(((depth_raw > 0) & (depth <= 0) & target)[crop].sum())
        rgb_c, dep_c = rgb[crop], depth[crop]
        instance_c, cls_c, visible = crop_instance_maps(instance_full, planned)
        if strict and len(visible) != len(planned):
            seen = {r["source_instance_id"] for r in visible}
            missing = [(i + 1, r["tool_key"], r["raw_pixels"]) for i, r in enumerate(planned)
                       if i + 1 not in seen]
            raise RuntimeError(f"场景 {ep}: 有实例完全不可见 {missing}，拒绝生成不完整实例标注")
        too_small = [r["instance_id"] for r in visible
                     if r["visible_pixels"] < args.min_instance_pixels]
        if strict and too_small:
            raise RuntimeError(f"场景 {ep}: 实例可见像素低于门禁: {too_small}")
        if strict:
            # 轮廓退化（<3 点）会让后续 YOLO 多边形化为空，提前在采集期重采样。
            for r in visible:
                m = (instance_c == r["instance_id"]).astype(np.uint8)
                cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
                if not cnts or max(len(c) for c in cnts) < 3:
                    raise RuntimeError(
                        f"场景 {ep}: 实例 {r['instance_id']} 轮廓退化(<3 点)，拒绝写入")
        if args.contact and (same_overlap == 0 or len(visible) != 2 * len(classes)):
            raise RuntimeError(f"场景 {ep}: 未形成可标注的同类接触/双实例，拒绝写入 contact 元信息")
        if want_highlight and highlight_count == 0:
            raise RuntimeError(f"场景 {ep}: 高光未实际落在可见器械上")
        if want_holes and hole_count == 0:
            raise RuntimeError(f"场景 {ep}: 深度孔洞未实际落在可见器械上")

        scissor_poses = sorted({r["pose_bin"] for r in visible if r["tool_key"] == "scissors"})
        pose_bin = ("_".join(scissor_poses) if len(scissor_poses) > 1 else
                    scissor_poses[0] if scissor_poses else "rigid")
        counts = {}
        for r in visible:
            counts[r["tool_key"]] = counts.get(r["tool_key"], 0) + 1
        flags = {
            "multi_instance": any(n > 1 for n in counts.values()),
            "contact": same_overlap > 0,
            "specular_highlight": highlight_count > 0,
            "depth_holes": hole_count > 0,
            "scissors_open": "scissors_open" in scissor_poses,
            "scissors_closed": "scissors_closed" in scissor_poses,
        }
        frame_name = f"ep{args.start + ep:04d}"
        split_tool_instance = ";".join(
            [f"tool_model={dg.TOOL_MODEL}"] +
            [f"{key}:{counts.get(key, 0)}" for key in classes])
        meta = {
            "session_id": session_id,
            "tool_instance": [{k: r[k] for k in ("instance_id", "class_id", "tool_key",
                                                   "pose_bin", "visible_pixels")}
                              for r in visible],
            "split_tool_instance": split_tool_instance,
            "split_lighting": "metal_domain_randomized" if metal else "legacy",
            "lighting": {"mode": "metal_domain_randomized" if metal else "legacy",
                         "specular_highlight": flags["specular_highlight"],
                         "specular_pixels": highlight_count},
            "pose_bin": pose_bin,
            "coverage_flags": flags,
            "depth_hole_pixels": hole_count,
            "raw_overlap_pixels": overlap,
            "same_class_overlap_pixels": same_overlap,
            "seed": args.seed,
            "frame_index": args.start + ep,
        }
        path = os.path.join(args.out, frame_name + ".npz")
        np.savez_compressed(path, rgb=rgb_c, depth=dep_c.astype(np.float16), mask=cls_c,
                            instance_mask=instance_c, instances=instances_array(visible),
                            meta=np.array(json.dumps(meta, ensure_ascii=False)),
                            cls_labels=np.array(labels, np.float32).reshape(-1, 5))
        with open(os.path.join(args.out, frame_name + ".json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        # 保存后回读门禁：实例 ID 连续、类别一致；覆盖标志必须有对应像素证据。
        with np.load(path, allow_pickle=False) as saved:
            ids = np.unique(saved["instance_mask"])
            expected = np.arange(len(visible) + 1)
            if not np.array_equal(ids, expected):
                raise RuntimeError(f"{frame_name}: 回读实例 ID 不连续: {ids.tolist()}")
            for r in visible:
                pixels = saved["instance_mask"] == r["instance_id"]
                if not np.all(saved["mask"][pixels] == r["class_id"]):
                    raise RuntimeError(f"{frame_name}: 实例 {r['instance_id']} 与类别 mask 不一致")
            if flags["depth_holes"] and hole_count != int((saved["depth"] <= 0)[
                    ((depth_raw > 0) & target)[crop]].sum()):
                raise RuntimeError(f"{frame_name}: 深度孔洞回读计数不一致")
        return visible, flags, cls_c, labels

    skipped = []
    try:
        for ep in range(args.scenes):
            frame_name = f"ep{args.start + ep:04d}"
            path = os.path.join(args.out, frame_name + ".npz")
            json_path = os.path.join(args.out, frame_name + ".json")
            if args.resume and os.path.exists(path) and os.path.exists(json_path):
                # 已有帧直接计入统计，保证覆盖门禁与像素占比不被续采清零。
                with np.load(path, allow_pickle=False) as saved:
                    px_stat += np.bincount(saved["mask"].ravel(), minlength=n_class)
                    n_lab += int(saved["cls_labels"].shape[0])
                    old_meta = json.loads(str(saved["meta"]))
                old_flags = old_meta.get("coverage_flags", {})
                for key in coverage_totals:
                    if old_flags.get(key):
                        coverage_totals[key] += 1
                print(f"  [续采] {frame_name} 已存在，跳过", flush=True)
                continue
            visible = flags = None
            for attempt in range(1, args.retry + 2):
                try:
                    visible, flags, cls_c, labels = _scene_once(ep)
                    break
                except RuntimeError as exc:
                    # 删除可能写了一半的文件，避免续采把坏帧当成已完成。
                    for p_ in (path, json_path):
                        if os.path.exists(p_):
                            try:
                                os.remove(p_)
                            except OSError:
                                pass
                    if attempt <= args.retry:
                        print(f"  [重试] 场景 {ep} 第 {attempt} 次失败：{exc}；重采样",
                              flush=True)
                    else:
                        skipped.append((frame_name, str(exc)))
                        print(f"  [跳过] 场景 {ep} 连续 {attempt} 次失败：{exc}", flush=True)
            if visible is None:
                continue
            for key in coverage_totals:
                coverage_totals[key] += int(flags[key])
            px_stat += np.bincount(cls_c.ravel(), minlength=n_class)
            n_lab += len(labels)
            if (ep + 1) % 40 == 0 or ep == args.scenes - 1:
                tot = max(1, px_stat.sum())
                ratio = " ".join(f"{class_names[i]}={px_stat[i] / tot * 100:.2f}%"
                                 for i in [0] + selected_ids)
                print(f"  场景 {ep + 1}/{args.scenes}  实例={len(visible)} 标签={n_lab}  "
                      f"像素占比 {ratio}", flush=True)
        if skipped:
            print(f"\n[警告] 跳过 {len(skipped)} 个坏场景（整批继续完成，可加 --resume 补齐）：",
                  flush=True)
            for name, reason in skipped:
                print(f"  {name}: {reason}", flush=True)
        if args.coverage:
            missing = [k for k in ("specular_highlight", "depth_holes") if coverage_totals[k] == 0]
            if "scissors" in classes and scissor_pose == "cycle":
                missing += [k for k in ("scissors_open", "scissors_closed") if coverage_totals[k] == 0]
            if missing:
                raise RuntimeError(f"覆盖门禁失败: {missing}；高光/孔洞和剪刀开合各至少需 2 场景")
    finally:
        p.disconnect()
    print(f"\n完成：{args.scenes} 场景，{n_lab} 条类别参考标签，存到 {args.out}")


if __name__ == "__main__":
    sys.exit(main())
