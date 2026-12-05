# -*- coding: utf-8 -*-
"""采集器械分割数据集（RGB-D + 逐像素类别标签）

关键点：每次摆放都把器械、托架、手术单、台面的颜色随机化，
       网络只能靠形状/高度/轮廓区分器械，不再依赖"色标"。
标签不是靠渲染器给的分割缓冲，而是把每个部件的表面采样点投影后取凸包并
填充（box 用 8 角点，cylinder/capsule/sphere 用圆周采样点）。

每场景存 1 个文件：
  rgb    256x256x3 uint8
  depth  256x256 float16（米）
  mask   256x256 uint8（0 背景 / 1 手术刀 / 2 止血钳 / 3 镊子）
  cls_labels (N,5) float32：u, v, phi, width, cls —— 仅作诊断参考，
           第 5 列是类别号(1/2/3)不是抓取质量，不能拿去训练抓取网络

用法：
  python scripts/sim/collect_seg_data.py --scenes 400
"""
import argparse
import colorsys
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


def spawn_tools(rng, demo=False, metal=False, classes=None):
    tools, placed = {}, []
    for tool_type in resolve_classes(classes):
        spec = dg.TOOL_SPECS[tool_type]
        x = y = yaw = 0.0
        for _ in range(200):
            x = dg.TABLE_CENTER[0] + rng.uniform(-dg.TABLE_HALF * 0.6, dg.TABLE_HALF * 0.6)
            y = dg.TABLE_CENTER[1] + rng.uniform(-dg.TABLE_HALF * 0.6, dg.TABLE_HALF * 0.6)
            yaw = rng.uniform(0, 2 * np.pi)
            if all(math.hypot(x - px, y - py) > 0.15 for px, py in placed):
                break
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
        tools[tool_type] = create_tool_colored(tool_type, pos, yaw, rng, demo=demo,
                                               metal=metal)
        placed.append((x, y))
    for _ in range(150):
        p.stepSimulation()
    return tools


def project_tool_mask(tool_type, tool_id):
    """把工具各部件的长方体投影成像素掩码（凸包填充，几何精确）。"""
    m = np.zeros((perception.IMG_H, perception.IMG_W), np.uint8)
    base_pos, base_orn = p.getBasePositionAndOrientation(tool_id)
    yaw = p.getEulerFromQuaternion(base_orn)[2]
    cy, sy = math.cos(yaw), math.sin(yaw)
    for part in dg.TOOL_SPECS[tool_type]["parts"]:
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
    selected = tools if classes is None else resolve_classes(classes)
    for tool_type in selected:
        if tool_type not in tools:
            continue
        tool_id = tools[tool_type]
        spec = dg.TOOL_SPECS[tool_type]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=400)
    ap.add_argument("--classes", default=None,
                    help="逗号分隔的器械类别；默认启用类，可显式包含 staged scissors")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--start", type=int, default=0, help="文件序号起点（追加数据时避免覆盖）")
    ap.add_argument("--demo", action="store_true",
                    help="用 demo_grasp 的固定配色 + 机械臂采集（域自适应，覆盖实际部署场景）")
    ap.add_argument("--metal-tools", action="store_true",
                    help="器械统一为金属灰系并发启用成像域随机化（真机鲁棒性数据）")
    ap.add_argument("--out", default=None,
                    help="输出目录（默认 data/seg_net；--metal-tools 时默认 data/seg_net_b_metal）")
    args = ap.parse_args()
    classes = resolve_classes(args.classes)
    n_class = n_class_for(classes)
    class_names = class_name_map(classes)
    selected_ids = [CLS_ID[k] for k in classes]
    if args.out is None:
        args.out = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                                "seg_net_b_metal" if args.metal_tools else "seg_net")

    rng = np.random.RandomState(args.seed)
    os.makedirs(args.out, exist_ok=True)
    p.connect(p.DIRECT)
    px_stat = np.zeros(n_class, np.int64)
    n_lab = 0
    for ep in range(args.scenes):
        build_env(rng, demo=args.demo)
        tools = spawn_tools(rng, demo=args.demo, metal=args.metal_tools, classes=classes)
        rgb, depth = perception.capture()
        # 先算参考标签（用未加噪深度），再对图像做域随机化
        labels = labels_for(tools, depth, classes=classes)
        if args.metal_tools:
            # 金属模式同时启用成像域随机化；按场景 seed 派生 RNG，保证可复现
            dr_rng = np.random.RandomState((args.seed * 100003 + args.start + ep) % (2 ** 31 - 1))
            rgb, depth = perception.domain_randomize(rgb, depth, dr_rng)

        cls_map = np.zeros((perception.IMG_H, perception.IMG_W), np.uint8)
        for tool_type, tool_id in tools.items():
            cls_map[project_tool_mask(tool_type, tool_id)] = CLS_ID[tool_type]
        if args.demo:
            rm = perception._robot_mask()      # 被机械臂挡住的像素不能标成器械
            if rm is not None:
                cls_map[rm > 0] = 0

        y0, x0 = gn.CROP_Y0, gn.CROP_X0
        rgb_c = rgb[y0:y0 + gn.NET_H, x0:x0 + gn.NET_W]
        dep_c = depth[y0:y0 + gn.NET_H, x0:x0 + gn.NET_W]
        cls_c = cls_map[y0:y0 + gn.NET_H, x0:x0 + gn.NET_W]

        np.savez_compressed(os.path.join(args.out, f"ep{args.start + ep:04d}.npz"),
                            rgb=rgb_c, depth=dep_c.astype(np.float16), mask=cls_c,
                            cls_labels=np.array(labels, np.float32).reshape(-1, 5))
        px_stat += np.bincount(cls_c.ravel(), minlength=n_class)
        n_lab += len(labels)
        if (ep + 1) % 40 == 0 or ep == args.scenes - 1:
            tot = px_stat.sum()
            ratio = " ".join(f"{class_names[i]}={px_stat[i] / tot * 100:.2f}%"
                             for i in [0] + selected_ids)
            print(f"  场景 {ep + 1}/{args.scenes}  标签={n_lab}  像素占比 {ratio}", flush=True)

    print(f"\n完成：{args.scenes} 场景，{n_lab} 条类别参考标签，存到 {args.out}")
    p.disconnect()


if __name__ == "__main__":
    sys.exit(main())
