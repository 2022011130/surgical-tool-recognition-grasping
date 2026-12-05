# -*- coding: utf-8 -*-
"""部署场景缺检率复测（固定 demo 配色 + 机械臂）

在部署场景（含机械臂）下统计三件器械的检出比例。
用法：python scripts/sim/diag_deploy.py [--scenes 20]
"""
import argparse
import math
import os
import sys

# --- 迁移后：确保项目根在 sys.path 内（直接运行 python scripts/xxx.py 时需要）
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import pybullet as p
import pybullet_data

import demo_grasp as dg
from core import perception


def build_demo_env(rng, place_tools=True, place_arm=True):
    """跟 demo_grasp.py 启动场景完全一致（固定配色，机械臂在）。"""
    p.resetSimulation()
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.8)
    p.setTimeStep(1 / 240.)
    p.setPhysicsEngineParameter(numSolverIterations=100, enableFileCaching=0)

    p.loadURDF("plane.urdf")

    # 固定配色墙面
    wall_h, wall_t = 1.5, 0.05
    wc = [0.60, 0.62, 0.65, 1.0]
    p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=[2.0, wall_t / 2, wall_h / 2]),
                      p.createVisualShape(p.GEOM_BOX, halfExtents=[2.0, wall_t / 2, wall_h / 2], rgbaColor=wc),
                      [0.5, 1.5, wall_h / 2])
    p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=[wall_t / 2, 2.0, wall_h / 2]),
                      p.createVisualShape(p.GEOM_BOX, halfExtents=[wall_t / 2, 2.0, wall_h / 2], rgbaColor=wc),
                      [-0.5, 0.5, wall_h / 2])

    top_thick = 0.05
    tx, ty = dg.TABLE_CENTER
    tc = [0.50, 0.50, 0.52, 1.0]   # 灰色台面（固定）
    p.createMultiBody(0,
                      p.createCollisionShape(p.GEOM_BOX, halfExtents=[dg.TABLE_HALF, dg.TABLE_HALF, top_thick / 2]),
                      p.createVisualShape(p.GEOM_BOX, halfExtents=[dg.TABLE_HALF, dg.TABLE_HALF, top_thick / 2],
                                          rgbaColor=tc),
                      [tx, ty, dg.TABLE_HEIGHT - top_thick / 2])
    dc = list(dg.CFG.DRAPE_RGB) + [1.0]   # 亮青蓝手术单（与 demo_grasp 同源）
    p.createMultiBody(0, -1,
                      p.createVisualShape(p.GEOM_BOX,
                                          halfExtents=[dg.TABLE_HALF - 0.01, dg.TABLE_HALF - 0.01, 0.0005],
                                          rgbaColor=dc),
                      [tx, ty, dg.TABLE_HEIGHT - 0.0003])

    if place_arm:
        urdf = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "urdf", "ur5_robotiq_85.urdf")
        arm = p.loadURDF(urdf, [-0.20, 0.25, dg.TABLE_HEIGHT - 0.02],
                         p.getQuaternionFromEuler([0, 0, 0]),
                         useFixedBase=True)
        # 先抬到一个不会挡住器械的姿势（待机）
        home = [0, -0.8, 0.6, -0.7, -1.57, 0]
        for j in range(p.getNumJoints(arm)):
            p.resetJointState(arm, j, home[j] if j < len(home) else 0)
        for _ in range(120):
            p.stepSimulation()
        perception.set_robot(arm)   # 扣掉机械臂自身，避免被误判成器械

    if place_tools:
        tools = {}
        placed = []
        for tool_type in ["scalpel", "hemostat", "forceps"]:
            spec = dg.TOOL_SPECS[tool_type]
            for _ in range(200):
                x = dg.TABLE_CENTER[0] + rng.uniform(-dg.TABLE_HALF * 0.6, dg.TABLE_HALF * 0.6)
                y = dg.TABLE_CENTER[1] + rng.uniform(-dg.TABLE_HALF * 0.6, dg.TABLE_HALF * 0.6)
                yaw = rng.uniform(0, 2 * math.pi)
                if all(math.hypot(x - px, y - py) > 0.15 for px, py in placed):
                    break
            # 托架（放在器械几何中心下方，避免长器械重心悬空翘起）
            stand_half = [dg.REST_HALF[0], dg.REST_HALF[1], dg.REST_HEIGHT / 2]
            sx, sy = dg.rest_position(tool_type, x, y, yaw)
            p.createMultiBody(0,
                              p.createCollisionShape(p.GEOM_BOX, halfExtents=stand_half),
                              p.createVisualShape(p.GEOM_BOX, halfExtents=stand_half, rgbaColor=dc),
                              [sx, sy, dg.TABLE_HEIGHT + dg.REST_HEIGHT / 2],
                              p.getQuaternionFromEuler([0, 0, yaw]))
            pos = [x, y, dg.TABLE_HEIGHT + dg.REST_HEIGHT + spec["height"] / 2 + 0.002]
            tools[tool_type] = dg.create_tool(tool_type, pos, yaw)
            placed.append((x, y))
        for _ in range(150):
            p.stepSimulation()
        return tools
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # 强制用网络分割（不碰默认 SEG_SOURCE 环境变量也能显式传）
    p.connect(p.DIRECT)
    rng = np.random.RandomState(args.seed)
    cls_names = ["scalpel", "hemostat", "forceps"]
    found_total = 0
    total = 0
    per_cls = {c: [0, 0] for c in cls_names}   # [检出数, 场景数]

    for ep in range(args.scenes):
        build_demo_env(rng, place_tools=True, place_arm=True)
        tools = set(cls_names)
        det = perception.detect_tools(source="net")
        det_cls = set(det.keys())
        miss = tools - det_cls
        got = tools & det_cls
        found_total += len(got)
        total += len(tools)
        for c in cls_names:
            per_cls[c][1] += 1
            if c in det_cls:
                per_cls[c][0] += 1
        status = "✓" if not miss else ("✗ miss: " + ",".join(miss))
        print(f"scene {ep + 1}/{args.scenes}: 检出 {len(got)}/3 {status}", flush=True)

    print(f"\n==> 部署场景缺检率 {total - found_total}/{total} = {(total - found_total) / total * 100:.1f}% (检出 {found_total}/{total})")
    for c in cls_names:
        got_all = per_cls[c][0]
        all_n = per_cls[c][1]
        print(f"  {c}: {got_all}/{all_n} ({got_all / max(1, all_n) * 100:.1f}%)")
    p.disconnect()


if __name__ == "__main__":
    main()
