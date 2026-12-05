# -*- coding: utf-8 -*-
"""采集抓取网络训练数据（深度图 + 抓取标签）

流程：DIRECT 模式搭好手术台场景 -> 随机摆放 3 件工具 -> 拍深度图 ->
     用仿真真值把每件工具的抓取点/长轴方向/宽度投影成标签 -> 存 npz。

标签只在训练时使用；网络推理只吃深度图。
每场景存 1 个文件：depth (256x256 float16 米) + labels (N x 5: u, v, phi, width, q)
  u,v   网络输入（原图工作区裁剪）下的可行抓取点像素
  phi   工具长轴在图像平面里的方向（弧度）
  width 夹爪两指内表面目标间距（米）
  q     该点抓取质量 ∈ (0,1]（优先用物理标定表，缺失时回退手写公式）

用法：
  python scripts/sim/collect_grasp_data.py --scenes 300
  python scripts/sim/collect_grasp_data.py --scenes 20 --out D:/tmp/grasp_data --seed 1
"""
import argparse
import json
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
from core import grasp_net as gn
from core import tool_model
from core import perception

# 可行抓取区采样（沿工具长轴）：间距、距两端的最小距离、端点质量渐降区间（米）
GRASP_STEP = 0.010
END_MARGIN = 0.008
END_TAPER = 0.025

# 物理标定的质量表（calibrate_grasp_quality.py 生成）。存在时优先使用，
# 缺失的类别/位置再回退到下面的手写公式。A/B 档几何不同，标定表分开存放。
CALIB_PATH = os.path.join(_ROOT, "data", f"grasp_quality_calib_{dg.TOOL_MODEL}.json")
_CALIB = None


def _load_calib():
    global _CALIB
    if _CALIB is None:
        try:
            with open(CALIB_PATH, encoding="utf-8") as f:
                _CALIB = json.load(f)
        except (OSError, ValueError):
            _CALIB = {}
    return _CALIB


def calibrated_quality(tool_type, s_norm):
    """按工具长轴归一化位置 s∈[0,1] 取物理标定质量；无数据返回 None。"""
    samples = (_load_calib().get("tools", {}).get(tool_type) or {}).get("samples")
    if not samples:
        return None
    xs = [float(it["s"]) for it in samples]
    qs = [float(it["q"]) for it in samples]
    if not xs:
        return None
    if s_norm <= xs[0]:
        return qs[0]
    if s_norm >= xs[-1]:
        return qs[-1]
    return float(np.interp(s_norm, xs, qs))


def build_scene():
    """搭手术台（与 demo_grasp.main 保持一致，便于训练/部署画面同分布）。"""
    p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.8)
    p.setTimeStep(1 / 240.)
    p.setPhysicsEngineParameter(numSolverIterations=100, enableFileCaching=0)

    p.loadURDF("plane.urdf")
    # 墙面
    wall_h, wall_t = 1.5, 0.05
    p.createMultiBody(0,
                      p.createCollisionShape(p.GEOM_BOX, halfExtents=[2.0, wall_t / 2, wall_h / 2]),
                      p.createVisualShape(p.GEOM_BOX, halfExtents=[2.0, wall_t / 2, wall_h / 2],
                                          rgbaColor=[0.97, 0.97, 0.98, 1]),
                      [0.5, 1.5, wall_h / 2])
    p.createMultiBody(0,
                      p.createCollisionShape(p.GEOM_BOX, halfExtents=[wall_t / 2, 2.0, wall_h / 2]),
                      p.createVisualShape(p.GEOM_BOX, halfExtents=[wall_t / 2, 2.0, wall_h / 2],
                                          rgbaColor=[0.95, 0.96, 0.97, 1]),
                      [-0.5, 0.5, wall_h / 2])
    # 手术台
    top_thick = 0.05
    tx, ty = dg.TABLE_CENTER
    p.createMultiBody(0,
                      p.createCollisionShape(p.GEOM_BOX, halfExtents=[dg.TABLE_HALF, dg.TABLE_HALF, top_thick / 2]),
                      p.createVisualShape(p.GEOM_BOX, halfExtents=[dg.TABLE_HALF, dg.TABLE_HALF, top_thick / 2],
                                          rgbaColor=[0.72, 0.75, 0.78, 1]),
                      [tx, ty, dg.TABLE_HEIGHT - top_thick / 2])
    # 亮青蓝手术单（与 demo_grasp 同源）
    p.createMultiBody(0, -1,
                      p.createVisualShape(p.GEOM_BOX,
                                          halfExtents=[dg.TABLE_HALF - 0.01, dg.TABLE_HALF - 0.01, 0.0005],
                                          rgbaColor=list(dg.CFG.DRAPE_RGB) + [1.0]),
                      [tx, ty, dg.TABLE_HEIGHT - 0.0003])


def spawn_tools():
    """随机摆放三件工具（含托架），返回 (tools{类别: id}, stands[id...])。"""
    tools, stands, placed = {}, [], []
    for tool_type in ["scalpel", "hemostat", "forceps"]:
        spec = dg.TOOL_SPECS[tool_type]
        x = y = yaw = 0.0
        for _ in range(200):
            x = dg.TABLE_CENTER[0] + np.random.uniform(-dg.TABLE_HALF * 0.6, dg.TABLE_HALF * 0.6)
            y = dg.TABLE_CENTER[1] + np.random.uniform(-dg.TABLE_HALF * 0.6, dg.TABLE_HALF * 0.6)
            yaw = np.random.uniform(0, 2 * np.pi)
            if all(np.hypot(x - px, y - py) > 0.15 for px, py in placed):
                break
        stand_half = [dg.REST_HALF[0], dg.REST_HALF[1], dg.REST_HEIGHT / 2]
        sx, sy = dg.rest_position(tool_type, x, y, yaw)
        stands.append(p.createMultiBody(
            0,
            p.createCollisionShape(p.GEOM_BOX, halfExtents=stand_half),
            p.createVisualShape(p.GEOM_BOX, halfExtents=stand_half, rgbaColor=[0.30, 0.45, 0.34, 1]),
            [sx, sy, dg.TABLE_HEIGHT + dg.REST_HEIGHT / 2],
            p.getQuaternionFromEuler([0, 0, yaw])))
        pos = [x, y, dg.TABLE_HEIGHT + dg.REST_HEIGHT + spec["height"] / 2 + 0.002]
        tools[tool_type] = dg.create_tool(tool_type, pos, yaw)
        placed.append((x, y))
    for _ in range(150):
        p.stepSimulation()
    return tools, stands


def tool_spans(tool_type):
    """各部件在工具局部 x 轴上的 (x起, x止, 中心z, 半厚)。"""
    return tool_model.tool_spans(dg.TOOL_SPECS[tool_type])


def feasible_points(tool_type, tool_id):
    """工具上所有可行抓取点（世界坐标）及质量 q ∈ (0,1]。

    xyz 是该处最厚部件的厚度中心（夹爪垫中心要落在这里）。
    质量优先取 data/grasp_quality_calib_<model>.json 的物理标定值
    （calibrate_grasp_quality.py 实测抓取成功率）；该位置没有标定时，
    回退到手写公式"部件厚度权重 × 端点渐降"。返回 [(xyz, q, yaw)]。
    """
    base_pos, base_orn = p.getBasePositionAndOrientation(tool_id)
    yaw = p.getEulerFromQuaternion(base_orn)[2]
    cy, sy = math.cos(yaw), math.sin(yaw)
    spans = tool_spans(tool_type)
    x_lo = min(a for a, _, _, _ in spans)
    x_hi = max(b for _, b, _, _ in spans)
    th_max = max(2 * hz for _, _, _, hz in spans)
    n = max(3, int(round((x_hi - x_lo) / GRASP_STEP)) + 1)
    pts = []
    for k in range(n):
        lx = x_lo + (x_hi - x_lo) * k / (n - 1)
        d_end = min(lx - x_lo, x_hi - lx)
        if d_end < END_MARGIN:
            continue
        here = [(pz, hz) for a, b, pz, hz in spans if a <= lx <= b]
        if not here:
            continue
        thick = max(2 * hz for _, hz in here)
        # 抓取高度取该处最厚部件的厚度中心（不是上表面）：
        # B 档不同部件厚度差很大，用统一上表面会算偏
        z_center = max(here, key=lambda t: t[1])[0]
        q_thick = 0.35 + 0.65 * min(1.0, thick / th_max)
        q_edge = 0.35 + 0.65 * min(1.0, (d_end - END_MARGIN) / END_TAPER)
        qual = float(np.clip(q_thick * q_edge, 0.1, 1.0))
        # 物理标定表优先：手写公式只作为缺失类别/未测位置的兜底
        s_norm = (lx - x_lo) / max(1e-9, x_hi - x_lo)
        q_cal = calibrated_quality(tool_type, s_norm)
        if q_cal is not None:
            qual = q_cal
        pts.append((np.array([base_pos[0] + cy * lx, base_pos[1] + sy * lx,
                              base_pos[2] + z_center]), qual, yaw))
    return pts


def labels_for(tools, depth):
    """用真值生成"可行抓取区"标签。

    返回 (labels, info)：labels = [(u, v, phi, width, quality)]（网络像素坐标）。
    一条器械会生成多个不同质量的点，网络学的是整条器械上的可行抓取区域。
    """
    labels, info = [], []
    for tool_type, tool_id in tools.items():
        spec = dg.TOOL_SPECS[tool_type]
        base_pos, base_orn = p.getBasePositionAndOrientation(tool_id)
        yaw = p.getEulerFromQuaternion(base_orn)[2]
        axis = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        pts = feasible_points(tool_type, tool_id)
        tool_pts = 0
        for p_top, qual, _ in pts:
            uu, vv, zc = perception.project(np.stack([p_top, p_top + 0.02 * axis]))
            if not (4 <= uu[0] < perception.IMG_W - 4 and 4 <= vv[0] < perception.IMG_H - 4):
                continue
            # 抓取点必须在图像里看得见（深度与真值相机深度一致，排除被遮挡）
            d_at = float(depth[int(round(vv[0])), int(round(uu[0]))])
            if abs(d_at - zc[0]) > 0.03:
                continue
            phi = math.atan2(vv[1] - vv[0], uu[1] - uu[0])
            un, vn = gn.to_net_pixel(uu[0], vv[0])
            # 标签必须落在网络输入裁剪内
            if not (4 <= un < gn.NET_W - 4 and 4 <= vn < gn.NET_H - 4):
                continue
            labels.append((un, vn, phi, spec["width"], qual))
            tool_pts += 1
        if tool_pts:
            # 反算验证：图像方向 -> 世界 yaw 是否与真值一致（用工具中心处那个点）
            c = dg.get_tool_center(tool_id, tool_type)
            p0 = np.array([c[0], c[1], base_pos[2] + spec["height"] / 2])
            uu, vv, _ = perception.project(np.stack([p0, p0 + 0.04 * axis]))
            phi_c = math.atan2(vv[1] - vv[0], uu[1] - uu[0])
            yaw_est = gn.image_yaw_to_world(uu[0], vv[0], phi_c, float(p0[2]))
            dyaw = abs(math.degrees(math.atan2(math.sin(yaw_est - yaw), math.cos(yaw_est - yaw))))
            info.append((tool_type, tool_pts, min(dyaw, 180 - dyaw)))
    return labels, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(_ROOT, "data",
                                                  "grasp_net_region_b" if dg.TOOL_MODEL == "b"
                                                  else "grasp_net_region"),
                    help="默认写可行抓取区数据集（5 列标签，目录随 TOOL_MODEL 走）")
    args = ap.parse_args()

    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    build_scene()

    tools, stands = {}, []
    total, n_tools, yaw_errs = 0, 0, []
    for ep in range(args.scenes):
        for tid in list(tools.values()) + stands:
            p.removeBody(tid)
        tools, stands = spawn_tools()
        rgb, depth = perception.capture()
        labels, info = labels_for(tools, depth)

        # 存网络输入的原始深度（米），归一化留给训练/推理时做
        crop = depth[gn.CROP_Y0:gn.CROP_Y0 + gn.NET_H, gn.CROP_X0:gn.CROP_X0 + gn.NET_W]
        np.savez_compressed(os.path.join(args.out, f"ep{ep:04d}.npz"),
                            depth=crop.astype(np.float16),
                            labels=np.array(labels, np.float32).reshape(-1, 5))

        total += len(labels)
        n_tools += len(info)
        yaw_errs += [i[2] for i in info]
        if (ep + 1) % 20 == 0 or ep == args.scenes - 1:
            print(f"  场景 {ep + 1}/{args.scenes}  可行点累计={total}  "
                  f"平均每件={total / max(1, n_tools):.1f} 个  "
                  f"yaw反算误差={np.mean(yaw_errs):.2f}°(max {np.max(yaw_errs):.2f}°)", flush=True)

    print(f"\n完成：{args.scenes} 个场景，{total} 个可行抓取点，已存到 {args.out}")
    p.disconnect()


if __name__ == "__main__":
    sys.exit(main())
