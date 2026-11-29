# -*- coding: utf-8 -*-
"""用物理抓取结果校准"可行抓取点"的质量标签。

背景：collect_grasp_data.feasible_points 原来的质量是"厚度 × 端点渐降"的
手写公式，没有经过物理验证。本脚本在 DIRECT 模式下对每个可行点真实执行
趋近 -> 下降 -> 闭合 -> 抬 2cm，用与 demo_grasp 相同的打滑判据判定
纯物理成功；每个点重复多组 yaw/位置扰动，把成功率映射成质量 q：

    q = 0.1 + 0.9 * (成功次数 / 试验次数)

输出 data/grasp_quality_calib_<a|b>.json；collect_grasp_data.feasible_points
优先读这份表，缺失的类别/位置回退到手写公式。

用法：
  python scripts/sim/calibrate_grasp_quality.py                       # 三件器械，3 次/点
  python scripts/sim/calibrate_grasp_quality.py --tools scalpel --stride 2 --trials 1
"""
import argparse
import json
import math
import os
import shutil
import sys
import time

# --- 迁移后：确保项目根在 sys.path 内（直接运行 python scripts/xxx.py 时需要）
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import pybullet as p

import collect_grasp_data as cd
import demo_grasp as dg
from core import grasp_api
from core.robot import UR5Robotiq85, UR5Robotiq140, _make_gripper

# DIRECT 标定不需要实时节流（demo_grasp 的辅助函数里会 sleep）
time.sleep = lambda *args, **kwargs: None

GRIPPER = _make_gripper()
_GMODEL = os.environ.get("GRIPPER_MODEL", "85").lower()
RobotCls = UR5Robotiq140 if _GMODEL in ("140", "robotiq140", "robotiq_140") else UR5Robotiq85
INIT_POSE = [0, -1.57, 1.57, -1.57, -1.57, 0]
APPROACH_HEIGHT = dg.APPROACH_HEIGHT
# 只在原地做小角度扰动（±3°）：模拟网络 yaw 误差，同时避免大角度下
# 夹爪自身与器械发生非质量相关的碰撞（实测 ±10° 会把工具撞飞）
TRIAL_OFFSETS = [
    (0.000, 0.000, 0.0),
    (0.000, 0.000, math.radians(3)),
    (0.000, 0.000, math.radians(-3)),
]


def _load_robot():
    robot = RobotCls((0, 0.5, 0), (0, 0, 0))
    robot.load()
    robot.step_simulation = lambda: p.stepSimulation()
    for link in GRIPPER.finger_links:
        p.changeDynamics(robot.id, link, **dg.CFG.finger_dynamics())
    _reset_robot(robot)
    return robot


def _reset_robot(robot):
    for jid, ang in zip(robot.arm_controllable_joints, INIT_POSE):
        p.resetJointState(robot.id, jid, ang, targetVelocity=0)
        p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL,
                                ang, force=500, maxVelocity=3.0)
    for _ in range(40):
        dg.reset_gripper_joints(robot, robot.gripper_range[1])
        p.stepSimulation()


def _spawn_tool(tool_type, x, y, yaw):
    spec = dg.TOOL_SPECS[tool_type]
    stand_half = [dg.REST_HALF[0], dg.REST_HALF[1], dg.REST_HEIGHT / 2]
    sx, sy = dg.rest_position(tool_type, x, y, yaw)
    stand = p.createMultiBody(
        0,
        p.createCollisionShape(p.GEOM_BOX, halfExtents=stand_half),
        p.createVisualShape(p.GEOM_BOX, halfExtents=stand_half,
                            rgbaColor=[0.30, 0.45, 0.34, 1]),
        [sx, sy, dg.TABLE_HEIGHT + dg.REST_HEIGHT / 2],
        p.getQuaternionFromEuler([0, 0, yaw]))
    pos = [x, y, dg.TABLE_HEIGHT + dg.REST_HEIGHT + spec["height"] / 2 + 0.002]
    tool = dg.create_tool(tool_type, pos, yaw)
    for _ in range(120):
        p.stepSimulation()
    return tool, stand


def _drive(robot, target_joints, grip_cmd, steps):
    """关节插值（与 demo_grasp.step_to_joints 相同的重置式控制）。"""
    start = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
    for i in range(steps + 1):
        t = i / steps
        s = t * t * (3 - 2 * t)
        cur = [start[j] + (target_joints[j] - start[j]) * s for j in range(6)]
        dg.step_to_joints(robot, cur, grip_cmd)


def _hold_arm(robot, joints, force=3000, max_velocity=1.0):
    for j, jid in enumerate(robot.arm_controllable_joints):
        p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, joints[j],
                                force=force, maxVelocity=max_velocity)


def _attempt(robot, tool_id, tool_type, gp):
    """执行一次真实抓取。返回 (success, info)。判据与 demo_grasp 打滑检验一致。"""
    tool_w = gp.width
    l_pre = dg.opening_to_grip_len(tool_w + 0.004)
    l_mid = dg.opening_to_grip_len(tool_w + 0.001)
    l_final = dg.opening_to_grip_len(tool_w - 0.0005)
    orn = [gp.roll, gp.pitch, gp.yaw]

    j_app = dg.ik_solve_simple(robot, [gp.x, gp.y, APPROACH_HEIGHT], orn)
    if j_app is None:
        return False, "IK趋近失败"
    dg.move_to_joints(robot, j_app, robot.gripper_range[1],
                      settle_steps=10, interp_steps=40)
    if os.environ.get("CALIB_DEBUG") == "1":
        print(f"    [debug] 趋近后 工具z={p.getBasePositionAndOrientation(tool_id)[0][2]:.4f}", flush=True)

    for _ in range(15):
        dg.reset_gripper_joints(robot, l_pre)
        p.stepSimulation()
    ee = np.array(p.getLinkState(robot.id, robot.eef_id,
                                 computeForwardKinematics=1)[0])
    pad = dg.get_gripper_pad_midpoint(robot)
    pad_offset = pad - ee
    pad_half_h = pad[2] - GRIPPER.pad_bottom_z(robot.id)

    pad_z = float(gp.z)
    if pad_z - pad_half_h < dg.TABLE_HEIGHT + dg.PAD_TABLE_CLEARANCE:
        pad_z = dg.TABLE_HEIGHT + dg.PAD_TABLE_CLEARANCE + pad_half_h

    mid_pad_z = pad_z + 0.06
    ee_high = [gp.x - pad_offset[0], gp.y - pad_offset[1], APPROACH_HEIGHT]
    ee_mid = [gp.x - pad_offset[0], gp.y - pad_offset[1], mid_pad_z - pad_offset[2]]
    j_high = dg.ik_solve_simple(robot, ee_high, orn)
    j_mid = dg.ik_solve_simple(robot, ee_mid, orn)
    if j_high is None or j_mid is None:
        return False, "IK下降失败"

    _drive(robot, j_high, l_pre, 30)
    if os.environ.get("CALIB_DEBUG") == "1":
        print(f"    [debug] 高位后 工具z={p.getBasePositionAndOrientation(tool_id)[0][2]:.4f}", flush=True)
    pad_now = dg.get_gripper_pad_midpoint(robot)
    resid = np.clip(np.array([gp.x - pad_now[0], gp.y - pad_now[1]]), -0.03, 0.03)
    ee_low = [ee_mid[0] + resid[0], ee_mid[1] + resid[1], pad_z - pad_offset[2]]
    j_low = dg.ik_solve_simple(robot, ee_low, orn)
    if j_low is None:
        j_low = j_mid
    _drive(robot, j_low, l_pre, 60)

    if os.environ.get("CALIB_DEBUG") == "1":
        pm = dg.get_gripper_pad_midpoint(robot)
        tc = dg.get_tool_center(tool_id, tool_type)
        print(f"    [debug] 下降后 垫=({pm[0]:.3f},{pm[1]:.3f},{pm[2]:.3f}) "
              f"工具=({tc[0]:.3f},{tc[1]:.3f},{tc[2]:.3f}) "
              f"xy误差={1000*np.hypot(pm[0]-tc[0], pm[1]-tc[1]):.1f}mm "
              f"垫距={1000*GRIPPER.gap(robot.id):.1f}mm "
              f"垫底z={GRIPPER.pad_bottom_z(robot.id):.4f}", flush=True)

    # 闭合：先到中间开度，再夹紧，最后保持
    j_hold = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
    for i in range(120):
        s = i / 120
        dg.grip_position_control(robot, max(l_pre - (l_pre - l_mid) * s,
                                           robot.gripper_range[0]))
        _hold_arm(robot, j_hold)
        p.stepSimulation()
    for i in range(120):
        s = i / 120
        dg.grip_position_control(robot, max(l_mid - (l_mid - l_final) * s,
                                           robot.gripper_range[0]))
        _hold_arm(robot, j_hold)
        p.stepSimulation()
    for _ in range(60):
        dg.grip_position_control(robot, l_final)
        _hold_arm(robot, j_hold)
        p.stepSimulation()

    if os.environ.get("CALIB_DEBUG") == "1":
        dg.contact_report(robot, tool_id, "标定闭合")

    # 抬 10cm 做纯物理打滑检验。2cm 时长器械仍搭在托架上，
    # 会被"拖拽/翘起"误判成抓取失败；10cm 能真正离开托架。
    pad_cur = dg.get_gripper_pad_midpoint(robot)
    rel0 = dg.get_tool_center(tool_id, tool_type) - pad_cur
    _, orn0 = p.getBasePositionAndOrientation(tool_id)
    z0 = dg.get_tool_center(tool_id, tool_type)[2]
    probe_pad_z = pad_cur[2] + 0.10
    probe_ee = [pad_cur[0] - pad_offset[0], pad_cur[1] - pad_offset[1],
                probe_pad_z - pad_offset[2]]
    j_probe = dg.ik_solve_simple(robot, probe_ee, orn)
    if j_probe is None:
        return False, "IK抬起失败"

    start_j = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
    for i in range(150):
        t = i / 150
        s = t * t * (3 - 2 * t)
        cur = [start_j[j] + (j_probe[j] - start_j[j]) * s for j in range(6)]
        dg.grip_position_control(robot, l_final)
        _hold_arm(robot, cur, force=3000, max_velocity=1.5)
        p.stepSimulation()

    pad_lift = dg.get_gripper_pad_midpoint(robot)
    tc = dg.get_tool_center(tool_id, tool_type)
    _, orn_now = p.getBasePositionAndOrientation(tool_id)
    drift = float(np.linalg.norm(tc - pad_lift - rel0))
    # 长器械轻微转动就会让"垫→工具中心"矢量变化很大。先按工具自身转动
    # 把刚体旋转扣除，剩下的才是真正的相对滑移。
    inv_orn0 = p.invertTransform([0, 0, 0], orn0)[1]
    v_local = p.multiplyTransforms([0, 0, 0], inv_orn0, list(rel0), [0, 0, 0, 1])[0]
    v_expected = p.multiplyTransforms([0, 0, 0], orn_now, v_local, [0, 0, 0, 1])[0]
    slip = float(np.linalg.norm((tc - pad_lift) - np.array(v_expected)))
    dangle = dg.quat_angle_deg(orn0, orn_now)
    rise = float(tc[2] - z0)
    # 判据只认"确实被提起且没有大角度翻转"。长器械起吊瞬间在夹爪里
    # 滑移几毫米很常见，只要仍被夹住并随夹爪上升，就算该点可抓。
    success = (dangle <= 5.0) and (rise >= 0.080)
    info = (f"slip={slip*1000:.1f}mm drift={drift*1000:.1f}mm "
            f"dangle={dangle:.1f}° rise={rise*1000:.1f}mm")
    return success, info


def _tool_span(tool_type):
    spans = cd.tool_spans(tool_type)
    return min(a for a, _, _, _ in spans), max(b for _, b, _, _ in spans)


def _local_x(tool_id, pt):
    """世界点在工具长轴上的局部坐标。"""
    base_pos, base_orn = p.getBasePositionAndOrientation(tool_id)
    yaw = p.getEulerFromQuaternion(base_orn)[2]
    return ((pt[0] - base_pos[0]) * math.cos(yaw) +
            (pt[1] - base_pos[1]) * math.sin(yaw))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tools", nargs="+", default=["scalpel", "hemostat", "forceps"],
                    choices=["scalpel", "hemostat", "forceps"])
    ap.add_argument("--trials", type=int, default=3, choices=[1, 2, 3],
                    help="每个抓取点的试验次数（使用 TRIAL_OFFSETS 前 N 组）")
    ap.add_argument("--stride", type=int, default=1, help="可行点抽样间隔（1=全部）")
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
        f"grasp_quality_calib_{dg.TOOL_MODEL}.json"))
    ap.add_argument("--force", action="store_true",
                    help="覆盖已存在的标定表（默认拒绝，避免误覆盖 data 下的活跃表）")
    args = ap.parse_args()

    if os.path.exists(args.out):
        if not args.force:
            raise SystemExit(f"标定表已存在: {args.out}\n"
                             f"确认覆盖请加 --force（原文件会先备份为 .bak）")
        bak = args.out + ".bak"
        try:
            shutil.copy2(args.out, bak)
            print(f"原标定表已备份: {bak}")
        except OSError as e:
            print(f"[警告] 备份失败({e})，继续覆盖")

    cd.build_scene()
    robot = _load_robot()
    result = {
        "meta": {
            "trials": args.trials,
            "criterion": "lift 100mm, dangle<=5deg & rise>=80mm（slip 仅记录）",
            "note": "工具固定摆在桌面中心，用 ±3° yaw 扰动重复；质量=0.1+0.9*成功率",
        },
        "tools": {},
    }

    for tool_type in args.tools:
        spec = dg.TOOL_SPECS[tool_type]
        x_lo, x_hi = _tool_span(tool_type)
        span = max(1e-9, x_hi - x_lo)

        # 先在标准位姿下确定要测的局部抓取位置（lx 与摆放无关）
        tool, stand = _spawn_tool(tool_type, *dg.TABLE_CENTER, 0.0)
        targets = []
        for idx, (p_top, _, _) in enumerate(cd.feasible_points(tool_type, tool)):
            if idx % args.stride:
                continue
            lx = _local_x(tool, p_top)
            targets.append((lx, (lx - x_lo) / span))

        samples = []
        for n_used, (lx, s_norm) in enumerate(targets, 1):
            wins, logs = 0, []
            for t in range(args.trials):
                dx, dy, dyaw = TRIAL_OFFSETS[t]
                p.removeBody(tool)
                p.removeBody(stand)
                _reset_robot(robot)
                tool, stand = _spawn_tool(tool_type,
                                          dg.TABLE_CENTER[0] + dx,
                                          dg.TABLE_CENTER[1] + dy,
                                          dyaw)
                # 当前位姿下找到同一个 lx 的点
                best, best_d = None, 1e9
                for q_top, _, _ in cd.feasible_points(tool_type, tool):
                    d = abs(_local_x(tool, q_top) - lx)
                    if d < best_d:
                        best, best_d = q_top, d
                if best is None or best_d > 0.004:
                    logs.append("点丢失")
                    continue
                yaw_now = p.getEulerFromQuaternion(
                    p.getBasePositionAndOrientation(tool)[1])[2]
                gp = grasp_api.GraspParam(
                    float(best[0]), float(best[1]), float(best[2]),
                    float(np.pi), float(np.pi / 2), float(yaw_now),
                    float(spec["width"]), source="calib")
                ok, info = _attempt(robot, tool, tool_type, gp)
                wins += 1 if ok else 0
                logs.append(("OK " if ok else "NG ") + info)

            rate = wins / max(1, args.trials)
            q = float(np.clip(0.1 + 0.9 * rate, 0.1, 1.0))
            samples.append({"s": round(float(s_norm), 4), "q": round(q, 4),
                            "wins": wins, "trials": args.trials,
                            "lx": round(float(lx), 4)})
            print(f"  {tool_type} 点{n_used}/{len(targets)} s={s_norm:.2f} "
                  f"lx={lx*1000:.0f}mm q={q:.2f} ({wins}/{args.trials})  "
                  + " | ".join(logs), flush=True)

        result["tools"][tool_type] = {
            "x_lo": round(x_lo, 4), "x_hi": round(x_hi, 4), "samples": samples}
        p.removeBody(tool)
        p.removeBody(stand)
        print(f"  {spec['name_cn']}：{len(targets)} 个点完成", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n完成：标定表已写入 {args.out}")
    p.disconnect()


if __name__ == "__main__":
    sys.exit(main())
