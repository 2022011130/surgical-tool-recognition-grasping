# -*- coding: utf-8 -*-
"""抓取点可达性分析（纯仿真，不连真机、不发任何运动指令）。

复现 demo 的 IK 校验（限位 + FK 位置残差 + 姿态偏差），对三把器械的抓取点
做邻域扫描，回答：
  1) 当前器械位置处，抓取姿态能否精确到位（残差 <=10mm / <=3mm）；
  2) 抬升到 0.26~0.30m 是否可行；
  3) 若不可达，抓取点往哪个方向、挪多少毫米可进入稳定可达区。

用法：
  python scripts/real/analyze_reachability.py [输出目录]
"""
import json
import math
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import pybullet as p

from core.robot import Piper6DoF

MEASURED = os.path.join(_ROOT, "real_data", "logs", "measure_dark",
                        "measured_tools.json")

# 真机放下时的原点姿态（与 demo 一致）
BASE_POS = (0, 0, 0)


def br_ik(robot, pos, orn_euler, seed, pos_tol=0.010, orn_tol_deg=5.0,
          use_limits=True):
    """复刻 demo_grasp.ik_solve_simple 的求解 + 校验。"""
    arm_ids = list(robot.arm_controllable_joints)
    num = p.getNumJoints(robot.id)
    lo = [0.0] * num
    hi = [0.0] * num
    rng = [0.0] * num
    rest = [0.0] * num
    for k, jid in enumerate(arm_ids):
        l, u = ((robot.arm_lower_limits[k], robot.arm_upper_limits[k])
                if use_limits else (p.getJointInfo(robot.id, jid)[8],
                                    p.getJointInfo(robot.id, jid)[9]))
        lo[jid], hi[jid], rng[jid] = l, u, u - l
        rest[jid] = seed[k]
    for jid in range(num):
        if jid in arm_ids:
            continue
        info = p.getJointInfo(robot.id, jid)
        if info[2] != p.JOINT_FIXED:
            lo[jid], hi[jid] = info[8], info[9]
            rng[jid] = info[9] - info[8]
    q = p.calculateInverseKinematics(
        robot.id, robot.eef_id, pos, p.getQuaternionFromEuler(orn_euler),
        lo, hi, rng, rest, maxNumIterations=300)[:6]
    joints = [l + (j - l) % (2 * math.pi)
              for j, l in zip(q, robot.arm_lower_limits)]
    if any(j < l - 1e-3 or j > u + 1e-3
           for j, l, u in zip(joints, robot.arm_lower_limits,
                              robot.arm_upper_limits)):
        return None
    prev = [p.getJointState(robot.id, j)[0] for j in arm_ids]
    try:
        for jid, ang in zip(arm_ids, joints):
            p.resetJointState(robot.id, jid, ang, targetVelocity=0)
        st = p.getLinkState(robot.id, robot.eef_id, computeForwardKinematics=1)
        actual = np.array(st[0])
        residual = float(np.linalg.norm(actual - np.array(pos)))
        tq = np.array(p.getQuaternionFromEuler(orn_euler))
        aq = np.array(st[1])
        dot = abs(float(np.dot(tq, aq)))
        dot = min(1.0, max(-1.0, dot))
        orn_err = math.degrees(2 * math.acos(dot))
    finally:
        for jid, s in zip(arm_ids, prev):
            p.resetJointState(robot.id, jid, s, targetVelocity=0)
    phys = robot.urdf_q_to_physical(joints)
    ok_phys, bad = robot.check_physical_limits(phys, tol=1e-3)
    return {
        "residual_mm": residual * 1000.0,
        "orn_err_deg": orn_err,
        "ok": (residual <= pos_tol and orn_err <= orn_tol_deg
               and (ok_phys or not use_limits)),
        "phys_deg": [math.degrees(v) for v in phys],
        "bad_joints": bad,
    }


def best_ik(robot, pos, yaw, seeds, pos_tol=0.010, orn_tol=5.0):
    """尝试原朝向与翻转朝向、多个种子；返回残差最小且通过校验的解。"""
    orns = [[math.pi, 0.0, yaw], [math.pi, 0.0, yaw + math.pi]]
    best = None
    for orn in orns:
        for seed in seeds:
            r = br_ik(robot, pos, orn, seed, pos_tol, orn_tol)
            if r is None:
                continue
            if best is None or r["residual_mm"] < best["residual_mm"]:
                best = r
    return best


def pos_only_ik(robot, pos, seed, orn_ref=None, pos_tol=0.010):
    """只约束位置（不约束姿态）的 IK：判断"边抬边转腕"是否可行。"""
    arm_ids = list(robot.arm_controllable_joints)
    num = p.getNumJoints(robot.id)
    lo = [0.0] * num
    hi = [0.0] * num
    rng = [0.0] * num
    rest = [0.0] * num
    for k, jid in enumerate(arm_ids):
        lo[jid] = robot.arm_lower_limits[k]
        hi[jid] = robot.arm_upper_limits[k]
        rng[jid] = hi[jid] - lo[jid]
        rest[jid] = seed[k]
    for jid in range(num):
        if jid in arm_ids:
            continue
        info = p.getJointInfo(robot.id, jid)
        if info[2] != p.JOINT_FIXED:
            lo[jid], hi[jid] = info[8], info[9]
            rng[jid] = info[9] - info[8]
    q = p.calculateInverseKinematics(
        robot.id, robot.eef_id, pos, lowerLimits=lo, upperLimits=hi,
        jointRanges=rng, restPoses=rest, maxNumIterations=400)[:6]
    joints = [l + (j - l) % (2 * math.pi)
              for j, l in zip(q, robot.arm_lower_limits)]
    if any(j < l - 1e-3 or j > u + 1e-3
           for j, l, u in zip(joints, robot.arm_lower_limits,
                              robot.arm_upper_limits)):
        return None
    prev = [p.getJointState(robot.id, j)[0] for j in arm_ids]
    try:
        for jid, ang in zip(arm_ids, joints):
            p.resetJointState(robot.id, jid, ang, targetVelocity=0)
        st = p.getLinkState(robot.id, robot.eef_id, computeForwardKinematics=1)
        actual = np.array(st[0])
        residual = float(np.linalg.norm(actual - np.array(pos)))
        tilt = None
        if orn_ref is not None:
            tq = np.array(p.getQuaternionFromEuler(orn_ref))
            aq = np.array(st[1])
            dot = min(1.0, max(-1.0, abs(float(np.dot(tq, aq)))))
            tilt = math.degrees(2 * math.acos(dot))
    finally:
        for jid, s in zip(arm_ids, prev):
            p.resetJointState(robot.id, jid, s, targetVelocity=0)
    phys = robot.urdf_q_to_physical(joints)
    ok_phys, bad = robot.check_physical_limits(phys, tol=1e-3)
    return {"residual_mm": residual * 1000.0, "tilt_deg": tilt,
            "ok": residual <= pos_tol and ok_phys, "bad_joints": bad,
            "phys_deg": [math.degrees(v) for v in phys]}


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        _ROOT, "real_data", "logs", "reachability")
    os.makedirs(out_dir, exist_ok=True)
    with open(MEASURED, encoding="utf-8") as f:
        tools = json.load(f)

    cid = p.connect(p.DIRECT)
    try:
        robot = Piper6DoF(BASE_POS, (0, 0, 0))
        robot.load()
        seeds = [list(robot.arm_rest_poses)]
        # 再加几个常见解分支作为种子，避免单一种子误判无解
        for deg in ([0, 60, -120, 0, 30, 0], [0, 90, -90, 0, 0, 0],
                    [0, 40, -80, 0, 0, 0]):
            seeds.append(robot.physical_q_to_urdf([math.radians(v) for v in deg]))

        zs = [0.130, 0.140, 0.150, 0.160]
        lines = []
        report = {}
        for name, tp in tools.items():
            gx, gy = float(tp["pos"][0]), float(tp["pos"][1])
            yaw = float(tp["yaw"])
            print(f"\n=== {name} 抓取点=({gx*1000:.0f},{gy*1000:.0f})mm "
                  f"yaw={math.degrees(yaw):.1f}° ===")
            lines.append(f"=== {name} 抓取点=({gx*1000:.0f},{gy*1000:.0f})mm "
                         f"yaw={math.degrees(yaw):.1f}° ===")
            # 抓取高度扫描
            for z in zs:
                r = best_ik(robot, [gx, gy, z], yaw, seeds,
                            pos_tol=0.003, orn_tol=3.0)
                if r is None:
                    txt = f"  z={z*1000:.0f}mm: 无解"
                else:
                    txt = (f"  z={z*1000:.0f}mm: 残差={r['residual_mm']:5.1f}mm "
                           f"姿态偏差={r['orn_err_deg']:4.1f}° "
                           f"物理角={[round(v) for v in r['phys_deg']]} "
                           f"{'通过' if r['ok'] else '超差'}"
                           f"{' 越限J' + str([i + 1 for i in r['bad_joints']]) if r['bad_joints'] else ''}")
                print(txt)
                lines.append(txt)
            # 抬升高度
            for z in (0.24, 0.28):
                r = best_ik(robot, [gx, gy, z], yaw, seeds,
                            pos_tol=0.010, orn_tol=20.0)
                txt = (f"  抬升 z={z*1000:.0f}mm: "
                       + ("无解" if r is None else
                          f"残差={r['residual_mm']:.1f}mm "
                          f"姿态偏差={r['orn_err_deg']:.1f}° "
                          f"{'通过' if r['ok'] else '超差'}"))
                print(txt)
                lines.append(txt)
            # 抬升：只约束位置（允许"边抬边转腕"，人手就是这样搬的）
            for z in (0.24, 0.28):
                r2 = None
                for sd in seeds:
                    rr = pos_only_ik(robot, [gx, gy, z], sd,
                                     orn_ref=[math.pi, 0.0, yaw])
                    if rr and rr["ok"] and (r2 is None or
                                            rr["residual_mm"] < r2["residual_mm"]):
                        r2 = rr
                txt = (f"  抬升(只约束位置) z={z*1000:.0f}mm: " + (
                    "无解" if r2 is None else
                    f"残差={r2['residual_mm']:.1f}mm 需转腕={r2['tilt_deg']:.0f}° "
                    f"物理角={[round(v) for v in r2['phys_deg']]}"))
                print(txt)
                lines.append(txt)
            # 抬升 0.24m 沿 -x（朝机器人）的可达边界
            ok_dx = []
            for dx in range(-140, 21, 10):
                rr = best_ik(robot, [gx + dx / 1000.0, gy, 0.24], yaw, seeds,
                             pos_tol=0.010, orn_tol=20.0)
                if rr is not None and rr["ok"]:
                    ok_dx.append(dx)
            txt = ("  抬升0.24m 可达 dx(mm): "
                   + (str(ok_dx) if ok_dx else "无（该 y 处抬升全部不可达）"))
            print(txt)
            lines.append(txt)
            # 邻域可达扫描：找最近的可行点
            found = []
            for dx in range(-80, 21, 10):
                for dy in range(-40, 41, 10):
                    r = best_ik(robot, [(gx + dx / 1000.0),
                                        (gy + dy / 1000.0), 0.140],
                                yaw, seeds, pos_tol=0.003, orn_tol=3.0)
                    if r is not None and r["ok"]:
                        found.append((math.hypot(dx, dy), dx, dy,
                                      r["residual_mm"]))
            found.sort()
            print(f"  3mm 级可达邻域点数: {len(found)}")
            lines.append(f"  3mm 级可达邻域点数: {len(found)}")
            for dist, dx, dy, res in found[:12]:
                txt = (f"    可达偏移 dx={dx:+d} dy={dy:+d}mm "
                       f"(距原点 {dist:.0f}mm, 残差 {res:.1f}mm)")
                print(txt)
                lines.append(txt)
            report[name] = {"grasp_xy_mm": [gx * 1000, gy * 1000],
                            "yaw_deg": math.degrees(yaw),
                            "reachable_offsets": [
                                {"dx": d[1], "dy": d[2], "res_mm": round(d[3], 2)}
                                for d in found[:20]]}

        # ---- 放置点可达性（放置朝向沿用抓取朝向）----
        place_map = {"scalpel": (0.2679, 0.0455, 0.1345),
                     "hemostat": (0.2962, -0.0126, 0.1352),
                     "forceps": (0.2705, -0.0631, 0.1350)}
        lines.append("\n=== 放置点可达性（抓取朝向，直下）===")
        print("\n=== 放置点可达性（抓取朝向，直下）===")
        for name, (px, py, pz) in place_map.items():
            yaw = float(tools[name]["yaw"])
            r = best_ik(robot, [px, py, pz], yaw, seeds,
                        pos_tol=0.003, orn_tol=3.0)
            txt = (f"  {name} -> ({px*1000:.0f},{py*1000:.0f},{pz*1000:.0f})mm: "
                   + ("无解" if r is None else
                      f"残差={r['residual_mm']:.1f}mm "
                      f"姿态偏差={r['orn_err_deg']:.1f}° "
                      f"物理角={[round(v) for v in r['phys_deg']]} "
                      f"{'通过' if r['ok'] else '超差'}"))
            print(txt)
            lines.append(txt)
    finally:
        p.disconnect(cid)

    path_txt = os.path.join(out_dir, "reachability_report.txt")
    with open(path_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    path_json = os.path.join(out_dir, "reachability.json")
    with open(path_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n[reach] 报告: {path_txt}\n[reach] JSON: {path_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
