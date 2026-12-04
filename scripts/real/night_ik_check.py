# -*- coding: utf-8 -*-
"""真机夜间调试：离线 IK 可达性预检（sim 后端，不打开 CAN / 不驱动机械臂）。

读取 $PERCEPTION_JSON（night_perception 产物）中目标工具的均值位姿，
在 $APPROACH_HEIGHT 绝对高度上求解趋近 IK（含 flip），输出：
- 是否存在满足位置≤10mm / 姿态≤5° 的解
- 选中的物理关节角、最小关节余量(°)
- 末端实际残差

$IK_AXIS_OFFSETS_M（逗号分隔，米）不为空时，会沿工具长轴在 ±offset 处各求一次，
要求**所有偏移点**都可达，并取其中最小余量作为整体余量。用于止血钳：实抓的
钳杆修正会把抓取点沿长轴移动 25~47mm，只看质心会误判可达。

输出 JSON 到 stdout 最后一行：IK_RESULT_JSON {...}
exit 0 = 可用；exit 2 = 不可用。
"""
import json
import math
import os
import sys

import numpy as np
import pybullet as p

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.environ.setdefault("ROBOT_MODEL", "piper")
os.environ.setdefault("ARM_BACKEND", "sim")
os.environ.setdefault("REAL_GRASP_ENABLE", "0")
# 避免触发任何真机路径
os.environ["REAL_GRASP_ENABLE"] = "0"

import demo_grasp as dg  # noqa: E402
from core.robot import Piper6DoF  # noqa: E402

TOOL = os.environ.get("TARGET_TOOL", "hemostat")
PERCEPTION_JSON = os.environ["PERCEPTION_JSON"]
APPROACH_H = float(os.environ.get("APPROACH_HEIGHT", "0.18"))
MIN_MARGIN_DEG = float(os.environ.get("IK_MIN_MARGIN_DEG", "2.0"))
_off_raw = (os.environ.get("IK_AXIS_OFFSETS_M") or "").strip()
OFFSETS = [float(v) for v in _off_raw.split(",") if v.strip()] if _off_raw else [0.0]


def main():
    with open(PERCEPTION_JSON, encoding="utf-8") as f:
        perc = json.load(f)
    if not perc.get("detected"):
        print("IK_RESULT_JSON " + json.dumps(
            {"tool": TOOL, "ok": False, "reason": "target_not_detected"}))
        return 2
    pos = perc["pos_mean_m"]
    yaw = math.radians(perc["yaw_mean_deg"])
    ax, ay = math.cos(yaw), math.sin(yaw)

    p.connect(p.DIRECT)
    robot = Piper6DoF((0, 0, 0), (0, 0, 0))
    robot.load()
    for jid, q in zip(robot.arm_controllable_joints, robot.physical_q_to_urdf([0] * 6)):
        p.resetJointState(robot.id, jid, q, targetVelocity=0)
    lo_phys = [math.degrees(x) for x in robot.urdf_q_to_physical(list(robot.arm_lower_limits))]
    hi_phys = [math.degrees(x) for x in robot.urdf_q_to_physical(list(robot.arm_upper_limits))]

    def solve_point(tx, ty):
        """返回该点最优（余量最大）的 flip 解，或 None。"""
        local_best = None
        for flip in (False, True):
            orn = robot.grasp_orn(math.pi, math.pi / 2, yaw + (math.pi if flip else 0))
            j = dg.ik_solve_simple(robot, [tx, ty, APPROACH_H], orn,
                                   pos_tol=0.010, orn_tol=math.radians(5), quiet=True)
            if j is None:
                continue
            phys = [math.degrees(v) for v in robot.urdf_q_to_physical(j)]
            margins = [min(phys[i] - lo_phys[i], hi_phys[i] - phys[i]) for i in range(6)]
            prev = [p.getJointState(robot.id, jj) for jj in robot.arm_controllable_joints]
            for jj, ang in zip(robot.arm_controllable_joints, j):
                p.resetJointState(robot.id, jj, ang, targetVelocity=0)
            st = p.getLinkState(robot.id, robot.eef_id, computeForwardKinematics=1)
            ee = np.array(st[0])
            act = np.array(st[1])
            tgt = np.array(p.getQuaternionFromEuler(orn))
            for jj, s in zip(robot.arm_controllable_joints, prev):
                p.resetJointState(robot.id, jj, s[0], targetVelocity=s[1])
            pos_err = float(np.linalg.norm(ee - [tx, ty, APPROACH_H]))
            orn_err = math.degrees(2 * math.acos(min(1, abs(float(np.dot(act, tgt))))))
            cand = {"flip": flip, "physical_deg": phys, "min_margin_deg": min(margins),
                    "margins_deg": margins, "pos_err_mm": pos_err * 1000,
                    "orn_err_deg": orn_err, "offset_m": OFFSETS[0]}
            if local_best is None or cand["min_margin_deg"] > local_best["min_margin_deg"]:
                local_best = cand
        return local_best

    worst = None
    solutions = []
    for off in OFFSETS:
        tx = float(pos[0]) + off * ax
        ty = float(pos[1]) + off * ay
        sol = solve_point(tx, ty)
        if sol is None:
            p.disconnect()
            print("IK_RESULT_JSON " + json.dumps(
                {"tool": TOOL, "ok": False, "reason": "no_ik_solution",
                 "approach_h": APPROACH_H, "target": pos, "yaw_deg": math.degrees(yaw),
                 "failed_offset_m": off}))
            return 2
        sol["offset_m"] = off
        solutions.append(sol)
        if worst is None or sol["min_margin_deg"] < worst["min_margin_deg"]:
            worst = sol
    p.disconnect()

    ok = worst["min_margin_deg"] >= MIN_MARGIN_DEG
    out = {"tool": TOOL, "ok": ok, "approach_h": APPROACH_H, "target": pos,
           "yaw_deg": math.degrees(yaw), "offsets_m": OFFSETS,
           "solution": worst, "all_solutions": solutions,
           "min_margin_required_deg": MIN_MARGIN_DEG}
    print("IK_RESULT_JSON " + json.dumps(out, ensure_ascii=False))
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
