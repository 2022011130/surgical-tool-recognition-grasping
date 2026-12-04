#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""快速校准：测量夹爪接触面间隙 vs open_length 指令"""
import os, math
import pybullet as p
import pybullet_data
import numpy as np
from robot import UR5Robotiq85

p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

robot = UR5Robotiq85((0, 0.5, 0), (0, 0, 0))
robot.load()

# 禁用齿轮约束
for i in range(p.getNumConstraints()):
    cid = p.getConstraintUniqueId(i)
    try:
        p.changeConstraint(cid, maxForce=0)
    except Exception:
        pass

def reset_gripper(open_length):
    fa = 0.715 - math.asin((open_length - 0.010) / 0.1143)
    fa = max(0.01, min(0.79, fa))
    inner_finger = -fa
    knuckle = fa
    for jid, val in [(9, fa), (11, inner_finger), (13, knuckle),
                     (14, knuckle), (16, inner_finger), (18, knuckle)]:
        p.resetJointState(robot.id, jid, val, targetVelocity=0)
        p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, val, force=20000, maxVelocity=0.8)
    for _ in range(10):
        p.stepSimulation()

# 垫的 y 方向半厚（从 URDF: box size y=0.00635）
PAD_HALF_THICKNESS = 0.00635 / 2  # 3.175mm

print("open_length | fa   | link间距(mm) | 接触面间隙(mm)")
print("-" * 55)
for ol in [0.085, 0.050, 0.040, 0.030, 0.020, 0.018, 0.016, 0.014, 0.012, 0.011, 0.010, 0.009, 0.008]:
    reset_gripper(ol)
    fa = 0.715 - math.asin((ol - 0.010) / 0.1143)
    fa = max(0.01, min(0.79, fa))
    l_pad = np.array(p.getLinkState(robot.id, 12, computeForwardKinematics=1)[0])
    r_pad = np.array(p.getLinkState(robot.id, 17, computeForwardKinematics=1)[0])
    link_gap = np.linalg.norm(l_pad - r_pad)
    contact_gap = link_gap - 2 * PAD_HALF_THICKNESS
    print(f"  {ol:.3f}    | {fa:.3f} |   {link_gap*1000:6.1f}     |   {contact_gap*1000:6.1f}")

p.disconnect()
