#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""诊断：测量夹爪从全开到全闭过程中，接触垫偏移和指节范围的变化"""
import os
import math
import numpy as np
import pybullet as p
import pybullet_data

os.environ.setdefault("__COMPAT_LAYER", "Win8RTM")
from robot import UR5Robotiq85

p.connect(p.GUI, options="--enable_tiny_renderer")
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.loadURDF("plane.urdf")

robot = UR5Robotiq85((0, 0.5, 0), (0, 0, 0))
robot.load()
robot.step_simulation = lambda: p.stepSimulation()

# 固定姿态 [pi, pi/2, 0]，EE 在较高位置
grasp_orn = [np.pi, np.pi / 2, 0]
ee_pos = [0.42, 0.5, 0.6]
joints = p.calculateInverseKinematics(robot.id, robot.eef_id, ee_pos,
                                      p.getQuaternionFromEuler(grasp_orn),
                                      maxNumIterations=300)[:6]
joints = [(j + math.pi) % (2 * math.pi) - math.pi for j in joints]
for j, jid in enumerate(robot.arm_controllable_joints):
    p.resetJointState(robot.id, jid, joints[j])
    p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, joints[j], force=2000)
for _ in range(60):
    p.stepSimulation()

finger_links = [11, 12, 13, 14, 16, 17, 18]
print("开度(mm) | pad_offset(x,y,z)        | 指节最小x(距轴) | 指节最大x | 指节最小z(EE下方)")
print("-" * 90)

for gap_mm in [85, 75, 65, 55, 45, 40, 35, 30, 25, 20, 15, 10, 5, 0]:
    gap = gap_mm / 1000.0
    robot.move_gripper(gap)
    for _ in range(30):
        p.stepSimulation()

    ee = np.array(p.getLinkState(robot.id, robot.eef_id)[0])
    l_pad = np.array(p.getLinkState(robot.id, 12)[0])
    r_pad = np.array(p.getLinkState(robot.id, 17)[0])
    pad_mid = (l_pad + r_pad) / 2
    off = pad_mid - ee

    # 检查所有指节 link 的 X 范围（相对 EE，EE 朝向 y 轴，夹爪开合沿 x 轴）
    min_x = 999
    max_x = -999
    min_z = 999
    for fl in finger_links:
        fp = np.array(p.getLinkState(robot.id, fl)[0])
        rel = fp - ee
        min_x = min(min_x, abs(rel[0]))
        max_x = max(max_x, abs(rel[0]))
        min_z = min(min_z, rel[2])

    print(f"{gap_mm:6.0f}  | ({off[0]:+.4f}, {off[1]:+.4f}, {off[2]:+.4f}) "
          f"| {min_x*1000:8.0f}      | {max_x*1000:8.0f}   | {min_z*1000:8.0f}")

print("\n工具: 半径20mm, 中心z=0.185, 顶z=0.22")
print("pad_offset_z 表示接触垫在 EE 下方多少")

p.disconnect()
