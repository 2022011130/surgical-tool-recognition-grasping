#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""诊断 IK 求解后 EE 偏离目标的原因"""
import math
import numpy as np
import pybullet as p
import pybullet_data

from robot import UR5Robotiq85

p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.loadURDF("plane.urdf")

TABLE_HEIGHT = 0.15
tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, TABLE_HEIGHT / 2])
tv = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, TABLE_HEIGHT / 2],
                         rgbaColor=[0.85, 0.78, 0.65, 1])
p.createMultiBody(0, tc, tv, [0.42, 0.5, TABLE_HEIGHT / 2])

robot = UR5Robotiq85((0, 0.5, 0), (0, 0, 0))
robot.load()
robot.step_simulation = lambda: p.stepSimulation()

init_pose = [0, -math.pi/3, math.pi/2, -math.pi/2, -math.pi/2, 0]
for jid, ang in zip(robot.arm_controllable_joints, init_pose):
    p.resetJointState(robot.id, jid, ang)
    p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, ang, force=500, maxVelocity=3.0)
robot.open_gripper()
for _ in range(120):
    p.stepSimulation()

target = [0.42, 0.50, 0.38]
print(f"目标位置: {target}")

# 初始 EE 位置
eef = p.getLinkState(robot.id, robot.eef_id)
print(f"初始 EE COM[0]: {eef[0]}")
print(f"初始 EE Frame[4]: {eef[4]}")

# 简单 IK
joints = p.calculateInverseKinematics(robot.id, robot.eef_id, target)[:6]
print(f"\nIK 关节角(原始): {[f'{j:.3f}' for j in joints]}")

def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

joints_wrapped = [wrap_angle(j) for j in joints]
print(f"IK 关节角(卷绕): {[f'{j:.3f}' for j in joints_wrapped]}")
print(f"关节限位: lower={robot.arm_lower_limits}, upper={robot.arm_upper_limits}")

# 1. resetJointState 后立即测量（无物理）
for j, jid in enumerate(robot.arm_controllable_joints):
    p.resetJointState(robot.id, jid, joints[j])
eef = p.getLinkState(robot.id, robot.eef_id)
print(f"\n[resetJointState 原始角] EE COM[0]: {eef[0]}")
print(f"[resetJointState 原始角] EE Frame[4]: {eef[4]}")
err_com = np.linalg.norm(np.array(eef[0]) - np.array(target))
err_frame = np.linalg.norm(np.array(eef[4]) - np.array(target))
print(f"  -> COM 误差: {err_com*1000:.1f}mm, Frame 误差: {err_frame*1000:.1f}mm")

# 2. resetJointState + 卷绕角
for j, jid in enumerate(robot.arm_controllable_joints):
    p.resetJointState(robot.id, jid, joints_wrapped[j])
eef = p.getLinkState(robot.id, robot.eef_id)
print(f"\n[resetJointState 卷绕角] EE COM[0]: {eef[0]}")
print(f"[resetJointState 卷绕角] EE Frame[4]: {eef[4]}")
err_com = np.linalg.norm(np.array(eef[0]) - np.array(target))
err_frame = np.linalg.norm(np.array(eef[4]) - np.array(target))
print(f"  -> COM 误差: {err_com*1000:.1f}mm, Frame 误差: {err_frame*1000:.1f}mm")

# 3. 设置位置控制 + 步进（卷绕角）
for j, jid in enumerate(robot.arm_controllable_joints):
    p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, joints_wrapped[j],
                            force=500, maxVelocity=6.0)
for i in range(80):
    p.stepSimulation()
eef = p.getLinkState(robot.id, robot.eef_id)
print(f"\n[位置控制+80步 卷绕角] EE COM[0]: {eef[0]}")
print(f"[位置控制+80步 卷绕角] EE Frame[4]: {eef[4]}")
err_com = np.linalg.norm(np.array(eef[0]) - np.array(target))
err_frame = np.linalg.norm(np.array(eef[4]) - np.array(target))
print(f"  -> COM 误差: {err_com*1000:.1f}mm, Frame 误差: {err_frame*1000:.1f}mm")

# 检查实际关节角
actual = [p.getJointState(robot.id, jid)[0] for jid in robot.arm_controllable_joints]
print(f"  实际关节角: {[f'{j:.3f}' for j in actual]}")

# 4. 检查是否有接触点（碰撞）
contacts = p.getContactPoints(bodyA=robot.id)
print(f"\n接触点数量: {len(contacts)}")
for c in contacts[:5]:
    print(f"  linkA={c[3]}, linkB={c[4]}, pos={c[5]}, normal={c[7]}, depth={c[8]}")

p.disconnect()
