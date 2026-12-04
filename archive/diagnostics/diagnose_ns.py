#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""测试零空间 IK + 高 force 能否保持"""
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
tv = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, TABLE_HEIGHT / 2], rgbaColor=[0.85, 0.78, 0.65, 1])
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

# 零空间 IK（用当前关节作种子）
seed = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
joints_ns = list(p.calculateInverseKinematics(
    robot.id, robot.eef_id, target,
    robot.arm_lower_limits, robot.arm_upper_limits,
    robot.arm_joint_ranges, seed, maxNumIterations=500)[:6])
print(f"零空间 IK 关节角: {[f'{j:.3f}' for j in joints_ns]}")
print(f"种子(当前)关节角: {[f'{j:.3f}' for j in seed]}")

# 测试零空间 IK 解的保持性
for force in [1000, 2000, 5000]:
    for j, jid in enumerate(robot.arm_controllable_joints):
        p.resetJointState(robot.id, jid, joints_ns[j], targetVelocity=0)
    for j, jid in enumerate(robot.arm_controllable_joints):
        p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, joints_ns[j],
                                force=force, maxVelocity=6.0)
    for _ in range(100):
        p.stepSimulation()
    eef = p.getLinkState(robot.id, robot.eef_id)
    err = np.linalg.norm(np.array(eef[0]) - np.array(target)) * 1000
    actual = [p.getJointState(robot.id, jid)[0] for jid in robot.arm_controllable_joints]
    print(f"NS IK force={force:5d}: EE误差={err:.1f}mm, 实际关节={[f'{j:.2f}' for j in actual]}")

# 测试迭代修正：IK -> 位置控制 -> 检查 -> 重新 IK
print("\n--- 迭代修正测试 ---")
cur_seed = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
for iteration in range(5):
    j_iter = list(p.calculateInverseKinematics(
        robot.id, robot.eef_id, target,
        robot.arm_lower_limits, robot.arm_upper_limits,
        robot.arm_joint_ranges, cur_seed, maxNumIterations=200)[:6])
    for j, jid in enumerate(robot.arm_controllable_joints):
        p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, j_iter[j],
                                force=2000, maxVelocity=4.0)
    for _ in range(30):
        p.stepSimulation()
    eef = p.getLinkState(robot.id, robot.eef_id)
    err = np.linalg.norm(np.array(eef[0]) - np.array(target)) * 1000
    cur_seed = [p.getJointState(robot.id, jid)[0] for jid in robot.arm_controllable_joints]
    print(f"  迭代{iteration+1}: EE误差={err:.1f}mm")

p.disconnect()
