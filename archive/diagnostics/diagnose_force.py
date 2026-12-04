#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""测试不同 force/PD 参数下机械臂能否保持 IK 构型"""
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
joints = list(p.calculateInverseKinematics(robot.id, robot.eef_id, target)[:6])
print(f"IK 关节角: {[f'{j:.3f}' for j in joints]}")

# 先 reset 到 IK 解
for j, jid in enumerate(robot.arm_controllable_joints):
    p.resetJointState(robot.id, jid, joints[j], targetVelocity=0)
eef = p.getLinkState(robot.id, robot.eef_id)
print(f"resetJointState 后 EE: {eef[0]}, 误差={np.linalg.norm(np.array(eef[0])-np.array(target))*1000:.1f}mm")

# 测试不同 force
for force in [500, 1000, 2000, 5000]:
    # 重置到 IK 解
    for j, jid in enumerate(robot.arm_controllable_joints):
        p.resetJointState(robot.id, jid, joints[j], targetVelocity=0)
    # 设置位置控制
    for j, jid in enumerate(robot.arm_controllable_joints):
        p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, joints[j],
                                force=force, maxVelocity=6.0)
    for _ in range(80):
        p.stepSimulation()
    eef = p.getLinkState(robot.id, robot.eef_id)
    err = np.linalg.norm(np.array(eef[0]) - np.array(target)) * 1000
    actual = [p.getJointState(robot.id, jid)[0] for jid in robot.arm_controllable_joints]
    print(f"force={force:5d}: EE误差={err:.1f}mm, 实际关节={[f'{j:.2f}' for j in actual]}")

# 测试 init_pose 是否能保持（对照组）
print("\n--- 对照组: init_pose ---")
for jid, ang in zip(robot.arm_controllable_joints, init_pose):
    p.resetJointState(robot.id, jid, ang, targetVelocity=0)
for jid, ang in zip(robot.arm_controllable_joints, init_pose):
    p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, ang, force=500, maxVelocity=3.0)
for _ in range(80):
    p.stepSimulation()
eef = p.getLinkState(robot.id, robot.eef_id)
actual = [p.getJointState(robot.id, jid)[0] for jid in robot.arm_controllable_joints]
print(f"init_pose force=500: EE={eef[0]}, 实际关节={[f'{j:.2f}' for j in actual]}")

p.disconnect()
