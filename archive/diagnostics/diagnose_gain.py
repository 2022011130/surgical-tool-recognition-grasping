#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""测试 positionGain 对保持精度的影响"""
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

# 测试不同 positionGain
for pg in [0.1, 0.5, 1.0, 2.0, 5.0]:
    for j, jid in enumerate(robot.arm_controllable_joints):
        p.resetJointState(robot.id, jid, joints[j], targetVelocity=0)
    for j, jid in enumerate(robot.arm_controllable_joints):
        p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, joints[j],
                                force=5000, maxVelocity=6.0, positionGain=pg)
    for _ in range(100):
        p.stepSimulation()
    eef = p.getLinkState(robot.id, robot.eef_id)
    err = np.linalg.norm(np.array(eef[0]) - np.array(target)) * 1000
    actual = [p.getJointState(robot.id, jid)[0] for jid in robot.arm_controllable_joints]
    print(f"positionGain={pg}: EE误差={err:.1f}mm, 实际关节={[f'{j:.2f}' for j in actual]}")

# 测试直接改 dynamics maxForce
print("\n--- changeDynamics maxForce ---")
for jid in robot.arm_controllable_joints:
    p.changeDynamics(robot.id, jid, maxJointVelocity=10)
for j, jid in enumerate(robot.arm_controllable_joints):
    p.resetJointState(robot.id, jid, joints[j], targetVelocity=0)
for j, jid in enumerate(robot.arm_controllable_joints):
    p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, joints[j],
                            force=5000, maxVelocity=10, positionGain=1.0)
for _ in range(150):
    p.stepSimulation()
eef = p.getLinkState(robot.id, robot.eef_id)
err = np.linalg.norm(np.array(eef[0]) - np.array(target)) * 1000
actual = [p.getJointState(robot.id, jid)[0] for jid in robot.arm_controllable_joints]
print(f"maxJointVelocity=10, pg=1.0: EE误差={err:.1f}mm, 实际关节={[f'{j:.3f}' for j in actual]}")
print(f"目标关节: {[f'{j:.3f}' for j in joints]}")

p.disconnect()
