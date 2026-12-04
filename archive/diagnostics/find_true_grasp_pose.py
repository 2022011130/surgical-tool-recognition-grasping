#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
物理扫描：找到能让 UR5 走到 (0.45, 0.5, 0.3) 并且夹爪朝下的真正姿态
"""
import sys, numpy as np, pybullet as p, pybullet_data
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140

p.connect(p.DIRECT)
p.setGravity(0,0,-9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.loadURDF("plane.urdf")

print("🦾 初始化 UR5...")
robot = UR5Robotiq140((0, 0.5, 0), (0, 0, 0))
robot.load()
for i, jid in enumerate(robot.arm_controllable_joints):
    p.resetJointState(robot.id, jid, robot.arm_rest_poses[i])
for _ in range(100):
    p.stepSimulation()

target_pos = [0.45, 0.5, 0.30]
# 扫描所有的可能姿态组合 (Roll, Pitch, Yaw)
search_space = [
    (np.pi, 0, 0), (np.pi, 0, np.pi/2), (np.pi, np.pi/2, 0), (np.pi, np.pi/2, np.pi/2),
    (0, np.pi, 0), (0, 0, np.pi), (0, -np.pi/2, 0), (0, 0, 0)
]

best_pose = None
best_err = 9999.0

for roll, pitch, yaw in search_space:
    target_orn = [roll, pitch, yaw]
    target_q = p.getQuaternionFromEuler(target_orn)
    
    # 用当前姿态作为 seed
    seed_joints = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
    
    # 求 IK
    joint_poses = p.calculateInverseKinematics(
        robot.id, robot.eef_id, target_pos, target_q,
        robot.arm_lower_limits, robot.arm_upper_limits,
        robot.arm_joint_ranges, seed_joints,
        maxNumIterations=200)
    
    # 强行设过去，看看末端到底在哪
    for i, jid in enumerate(robot.arm_controllable_joints):
        p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, joint_poses[i], force=150)
    for _ in range(200):
        p.stepSimulation()
        
    actual_ee = p.getLinkState(robot.id, robot.eef_id)[0]
    err = np.linalg.norm(np.array(actual_ee) - np.array(target_pos))
    
    if err < best_err:
        best_err = err
        best_pose = target_orn
        
    print(f"姿态 {target_orn} -> 实际末端: {[f'{v:.3f}' for v in actual_ee]}, 误差: {err*1000:.1f}mm")

print("\n" + "="*50)
if best_err < 0.05:
    print(f"✅ 可用姿态: {best_pose}, 误差: {best_err*1000:.1f}mm")
else:
    print(f"❌ 全部失败，最好误差都有 {best_err*1000:.1f}mm，说明目标点根本不可达！")

p.disconnect()
