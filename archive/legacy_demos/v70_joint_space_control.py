#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v70 强制关节空间控制：抛弃弱智 IK，直接底层限位驱动
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, math, imageio
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')

OUT_DIR = '/root/autodl-tmp/v70_joint_space'
os.makedirs(OUT_DIR, exist_ok=True)

p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# ============================================================
# 1. 环境锁定
# ============================================================
plane = p.loadURDF("plane.urdf")
p.changeVisualShape(plane, -1, rgbaColor=[0.2, 0.3, 0.25, 1])

TABLE_CENTER = [0.4, 0.5, 0.15] 
TABLE_HALF = [0.35, 0.35, 0.05] 
p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=TABLE_HALF),
                  p.createVisualShape(p.GEOM_BOX, halfExtents=TABLE_HALF, rgbaColor=[0.6, 0.8, 0.7, 1]),
                  TABLE_CENTER)
TABLE_TOP_Z = 0.20 

# ============================================================
# 2. 加载机器人并强制获取纯净索引
# ============================================================
robot_id = p.loadURDF("/root/autodl-tmp/pybullet_ur5_robotiq/urdf/ur5_robotiq_140.urdf", 
                      basePosition=[0.15, 0.5, 0], useFixedBase=True)

# 强制只提取 6 个 UR5 运动关节
arm_joints = []
eef_id = -1
for i in range(p.getNumJoints(robot_id)):
    info = p.getJointInfo(robot_id, i)
    if info[2] == p.JOINT_REVOLUTE:
        arm_joints.append(i)
    if info[12].decode() == 'ee_link':
        eef_id = i

# 重置到初始姿态
rest_pose = [0, -np.pi/2, np.pi/2, -np.pi/2, -np.pi/2, 0]
for i, jid in enumerate(arm_joints[:6]):
    p.resetJointState(robot_id, jid, rest_pose[i])
for _ in range(100): p.stepSimulation()

# ============================================================
# 3. 核心：关节空间插值（不靠 IK 算位置）
# ============================================================
target_pos = [0.4, 0.5, TABLE_TOP_Z + 0.15]
target_orn = [np.pi, 0, 0]

print(f"🚀 目标位置: {target_pos}")

# 只算一次 IK，获取目标关节角（虽然 IK 弱智，但可以帮我们算终点角度）
ik_joints = p.calculateInverseKinematics(
    robot_id, eef_id, target_pos, p.getQuaternionFromEuler(target_orn),
    maxNumIterations=200)[:6]

print(f"IK 目标关节角: {[f'{math.degrees(j):.1f}°' for j in ik_joints]}")

# 获取初始状态
start_joints = [p.getJointState(robot_id, j)[0] for j in arm_joints[:6]]

# 插值步进（500步平滑移动）
steps = 500
for step in range(steps):
    t = step / steps
    # S 曲线插值
    s = t * t * (3 - 2 * t)
    
    interp_joints = [start_joints[j] + (ik_joints[j] - start_joints[j]) * s for j in range(6)]
    
    for j, jid in enumerate(arm_joints[:6]):
        p.setJointMotorControl2(robot_id, jid, p.POSITION_CONTROL, interp_joints[j], force=150, maxVelocity=1.0)
    
    p.stepSimulation()
    
    # 每 100 步打印一次真实监控
    if step % 100 == 0:
        actual = p.getLinkState(robot_id, eef_id)[0]
        joints_now = [math.degrees(p.getJointState(robot_id, j)[0]) for j in arm_joints[:6]]
        print(f"  Step {step:03d} | 末端: ({actual[0]:.3f}, {actual[1]:.3f}, {actual[2]:.3f})")
        print(f"           | 当前关节: {[f'{j:.1f}°' for j in joints_now]}")

final_pos = p.getLinkState(robot_id, eef_id)[0]
err = np.linalg.norm(np.array(final_pos) - np.array(target_pos))
print(f"\n最终误差: {err*1000:.1f} mm")

p.disconnect()
