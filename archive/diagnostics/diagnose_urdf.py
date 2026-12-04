#!/usr/bin/env python
# -*- coding: utf-8 -*-
import sys, numpy as np, pybullet as p, pybullet_data, math
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140

p.connect(p.DIRECT)
p.setGravity(0,0,-9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.loadURDF("plane.urdf")

print("="*60)
print("【1. 检查 URDF 物理结构】")
print("="*60)
robot = UR5Robotiq140((0, 0.5, 0), (0, 0, 0))
robot.load()

n_joints = p.getNumJoints(robot.id)
print(f"总连杆数量: {n_joints}")

# 打印每个 link 的初始绝对坐标和名称
print("\n所有 link 的初始绝对坐标:")
for i in range(n_joints):
    info = p.getJointInfo(robot.id, i)
    link_name = info[12].decode('utf-8')
    # 获取该 link 在世界坐标系下的位置
    pos = p.getLinkState(robot.id, i, computeForwardKinematics=True)[0]
    print(f"  [{i:2d}] {link_name:30s} -> X:{pos[0]:+.3f}, Y:{pos[1]:+.3f}, Z:{pos[2]:+.3f}")

# 打印每个可控关节的限位
print("\n可控关节的物理限位 (角度限制):")
for i in range(n_joints):
    info = p.getJointInfo(robot.id, i)
    if info[2] == p.JOINT_REVOLUTE:
        j_name = info[1].decode('utf-8')
        lower = math.degrees(info[8])
        upper = math.degrees(info[9])
        print(f"  {j_name:20s}: 下限 {lower:+.1f}°, 上限 {upper:+.1f}°")

print("\n" + "="*60)
print("【2. 核心问题：它真的能从高空走到桌面中心吗？】")
print("="*60)

# 重置为直立姿态
rest = [0, -np.pi/2, np.pi/2, -np.pi/2, -np.pi/2, 0]
for i, jid in enumerate(robot.arm_controllable_joints):
    p.resetJointState(robot.id, jid, rest[i])
for _ in range(100): p.stepSimulation()

# 目标位置：桌面中心 (0.4, 0.5, 0.2) 上方 15cm
target = [0.4, 0.5, 0.35]
target_orn = [np.pi, 0, 0]
print(f"尝试飞向: {target}")

# 直接求解 IK
target_q = p.getQuaternionFromEuler(target_orn)
ik_joints = p.calculateInverseKinematics(
    robot.id, robot.eef_id, target, target_q,
    robot.arm_lower_limits, robot.arm_upper_limits,
    robot.arm_joint_ranges, robot.arm_rest_poses, maxNumIterations=200)[:6]

print(f"IK 求解出的 6 个关节角: {[f'{math.degrees(j):.1f}°' for j in ik_joints]}")

# 强行驱动电机过去
for i, jid in enumerate(robot.arm_controllable_joints):
    p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, ik_joints[i], force=150, maxVelocity=1.0)

# 记录 200 步内的轨迹
print("\n轨迹监控:")
for step in range(200):
    p.stepSimulation()
    if step % 20 == 0 or step == 199:
        actual = p.getLinkState(robot.id, robot.eef_id)[0]
        print(f"  Step {step:3d} | 末端坐标: ({actual[0]:+.3f}, {actual[1]:+.3f}, {actual[2]:+.3f})")

final_pos = p.getLinkState(robot.id, robot.eef_id)[0]
err = np.linalg.norm(np.array(final_pos) - np.array(target))
print(f"\n最终误差: {err*1000:.1f} mm")

p.disconnect()
