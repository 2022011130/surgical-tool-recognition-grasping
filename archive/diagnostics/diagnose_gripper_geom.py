#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""诊断夹爪接触垫相对 ee_link 的位置，确定正确的下降高度。"""
import math
import numpy as np
import pybullet as p
import pybullet_data
from robot import UR5Robotiq85

p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

robot = UR5Robotiq85((0, 0.5, 0), (0, 0, 0))
robot.load()
robot.step_simulation = lambda: p.stepSimulation()

init_pose = [0, -math.pi/3, math.pi/2, -math.pi/2, -math.pi/2, 0]
for jid, ang in zip(robot.arm_controllable_joints, init_pose):
    p.resetJointState(robot.id, jid, ang)
robot.open_gripper()
for _ in range(60):
    p.stepSimulation()

# 把 EE 移到一个已知位置，测量接触垫相对 EE 的偏移
# 先趋近到工具上方
tool_pos = [0.42, 0.50, 0.20]
APPROACH_HEIGHT = 0.45

def ik_solve_simple(pos, orn_euler=None):
    if orn_euler is not None:
        target_q = p.getQuaternionFromEuler(orn_euler)
        joints = p.calculateInverseKinematics(robot.id, robot.eef_id, pos, target_q)[:6]
    else:
        joints = p.calculateInverseKinematics(robot.id, robot.eef_id, pos)[:6]
    return [((j + math.pi) % (2 * math.pi) - math.pi) for j in joints]

# 尝试姿态
for orn in [None, [0, np.pi, 0], [np.pi, 0, 0], [np.pi, np.pi/2, 0]]:
    j = ik_solve_simple([tool_pos[0], tool_pos[1], APPROACH_HEIGHT], orn)
    for jj, jid in enumerate(robot.arm_controllable_joints):
        p.resetJointState(robot.id, jid, j[jj])
    p.stepSimulation()
    eef_test = np.array(p.getLinkState(robot.id, robot.eef_id)[0])
    err = np.linalg.norm(eef_test[:2] - tool_pos[:2])
    if err < 0.01:
        grasp_orn = orn
        best_j = j
        print(f"选中姿态: {orn}, XY误差={err*1000:.0f}mm")
        break

# 设置到趋近位
for jj, jid in enumerate(robot.arm_controllable_joints):
    p.resetJointState(robot.id, jid, best_j[jj])
robot.move_gripper(0.05)  # 预闭合 50mm
for _ in range(60):
    p.stepSimulation()

eef_pos = np.array(p.getLinkState(robot.id, robot.eef_id)[0])
eef_orn = p.getLinkState(robot.id, robot.eef_id)[1]
eef_mat = np.array(p.getMatrixFromQuaternion(eef_orn)).reshape(3, 3)

# 接触垫 link IDs: left_inner_finger_pad=12, right_inner_finger_pad=17
# 指尖: left_inner_finger=11, right_inner_finger=16
for name, lid in [("left_inner_finger(11)", 11), ("left_inner_finger_pad(12)", 12),
                  ("right_inner_finger(16)", 16), ("right_inner_finger_pad(17)", 17),
                  ("ee_link(7)", 7)]:
    ls = p.getLinkState(robot.id, lid)
    wpos = np.array(ls[0])
    # 相对 ee_link 的局部坐标
    local = eef_mat.T @ (wpos - eef_pos)
    print(f"{name:30s} 世界=({wpos[0]:.3f},{wpos[1]:.3f},{wpos[2]:.3f})  "
          f"相对EE=({local[0]:+.3f},{local[1]:+.3f},{local[2]:+.3f})")

# 计算左右接触垫间距
l_pad = np.array(p.getLinkState(robot.id, 12)[0])
r_pad = np.array(p.getLinkState(robot.id, 17)[0])
print(f"\n左右接触垫间距: {np.linalg.norm(l_pad - r_pad)*1000:.1f}mm (设为50mm)")
print(f"接触垫中心 z: {(l_pad[2]+r_pad[2])/2:.3f}, EE z: {eef_pos[2]:.3f}, 差值: {eef_pos[2]-(l_pad[2]+r_pad[2])/2:.3f}m")

# 工具 z 范围
print(f"\n工具中心 z=0.20, 顶=0.25, 底=0.15")
print(f"接触垫在 EE 下方 {eef_pos[2]-(l_pad[2]+r_pad[2])/2:.3f}m 处")

p.disconnect()
