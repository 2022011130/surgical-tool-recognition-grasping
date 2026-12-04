#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""测试各候选抓取朝向，找到夹爪稳定朝下且可达的朝向。"""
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

tool_pos = [0.42, 0.50, 0.20]

def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

def ik_simple(pos, orn_euler=None):
    if orn_euler is not None:
        target_q = p.getQuaternionFromEuler(orn_euler)
        j = p.calculateInverseKinematics(robot.id, robot.eef_id, pos, target_q)[:6]
    else:
        j = p.calculateInverseKinematics(robot.id, robot.eef_id, pos)[:6]
    return [wrap_angle(x) for x in j]

candidates = [
    ("None(位置优先)", None),
    ("[0,pi,0]", [0, np.pi, 0]),
    ("[pi,0,0]", [np.pi, 0, 0]),
    ("[pi,pi/2,0]", [np.pi, np.pi/2, 0]),
    ("[pi,pi/2,pi/2]", [np.pi, np.pi/2, np.pi/2]),
    ("[0,0,0]", [0, 0, 0]),
]

for name, orn in candidates:
    # 测试趋近高度
    j = ik_simple([tool_pos[0], tool_pos[1], 0.45], orn)
    for jj, jid in enumerate(robot.arm_controllable_joints):
        p.resetJointState(robot.id, jid, j[jj])
    p.stepSimulation()
    eef = np.array(p.getLinkState(robot.id, robot.eef_id)[0])
    l_pad = np.array(p.getLinkState(robot.id, 12)[0])
    r_pad = np.array(p.getLinkState(robot.id, 17)[0])
    pad = (l_pad + r_pad) / 2
    offset = pad - eef
    xy_err = np.linalg.norm(eef[:2] - tool_pos[:2])
    
    # 测试下降高度
    j2 = ik_simple([tool_pos[0], tool_pos[1], 0.30], orn)
    for jj, jid in enumerate(robot.arm_controllable_joints):
        p.resetJointState(robot.id, jid, j2[jj])
    p.stepSimulation()
    eef2 = np.array(p.getLinkState(robot.id, robot.eef_id)[0])
    l_pad2 = np.array(p.getLinkState(robot.id, 12)[0])
    r_pad2 = np.array(p.getLinkState(robot.id, 17)[0])
    pad2 = (l_pad2 + r_pad2) / 2
    offset2 = pad2 - eef2
    xy_err2 = np.linalg.norm(eef2[:2] - tool_pos[:2])
    
    # 接触垫是否在 EE 下方（offset[2] < 0），且两个高度偏移接近
    down_ok = offset[2] < -0.05 and offset2[2] < -0.05
    stable = abs(offset[2] - offset2[2]) < 0.03
    
    print(f"{name:20s} 趋近: XYerr={xy_err*1000:5.0f}mm 偏移z={offset[2]:+.3f}  "
          f"下降: XYerr={xy_err2*1000:5.0f}mm 偏移z={offset2[2]:+.3f}  "
          f"朝下={down_ok} 稳定={stable}")

p.disconnect()
