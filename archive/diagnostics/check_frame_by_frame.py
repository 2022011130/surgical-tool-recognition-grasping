#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
逐帧数据记录脚本：不抓取，只把每一帧的关节角、工具坐标、相机坐标打印并保存到文件
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, math
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140

LOG_FILE = '/root/autodl-tmp/frame_log.txt'

p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
plane = p.loadURDF("plane.urdf")

# 场景
TABLE_CENTER = [0.4, 0.5, 0.15] 
TABLE_HALF = [0.35, 0.35, 0.05] 
p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=TABLE_HALF),
                  p.createVisualShape(p.GEOM_BOX, halfExtents=TABLE_HALF, rgbaColor=[0.6, 0.8, 0.7, 1]),
                  TABLE_CENTER)
TABLE_TOP_Z = 0.20 

# 底座旋转
ROBOT_BASE_POS = [0.15, 0.5, 0.0]
ROBOT_BASE_ORN = p.getQuaternionFromEuler([0, 0, -np.pi/2]) 
robot = UR5Robotiq140(ROBOT_BASE_POS, p.getEulerFromQuaternion(ROBOT_BASE_ORN))
robot.load()

for i, jid in enumerate(robot.arm_controllable_joints):
    p.resetJointState(robot.id, jid, 0)
for _ in range(100): p.stepSimulation()

# 手术刀
TOOL_XY = [0.4, 0.5]
path = '/root/autodl-tmp/models/edinburgh_real_tools/scalpel1.obj'
tc_tool = p.createCollisionShape(p.GEOM_MESH, fileName=path)
tv_tool = p.createVisualShape(p.GEOM_MESH, fileName=path, rgbaColor=[0.9, 0.9, 0.95, 1]) 
tid = p.createMultiBody(0.2, tc_tool, tv_tool, [TOOL_XY[0], TOOL_XY[1], TABLE_TOP_Z + 0.05], 
                        p.getQuaternionFromEuler([np.pi/2, 0, 0]))
for _ in range(1000): p.stepSimulation()

with open(LOG_FILE, 'w') as f:
    f.write("=== 逐帧运行日志 ===\n")

    target_pos_approach = [TOOL_XY[0], TOOL_XY[1], TABLE_TOP_Z + 0.15]
    target_orn = [np.pi, 0, 0]

    for step in range(200):
        robot.move_ee(target_pos_approach + target_orn, 'end')
        p.stepSimulation()

        if step % 20 == 0:
            eef_pos, eef_orn = p.getLinkState(robot.id, robot.eef_id)[:2]
            joints = [math.degrees(p.getJointState(robot.id, j)[0]) for j in robot.arm_controllable_joints]
            tool_pos = p.getBasePositionAndOrientation(tid)[0]
            dist = np.linalg.norm(np.array(eef_pos) - np.array(tool_pos))
            
            # 腕部相机参数
            wrist_eye = eef_pos
            wrist_target = [TOOL_XY[0], TOOL_XY[1], TABLE_TOP_Z]
            
            f.write(f"--- Frame {step} ---\n")
            f.write(f"目标末端: {[f'{v:.3f}' for v in target_pos_approach]}\n")
            f.write(f"实际末端: {[f'{v:.3f}' for v in eef_pos]}\n")
            f.write(f"6个关节角: {[f'{j:.1f}°' for j in joints]}\n")
            f.write(f"工具坐标: {[f'{v:.3f}' for v in tool_pos]}\n")
            f.write(f"两者距离: {dist*1000:.1f} mm\n")
            f.write(f"腕部Eye: {[f'{v:.3f}' for v in wrist_eye]}\n")
            f.write(f"腕部Target: {[f'{v:.3f}' for v in wrist_target]}\n\n")

print(f"✅ 逐帧日志已保存到: {LOG_FILE}")
p.disconnect()
