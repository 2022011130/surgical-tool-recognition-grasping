#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
逐帧坐标监控：输出详细日志到 txt 文件
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, math
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140

LOG_FILE = '/root/autodl-tmp/frame_log_final.txt'

p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# 环境
plane = p.loadURDF("plane.urdf")
p.changeVisualShape(plane, -1, rgbaColor=[0.1, 0.2, 0.15, 1])

# 桌面在正中央
TABLE_CENTER = [0.4, 0.5, 0.15] 
TABLE_HALF = [0.35, 0.35, 0.05] 
p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=TABLE_HALF),
                  p.createVisualShape(p.GEOM_BOX, halfExtents=TABLE_HALF, rgbaColor=[0.7, 0.85, 0.75, 1]),
                  TABLE_CENTER)
TABLE_TOP_Z = 0.20

# ⭐ 核心：底座绝对不旋转，放在 x=0.1, y=0.5, z=0
ROBOT_BASE_POS = [0.1, 0.5, 0.0]
robot = UR5Robotiq140(ROBOT_BASE_POS, (0, 0, 0))
robot.load()

# 重置为初始零位
for i, jid in enumerate(robot.arm_controllable_joints):
    p.resetJointState(robot.id, jid, 0)
for _ in range(100): p.stepSimulation()

# 工具
TOOL_XY = [0.4, 0.5]
path = '/root/autodl-tmp/models/edinburgh_real_tools/scalpel1.obj'
tc_tool = p.createCollisionShape(p.GEOM_MESH, fileName=path)
tv_tool = p.createVisualShape(p.GEOM_MESH, fileName=path, rgbaColor=[0.9, 0.9, 0.95, 1]) 
tid = p.createMultiBody(0.2, tc_tool, tv_tool, [TOOL_XY[0], TOOL_XY[1], TABLE_TOP_Z + 0.05], 
                        p.getQuaternionFromEuler([np.pi/2, 0, 0]))
for _ in range(1000): p.stepSimulation()

# 记录数据
with open(LOG_FILE, 'w') as f:
    f.write("=== 逐帧运行日志 ===\n")

    # 目标点：工具正上方
    target_pos = [TOOL_XY[0], TOOL_XY[1], TABLE_TOP_Z + 0.15]
    target_orn = [np.pi, 0, 0]

    f.write(f"目标末端: {[f'{v:.3f}' for v in target_pos]}\n")
    f.write(f"目标姿态: {[f'{v:.1f}°' for v in np.degrees(target_orn)]}\n\n")

    for step in range(200):
        # 使用原生的 move_ee，平滑接近
        robot.move_ee(target_pos + target_orn, 'end')
        p.stepSimulation()

        if step % 20 == 0:
            eef_pos, eef_orn = p.getLinkState(robot.id, robot.eef_id)[:2]
            joints = [math.degrees(p.getJointState(robot.id, j)[0]) for j in robot.arm_controllable_joints]
            tool_pos = p.getBasePositionAndOrientation(tid)[0]
            dist = np.linalg.norm(np.array(eef_pos) - np.array(tool_pos))

            f.write(f"--- Frame {step} ---\n")
            f.write(f"实际末端: {[f'{v:.3f}' for v in eef_pos]}\n")
            f.write(f"6个关节角: {[f'{j:.1f}°' for j in joints]}\n")
            f.write(f"工具坐标: {[f'{v:.3f}' for v in tool_pos]}\n")
            f.write(f"两者距离: {dist*1000:.1f} mm\n\n")

print(f"✅ 日志文件已保存至: {LOG_FILE}")
p.disconnect()
