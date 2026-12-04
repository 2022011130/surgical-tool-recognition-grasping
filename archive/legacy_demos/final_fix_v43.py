#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v43 终极矫正版：强制物理驱动 + 正确姿态 + 绝对定位
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, math, imageio
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140

OUT_DIR = '/root/autodl-tmp/logic_check_v43'
os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE = 800
ROBOT_BASE_POS = (0.15, 0.5, 0)
TABLE_CENTER = [0.42, 0.5, 0.0]
TABLE_HALF_EXTENTS = [0.4, 0.4, 0.02]
TOOL_START_XY = [0.45, 0.5]
TOOL_DROP_Z = 0.15

p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# 环境美化
plane = p.loadURDF("plane.urdf")
p.changeVisualShape(plane, -1, rgbaColor=[0.2, 0.3, 0.25, 1]) 
tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=TABLE_HALF_EXTENTS)
tv = p.createVisualShape(p.GEOM_BOX, halfExtents=TABLE_HALF_EXTENTS, rgbaColor=[0.6, 0.8, 0.7, 1])
p.createMultiBody(0, tc, tv, TABLE_CENTER)

robot = UR5Robotiq140(ROBOT_BASE_POS, (0, 0, 0))
robot.load()
for i, jid in enumerate(robot.arm_controllable_joints):
    p.resetJointState(robot.id, jid, robot.arm_rest_poses[i])
for _ in range(100): p.stepSimulation()

path = '/root/autodl-tmp/models/edinburgh_real_tools/scalpel1.obj'
tc_tool = p.createCollisionShape(p.GEOM_MESH, fileName=path)
tv_tool = p.createVisualShape(p.GEOM_MESH, fileName=path, rgbaColor=[0.85, 0.85, 0.9, 1]) 
tid = p.createMultiBody(0.2, tc_tool, tv_tool, [TOOL_START_XY[0], TOOL_START_XY[1], TOOL_DROP_Z], 
                        p.getQuaternionFromEuler([np.pi/2, 0, 0]))
for _ in range(1000): p.stepSimulation()

aabb_min, aabb_max = p.getAABB(tid)
TOOL_TOP_Z = aabb_max[2]
print(f"✅ 基准初始化完成，工具顶面 Z: {TOOL_TOP_Z:.4f}")

main_view = p.computeViewMatrixFromYawPitchRoll(
    cameraTargetPosition=[0.42, 0.5, 0.05], distance=1.2,
    yaw=45, pitch=-40, roll=0, upAxisIndex=2)
main_proj = p.computeProjectionMatrixFOV(60, 1.0, 0.05, 5.0)
wrist_img_size = 300

def force_move_to(target_pos, target_orn, gripper, steps, frames=None):
    # 先计算 IK，不传 seed，让它自由解算
    target_q = p.getQuaternionFromEuler(target_orn)
    joint_poses = p.calculateInverseKinematics(
        robot.id, robot.eef_id, target_pos, target_q,
        robot.arm_lower_limits, robot.arm_upper_limits,
        robot.arm_joint_ranges, robot.arm_rest_poses,
        maxNumIterations=500)[:6]
    
    # 用超大力量直接拽过去
    for i in range(steps):
        for j, jid in enumerate(robot.arm_controllable_joints):
            p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, joint_poses[j], force=1000, maxVelocity=1.0)
        robot.move_gripper(gripper)
        p.stepSimulation()
        
        if frames is not None:
            _, _, rgb, _, _ = p.getCameraImage(IMG_SIZE, IMG_SIZE, main_view, main_proj)
            img_main = np.ascontiguousarray(rgb.reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3]).copy()
            
            eef_pos = p.getLinkState(robot.id, robot.eef_id)[0]
            wrist_view = p.computeViewMatrix(eef_pos, [TOOL_START_XY[0], TOOL_START_XY[1], TOOL_TOP_Z], [0, 1, 0])
            _, _, rgb_w, _, _ = p.getCameraImage(wrist_img_size, wrist_img_size, wrist_view, main_proj)
            img_wrist = np.ascontiguousarray(rgb_w.reshape(wrist_img_size, wrist_img_size, 4)[:, :, :3]).copy()
            
            img_main[10:10+wrist_img_size, IMG_SIZE-10-wrist_img_size:IMG_SIZE-10] = img_wrist
            cv2.rectangle(img_main, (IMG_SIZE-10-wrist_img_size, 10), (IMG_SIZE-10, 10+wrist_img_size), (255, 255, 255), 2)
            cv2.putText(img_main, "Wrist Cam", (IMG_SIZE-10-wrist_img_size+5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            frames.append(img_main)

def run_logic_video():
    print(f"\n🚀 运行强制物理驱动测试...")
    frames = []
    target_x, target_y = TOOL_START_XY
    
    # ⭐ 绝杀姿态：竖直向下，标准俯视抓取
    grasp_orn = [np.pi, 0, 0]
    
    print("  ⬆️ 悬停至工具上方...")
    force_move_to([target_x, target_y, TOOL_TOP_Z + 0.2], grasp_orn, 0.085, 80, frames)
    
    print("  ⬇️ 下降至工具表面...")
    force_move_to([target_x, target_y, TOOL_TOP_Z + 0.05], grasp_orn, 0.085, 80, frames)

    out_path = os.path.join(OUT_DIR, 'v43_logic.mp4')
    writer = imageio.get_writer(out_path, fps=30)
    for f in frames:
        writer.append_data(f)
    writer.close()
    print(f"\n✅ 视频已保存: {out_path}")

if __name__ == '__main__':
    run_logic_video()
    p.disconnect()
