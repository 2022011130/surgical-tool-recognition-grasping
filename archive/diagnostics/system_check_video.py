#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
绝对基准版：环境美化 + 双视角 + 纯逻辑自运行（不含抓取动作）
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, math, imageio
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140

OUT_DIR = '/root/autodl-tmp/logic_check'
os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE = 800
ROBOT_BASE_POS = (0, 0.5, 0)
TABLE_CENTER = [0.42, 0.5, 0.0]
TABLE_HALF_EXTENTS = [0.4, 0.4, 0.02]
TABLE_TOP_Z = TABLE_CENTER[2] + TABLE_HALF_EXTENTS[2]  # = 0.02
TOOL_START_XY = [0.45, 0.5]
TOOL_DROP_Z = 0.15

p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# 环境美化
plane = p.loadURDF("plane.urdf")
p.changeVisualShape(plane, -1, rgbaColor=[0.2, 0.3, 0.25, 1]) # 深绿地胶

tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=TABLE_HALF_EXTENTS)
tv = p.createVisualShape(p.GEOM_BOX, halfExtents=TABLE_HALF_EXTENTS, rgbaColor=[0.6, 0.8, 0.7, 1]) # 浅绿无菌布
p.createMultiBody(0, tc, tv, TABLE_CENTER)

robot = UR5Robotiq140(ROBOT_BASE_POS, (0, 0, 0))
robot.load()
for i, jid in enumerate(robot.arm_controllable_joints):
    p.resetJointState(robot.id, jid, robot.arm_rest_poses[i])
for _ in range(100): p.stepSimulation()

# 加载工具
path = '/root/autodl-tmp/models/edinburgh_real_tools/scalpel1.obj'
tc_tool = p.createCollisionShape(p.GEOM_MESH, fileName=path)
tv_tool = p.createVisualShape(p.GEOM_MESH, fileName=path, rgbaColor=[0.85, 0.85, 0.9, 1]) # 银白金属质感
tid = p.createMultiBody(0.2, tc_tool, tv_tool, [TOOL_START_XY[0], TOOL_START_XY[1], TOOL_DROP_Z], 
                        p.getQuaternionFromEuler([np.pi/2, 0, 0]))
for _ in range(1000): p.stepSimulation()

aabb_min, aabb_max = p.getAABB(tid)
TOOL_TOP_Z = aabb_max[2]
print(f"✅ 环境与工具初始化完毕")
print(f"   桌面顶面 Z: {TABLE_TOP_Z:.4f}")
print(f"   工具顶面 Z: {TOOL_TOP_Z:.4f}")

# 相机设置
main_view = p.computeViewMatrixFromYawPitchRoll(
    cameraTargetPosition=[0.42, 0.5, 0.05], distance=1.2,
    yaw=45, pitch=-40, roll=0, upAxisIndex=2)
main_proj = p.computeProjectionMatrixFOV(60, 1.0, 0.05, 5.0)
wrist_img_size = 300

def check_logic_motion():
    print(f"\n🚀 开始检查运动逻辑...")
    target_x, target_y = TOOL_START_XY
    approach_z = TOOL_TOP_Z + 0.15
    frames = []
    
    # 阶段1：移动至上方
    for _ in range(100):
        robot.move_ee([target_x, target_y, approach_z, np.pi, 0, 0], 'end')
        robot.move_gripper(0.085)
        p.stepSimulation()
        
        # ⭐ 修复：强制转换为连续内存，并用 copy() 防止切片引用报错
        _, _, rgb, _, _ = p.getCameraImage(IMG_SIZE, IMG_SIZE, main_view, main_proj)
        img_main = np.ascontiguousarray(rgb.reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3]).copy()
        
        eef_pos = p.getLinkState(robot.id, robot.eef_id)[0]
        wrist_view = p.computeViewMatrix(eef_pos, [target_x, target_y, TOOL_TOP_Z], [0, 1, 0])
        _, _, rgb_w, _, _ = p.getCameraImage(wrist_img_size, wrist_img_size, wrist_view, main_proj)
        img_wrist = np.ascontiguousarray(rgb_w.reshape(wrist_img_size, wrist_img_size, 4)[:, :, :3]).copy()
        
        # 贴图与画框
        img_main[10:10+wrist_img_size, IMG_SIZE-10-wrist_img_size:IMG_SIZE-10] = img_wrist
        cv2.rectangle(img_main, (IMG_SIZE-10-wrist_img_size, 10), (IMG_SIZE-10, 10+wrist_img_size), (255, 255, 255), 2)
        cv2.putText(img_main, "Wrist Cam", (IMG_SIZE-10-wrist_img_size+5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        frames.append(img_main)
        
    # 阶段2：下降
    for _ in range(100):
        robot.move_ee([target_x, target_y, TOOL_TOP_Z + 0.05, np.pi, 0, 0], 'end')
        robot.move_gripper(0.085)
        p.stepSimulation()
        
        _, _, rgb, _, _ = p.getCameraImage(IMG_SIZE, IMG_SIZE, main_view, main_proj)
        img_main = np.ascontiguousarray(rgb.reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3]).copy()
        
        eef_pos = p.getLinkState(robot.id, robot.eef_id)[0]
        wrist_view = p.computeViewMatrix(eef_pos, [target_x, target_y, TOOL_TOP_Z], [0, 1, 0])
        _, _, rgb_w, _, _ = p.getCameraImage(wrist_img_size, wrist_img_size, wrist_view, main_proj)
        img_wrist = np.ascontiguousarray(rgb_w.reshape(wrist_img_size, wrist_img_size, 4)[:, :, :3]).copy()
        
        img_main[10:10+wrist_img_size, IMG_SIZE-10-wrist_img_size:IMG_SIZE-10] = img_wrist
        cv2.rectangle(img_main, (IMG_SIZE-10-wrist_img_size, 10), (IMG_SIZE-10, 10+wrist_img_size), (255, 255, 255), 2)
        cv2.putText(img_main, "Wrist Cam", (IMG_SIZE-10-wrist_img_size+5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        frames.append(img_main)

    out_path = os.path.join(OUT_DIR, 'logic_check.mp4')
    writer = imageio.get_writer(out_path, fps=30)
    for f in frames:
        writer.append_data(f)
    writer.close()
    print(f"\n✅ 视频已保存: {out_path}")

if __name__ == '__main__':
    check_logic_motion()
    p.disconnect()
