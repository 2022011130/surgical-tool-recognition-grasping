#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v51 真正重建版：正确加载 UR5Robotiq140 + 物理安全监控 + 双视角
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, math, imageio
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140

OUT_DIR = '/root/autodl-tmp/rebuild_v51'
os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE = 800
p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# ============================================================
# 1. 环境构建
# ============================================================
# 地板（深绿手术室地胶）
plane = p.loadURDF("plane.urdf")
p.changeVisualShape(plane, -1, rgbaColor=[0.2, 0.3, 0.25, 1])

# 手术台（浅绿无菌布，抬高到 z=0.15 防止底座碰撞）
TABLE_CENTER = [0.4, 0.5, 0.15] 
TABLE_HALF = [0.35, 0.35, 0.05] 
tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=TABLE_HALF)
tv = p.createVisualShape(p.GEOM_BOX, halfExtents=TABLE_HALF, rgbaColor=[0.6, 0.8, 0.7, 1])
p.createMultiBody(0, tc, tv, TABLE_CENTER)
# 桌面顶面高度 = 0.15 + 0.05 = 0.20m
TABLE_TOP_Z = 0.20 

# ============================================================
# 2. 加载 UR5 机器人（原生类）
# ============================================================
# 底座放在桌子外侧 (x=0.1)，给手臂留出舒适的操作空间
ROBOT_BASE = [0.1, 0.5, 0.0]
robot = UR5Robotiq140(ROBOT_BASE, (0, 0, 0))
robot.load()

# 强制重置到标准安全姿态（非全 0，避免初始死锁）
safe_rest = [0, -np.pi/2, np.pi/2, -np.pi/2, -np.pi/2, 0]
for i, jid in enumerate(robot.arm_controllable_joints):
    p.resetJointState(robot.id, jid, safe_rest[i])
for _ in range(200): p.stepSimulation()

# 目标工具坐标
TOOL_XY = [0.4, 0.5]
TOOL_Z = TABLE_TOP_Z + 0.01

# 加载手术刀
path = '/root/autodl-tmp/models/edinburgh_real_tools/scalpel1.obj'
tc_tool = p.createCollisionShape(p.GEOM_MESH, fileName=path)
tv_tool = p.createVisualShape(p.GEOM_MESH, fileName=path, rgbaColor=[0.85, 0.85, 0.9, 1]) 
tid = p.createMultiBody(0.2, tc_tool, tv_tool, [TOOL_XY[0], TOOL_XY[1], TOOL_Z + 0.1], 
                        p.getQuaternionFromEuler([np.pi/2, 0, 0]))
for _ in range(1000): p.stepSimulation()

# ============================================================
# 3. 相机与双视角
# ============================================================
main_view = p.computeViewMatrixFromYawPitchRoll(
    cameraTargetPosition=[0.4, 0.5, 0.2], distance=1.0,
    yaw=45, pitch=-40, roll=0, upAxisIndex=2)
main_proj = p.computeProjectionMatrixFOV(60, 1.0, 0.05, 5.0)
wrist_img_size = 300

# ============================================================
# 4. 安全运动函数（实时打印监控数据）
# ============================================================
def safe_move(target_pos, target_orn, gripper, steps, frames):
    print(f"\n[目标动作] 飞向 -> X:{target_pos[0]:.2f}, Y:{target_pos[1]:.2f}, Z:{target_pos[2]:.2f}")
    print("-" * 50)
    
    for step in range(steps):
        robot.move_ee(list(target_pos) + target_orn, 'end')
        robot.move_gripper(gripper)
        p.stepSimulation()
        
        if step % 20 == 0:
            actual = p.getLinkState(robot.id, robot.eef_id)[0]
            joints = [math.degrees(p.getJointState(robot.id, j)[0]) for j in robot.arm_controllable_joints]
            print(f"  步数 {step:03d} | 末端: ({actual[0]:.3f}, {actual[1]:.3f}, {actual[2]:.3f})")
            print(f"          | 关节: {[f'{j:.1f}°' for j in joints]}")
            
        # 主视角渲染
        _, _, rgb, _, _ = p.getCameraImage(IMG_SIZE, IMG_SIZE, main_view, main_proj)
        img_main = np.ascontiguousarray(rgb.reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3]).copy()
        
        # 腕部视角渲染
        eef_pos = p.getLinkState(robot.id, robot.eef_id)[0]
        wrist_view = p.computeViewMatrix(eef_pos, [TOOL_XY[0], TOOL_XY[1], TABLE_TOP_Z], [0, 1, 0])
        _, _, rgb_w, _, _ = p.getCameraImage(wrist_img_size, wrist_img_size, wrist_view, main_proj)
        img_wrist = np.ascontiguousarray(rgb_w.reshape(wrist_img_size, wrist_img_size, 4)[:, :, :3]).copy()
        
        img_main[10:10+wrist_img_size, IMG_SIZE-10-wrist_img_size:IMG_SIZE-10] = img_wrist
        cv2.rectangle(img_main, (IMG_SIZE-10-wrist_img_size, 10), (IMG_SIZE-10, 10+wrist_img_size), (255, 255, 255), 2)
        cv2.putText(img_main, "Wrist Cam", (IMG_SIZE-10-wrist_img_size+5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        frames.append(img_main)

def run_logic():
    frames = []
    # 姿态 [π, 0, 0]：垂直向下
    grasp_orn = [np.pi, 0, 0]
    
    # 目标悬停高度：桌面顶端 + 15cm
    target_z = TABLE_TOP_Z + 0.15
    safe_move([TOOL_XY[0], TOOL_XY[1], target_z], grasp_orn, 0.085, steps=80, frames=frames)
    
    out_path = os.path.join(OUT_DIR, 'rebuild_logic.mp4')
    writer = imageio.get_writer(out_path, fps=30)
    for f in frames:
        writer.append_data(f)
    writer.close()
    print(f"\n✅ 视频已保存: {out_path}")

if __name__ == '__main__':
    run_logic()
    p.disconnect()
