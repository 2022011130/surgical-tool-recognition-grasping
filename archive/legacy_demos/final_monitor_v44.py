#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v44 物理安全监控版：实时打印坐标/关节角 + 严禁穿模
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, math, imageio
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140

OUT_DIR = '/root/autodl-tmp/logic_check_v44'
os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE = 800

# ============================================================
# 【绝对坐标锁定】每次代码都从这读
# ============================================================
ROBOT_BASE_POS = (0.15, 0.5, 0)     # 底座前移
TABLE_CENTER = [0.42, 0.5, 0.0]     # 桌面中心
TABLE_HALF_EXTENTS = [0.4, 0.4, 0.02]
TABLE_TOP_Z = 0.02
TOOL_START_XY = [0.45, 0.5]
TOOL_DROP_Z = 0.15
# 悬浮高度：工具表面上方 20cm
APPROACH_Z = 0.22 

p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# 环境
plane = p.loadURDF("plane.urdf")
p.changeVisualShape(plane, -1, rgbaColor=[0.2, 0.3, 0.25, 1]) 
tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=TABLE_HALF_EXTENTS)
tv = p.createVisualShape(p.GEOM_BOX, halfExtents=TABLE_HALF_EXTENTS, rgbaColor=[0.6, 0.8, 0.7, 1])
p.createMultiBody(0, tc, tv, TABLE_CENTER)

# 机械臂
robot = UR5Robotiq140(ROBOT_BASE_POS, (0, 0, 0))
robot.load()
for i, jid in enumerate(robot.arm_controllable_joints):
    p.resetJointState(robot.id, jid, robot.arm_rest_poses[i])
for _ in range(100): p.stepSimulation()

# 打印初始姿态数据
init_pos = p.getLinkState(robot.id, robot.eef_id)[0]
print("\n" + "="*50)
print("【系统初始化】")
print("="*50)
print(f"机械臂底座: {ROBOT_BASE_POS}")
print(f"初始末端位置: X={init_pos[0]:.4f}, Y={init_pos[1]:.4f}, Z={init_pos[2]:.4f}")

# 工具
path = '/root/autodl-tmp/models/edinburgh_real_tools/scalpel1.obj'
tc_tool = p.createCollisionShape(p.GEOM_MESH, fileName=path)
tv_tool = p.createVisualShape(p.GEOM_MESH, fileName=path, rgbaColor=[0.85, 0.85, 0.9, 1]) 
tid = p.createMultiBody(0.2, tc_tool, tv_tool, [TOOL_START_XY[0], TOOL_START_XY[1], TOOL_DROP_Z], 
                        p.getQuaternionFromEuler([np.pi/2, 0, 0]))
for _ in range(1000): p.stepSimulation()

# 相机
main_view = p.computeViewMatrixFromYawPitchRoll(
    cameraTargetPosition=[0.42, 0.5, 0.05], distance=1.2,
    yaw=45, pitch=-40, roll=0, upAxisIndex=2)
main_proj = p.computeProjectionMatrixFOV(60, 1.0, 0.05, 5.0)
wrist_img_size = 300

def move_and_monitor(target_pos, target_orn, gripper, steps, frames):
    print(f"\n[目标动作] 飞向 -> X:{target_pos[0]:.2f}, Y:{target_pos[1]:.2f}, Z:{target_pos[2]:.2f}")
    print("-" * 50)
    
    for step in range(steps):
        # 最安全的 move_ee
        robot.move_ee(list(target_pos) + target_orn, 'end')
        robot.move_gripper(gripper)
        p.stepSimulation()
        
        # 每 20 步打印一次监控数据
        if step % 20 == 0:
            actual = p.getLinkState(robot.id, robot.eef_id)[0]
            joints = [math.degrees(p.getJointState(robot.id, j)[0]) for j in robot.arm_controllable_joints]
            print(f"  步数 {step:03d} | 末端: ({actual[0]:.3f}, {actual[1]:.3f}, {actual[2]:.3f})")
            print(f"          | 关节角: {[f'{j:.1f}°' for j in joints]}")
            
        # 渲染主图
        _, _, rgb, _, _ = p.getCameraImage(IMG_SIZE, IMG_SIZE, main_view, main_proj)
        img_main = np.ascontiguousarray(rgb.reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3]).copy()
        
        # 渲染腕部
        eef_pos = p.getLinkState(robot.id, robot.eef_id)[0]
        wrist_view = p.computeViewMatrix(eef_pos, [TOOL_START_XY[0], TOOL_START_XY[1], TABLE_TOP_Z], [0, 1, 0])
        _, _, rgb_w, _, _ = p.getCameraImage(wrist_img_size, wrist_img_size, wrist_view, main_proj)
        img_wrist = np.ascontiguousarray(rgb_w.reshape(wrist_img_size, wrist_img_size, 4)[:, :, :3]).copy()
        
        img_main[10:10+wrist_img_size, IMG_SIZE-10-wrist_img_size:IMG_SIZE-10] = img_wrist
        cv2.rectangle(img_main, (IMG_SIZE-10-wrist_img_size, 10), (IMG_SIZE-10, 10+wrist_img_size), (255, 255, 255), 2)
        cv2.putText(img_main, "Wrist Cam", (IMG_SIZE-10-wrist_img_size+5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        frames.append(img_main)

def run_logic():
    frames = []
    print("\n🚀 启动安全物理动作...")
    
    # 姿态锁定：[π, 0, 0] 是垂直向下
    safe_orn = [np.pi, 0, 0]
    
    # 1. 飞向目标上方
    target1 = [TOOL_START_XY[0], TOOL_START_XY[1], APPROACH_Z]
    move_and_monitor(target1, safe_orn, 0.085, steps=80, frames=frames)
    
    # 2. 停在这个高度，保存视频
    out_path = os.path.join(OUT_DIR, 'monitor_logic.mp4')
    writer = imageio.get_writer(out_path, fps=30)
    for f in frames:
        writer.append_data(f)
    writer.close()
    print(f"\n✅ 视频已保存: {out_path}")

if __name__ == '__main__':
    run_logic()
    p.disconnect()
