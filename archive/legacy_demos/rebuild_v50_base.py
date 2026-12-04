#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v50 全新重建基础版：原生 UR5 + 纯净运动学 + 绝对防穿模
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, math, imageio
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')

OUT_DIR = '/root/autodl-tmp/rebuild_v50'
os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE = 800
p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# ============================================================
# 1. 重新构建环境（医疗手术台）
# ============================================================
# 地板
plane = p.loadURDF("plane.urdf")
p.changeVisualShape(plane, -1, rgbaColor=[0.2, 0.3, 0.25, 1])

# 手术台（中心位于 0.5, 0.5，抬高到 0.2m 避免 UR5 死锁）
TABLE_CENTER = [0.4, 0.5, 0.15] 
TABLE_HALF = [0.35, 0.35, 0.05] 
tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=TABLE_HALF)
tv = p.createVisualShape(p.GEOM_BOX, halfExtents=TABLE_HALF, rgbaColor=[0.6, 0.8, 0.7, 1]) # 浅绿无菌布
p.createMultiBody(0, tc, tv, TABLE_CENTER)
# 桌面顶面高度 = 0.15 + 0.05 = 0.20m
TABLE_TOP_Z = 0.20 

# ============================================================
# 2. 原生加载 UR5（底座放在绝对不卡死的位置）
# ============================================================
# 底座放在桌子边缘前，x=0.1，手臂可以自然伸向 0.4
ROBOT_BASE = [0.1, 0.5, 0.0]
robot_id = p.loadURDF("ur5/ur5.urdf", ROBOT_BASE, useFixedBase=True) 
# 等待系统稳定
for _ in range(100): p.stepSimulation()

# 获取 UR5 的可控关节索引（标准 UR5 的 1-6 关节）
arm_joints = [1, 2, 3, 4, 5, 6]
eef_id = 7 # 标准 UR5 的 ee_link 索引

# 重置到标准的舒适姿态（非全 0）
comfort_pose = [0, -np.pi/2, np.pi/2, -np.pi/2, -np.pi/2, 0]
for i, jid in enumerate(arm_joints):
    p.resetJointState(robot_id, jid, comfort_pose[i])
for _ in range(200): p.stepSimulation()

# 目标工具位置
TOOL_XY = [0.4, 0.5]
TOOL_Z = TABLE_TOP_Z + 0.01

# 加载手术刀
path = '/root/autodl-tmp/models/edinburgh_real_tools/scalpel1.obj'
tc_tool = p.createCollisionShape(p.GEOM_MESH, fileName=path)
tv_tool = p.createVisualShape(p.GEOM_MESH, fileName=path, rgbaColor=[0.85, 0.85, 0.9, 1]) 
tid = p.createMultiBody(0.2, tc_tool, tv_tool, [TOOL_XY[0], TOOL_XY[1], TOOL_Z + 0.1], 
                        p.getQuaternionFromEuler([np.pi/2, 0, 0]))
for _ in range(1000): p.stepSimulation()

# 相机设置
main_view = p.computeViewMatrixFromYawPitchRoll(
    cameraTargetPosition=[0.4, 0.5, 0.2], distance=1.0,
    yaw=45, pitch=-40, roll=0, upAxisIndex=2)
main_proj = p.computeProjectionMatrixFOV(60, 1.0, 0.05, 5.0)
wrist_img_size = 300

# ============================================================
# 3. 绝对物理安全运动（带实时监控）
# ============================================================
def move_safe(target_pos, target_orn, gripper, steps, frames):
    """使用最高精度的 IK 求解，且不强行使用超大力量"""
    print(f"\n[目标动作] 飞向 -> X:{target_pos[0]:.2f}, Y:{target_pos[1]:.2f}, Z:{target_pos[2]:.2f}")
    print("-" * 50)
    
    for step in range(steps):
        # 每一帧都重新计算 IK，防止因为动量过大导致的手臂扭曲
        joint_poses = p.calculateInverseKinematics(
            robot_id, eef_id, target_pos, p.getQuaternionFromEuler(target_orn),
            maxNumIterations=200)[:6]
        
        for j, jid in enumerate(arm_joints):
            p.setJointMotorControl2(robot_id, jid, p.POSITION_CONTROL, joint_poses[j], force=150, maxVelocity=2.0)
        
        # 控制夹爪（标准 UR5 假手）
        # p.setJointMotorControl2(...)
        
        p.stepSimulation()
        
        # 打印监控
        if step % 20 == 0:
            actual = p.getLinkState(robot_id, eef_id)[0]
            joints = [math.degrees(p.getJointState(robot_id, j)[0]) for j in arm_joints]
            print(f"  步数 {step:03d} | 末端: ({actual[0]:.3f}, {actual[1]:.3f}, {actual[2]:.3f})")
            print(f"          | 关节: {[f'{j:.1f}°' for j in joints]}")
            
        # 渲染
        _, _, rgb, _, _ = p.getCameraImage(IMG_SIZE, IMG_SIZE, main_view, main_proj)
        img_main = np.ascontiguousarray(rgb.reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3]).copy()
        
        eef_pos = p.getLinkState(robot_id, eef_id)[0]
        wrist_view = p.computeViewMatrix(eef_pos, [TOOL_XY[0], TOOL_XY[1], TABLE_TOP_Z], [0, 1, 0])
        _, _, rgb_w, _, _ = p.getCameraImage(wrist_img_size, wrist_img_size, wrist_view, main_proj)
        img_wrist = np.ascontiguousarray(rgb_w.reshape(wrist_img_size, wrist_img_size, 4)[:, :, :3]).copy()
        
        img_main[10:10+wrist_img_size, IMG_SIZE-10-wrist_img_size:IMG_SIZE-10] = img_wrist
        cv2.rectangle(img_main, (IMG_SIZE-10-wrist_img_size, 10), (IMG_SIZE-10, 10+wrist_img_size), (255, 255, 255), 2)
        cv2.putText(img_main, "Wrist Cam", (IMG_SIZE-10-wrist_img_size+5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        frames.append(img_main)

def run_logic():
    frames = []
    # 抓取姿态：末端朝下
    grasp_orn = [np.pi, 0, 0]
    
    # 飞向目标上方 15cm
    target_z = TABLE_TOP_Z + 0.15
    move_safe([TOOL_XY[0], TOOL_XY[1], target_z], grasp_orn, 0.085, steps=80, frames=frames)
    
    out_path = os.path.join(OUT_DIR, 'rebuild_logic.mp4')
    writer = imageio.get_writer(out_path, fps=30)
    for f in frames:
        writer.append_data(f)
    writer.close()
    print(f"\n✅ 视频已保存: {out_path}")

if __name__ == '__main__':
    run_logic()
    p.disconnect()
