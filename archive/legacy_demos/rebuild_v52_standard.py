#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v52 终极重建：原生标准 UR5 + 轨迹推演 + 双视角录制
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, math, imageio
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')

OUT_DIR = '/root/autodl-tmp/rebuild_v52'
os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE = 800
p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# ============================================================
# 1. 环境重构（医疗手术台）
# ============================================================
plane = p.loadURDF("plane.urdf")
p.changeVisualShape(plane, -1, rgbaColor=[0.2, 0.3, 0.25, 1]) # 深绿手术地胶

TABLE_CENTER = [0.4, 0.5, 0.15] 
TABLE_HALF = [0.35, 0.35, 0.05] 
tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=TABLE_HALF)
tv = p.createVisualShape(p.GEOM_BOX, halfExtents=TABLE_HALF, rgbaColor=[0.6, 0.8, 0.7, 1])
p.createMultiBody(0, tc, tv, TABLE_CENTER)
TABLE_TOP_Z = 0.20 

# ============================================================
# 2. 原生标准 UR5（黄金坐标系）
# ============================================================
# 底座放在桌子前侧，朝向桌面
ROBOT_BASE = [0.0, 0.5, 0.0]
# 加载标准 ur5.urdf（来自 kuka_iiwa 同级官方库）
robot_id = p.loadURDF("ur5/ur5.urdf", ROBOT_BASE, p.getQuaternionFromEuler([0, 0, np.pi/2]), useFixedBase=True)

# 挂载末端夹爪（用原生的 franka 夹爪代替，颜色涂黑）
gripper_id = p.loadURDF("franka_gripper/franka_gripper.urdf", [0,0,0], useFixedBase=False)
# 固定夹爪到末端
p.createConstraint(
    parentBodyUniqueId=robot_id, parentLinkIndex=6, # 标准 ur5 的第 6 轴末端
    childBodyUniqueId=gripper_id, childLinkIndex=-1,
    jointType=p.JOINT_FIXED, jointAxis=[0, 0, 0],
    parentFramePosition=[0, 0, 0], childFramePosition=[0, 0, 0]
)

# 给夹爪涂成黑色（手术器械质感）
for j in range(p.getNumJoints(gripper_id)):
    p.changeVisualShape(gripper_id, j, rgbaColor=[0.1, 0.1, 0.1, 1])

# 姿态初始化
safe_rest = [0, -np.pi/2, np.pi/2, -np.pi/2, -np.pi/2, 0]
for i, jid in enumerate([1, 2, 3, 4, 5, 6]):
    p.resetJointState(robot_id, jid, safe_rest[i])
for _ in range(200): p.stepSimulation()

# 目标点
TOOL_XY = [0.4, 0.5]
TOOL_Z = TABLE_TOP_Z

# 手术刀
path = '/root/autodl-tmp/models/edinburgh_real_tools/scalpel1.obj'
tc_tool = p.createCollisionShape(p.GEOM_MESH, fileName=path)
tv_tool = p.createVisualShape(p.GEOM_MESH, fileName=path, rgbaColor=[0.85, 0.85, 0.9, 1]) 
tid = p.createMultiBody(0.2, tc_tool, tv_tool, [TOOL_XY[0], TOOL_XY[1], TOOL_Z + 0.1], 
                        p.getQuaternionFromEuler([np.pi/2, 0, 0]))
for _ in range(1000): p.stepSimulation()

# 相机
main_view = p.computeViewMatrixFromYawPitchRoll(
    cameraTargetPosition=[0.4, 0.5, 0.2], distance=1.0,
    yaw=45, pitch=-40, roll=0, upAxisIndex=2)
main_proj = p.computeProjectionMatrixFOV(60, 1.0, 0.05, 5.0)
wrist_img_size = 300

# ============================================================
# 3. 轨迹推演与记录
# ============================================================
def move_robot_safely(target_pos, target_orn, steps, frames):
    print(f"\n[动作目标] 飞向 -> X:{target_pos[0]:.2f}, Y:{target_pos[1]:.2f}, Z:{target_pos[2]:.2f}")
    
    # 直接用标准 6 轴 IK（安全，力足够）
    target_q = p.calculateInverseKinematics(
        robot_id, 6, target_pos, p.getQuaternionFromEuler(target_orn),
        maxNumIterations=500)[:6]

    for step in range(steps):
        for j, jid in enumerate([1, 2, 3, 4, 5, 6]):
            p.setJointMotorControl2(robot_id, jid, p.POSITION_CONTROL, target_q[j], force=150, maxVelocity=2.0)
            
        p.stepSimulation()
        
        # ⭐ 详细坐标打印
        if step % 20 == 0:
            actual = p.getLinkState(robot_id, 6)[0]
            print(f"  Step {step:3d} | 末端实际: X:{actual[0]:+.3f}, Y:{actual[1]:+.3f}, Z:{actual[2]:+.3f}")

        # 渲染
        _, _, rgb, _, _ = p.getCameraImage(IMG_SIZE, IMG_SIZE, main_view, main_proj)
        img_main = np.ascontiguousarray(rgb.reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3]).copy()
        
        eef_pos = p.getLinkState(robot_id, 6)[0]
        wrist_view = p.computeViewMatrix(eef_pos, [TOOL_XY[0], TOOL_XY[1], TOOL_Z], [0, 1, 0])
        _, _, rgb_w, _, _ = p.getCameraImage(wrist_img_size, wrist_img_size, wrist_view, main_proj)
        img_wrist = np.ascontiguousarray(rgb_w.reshape(wrist_img_size, wrist_img_size, 4)[:, :, :3]).copy()
        
        img_main[10:10+wrist_img_size, IMG_SIZE-10-wrist_img_size:IMG_SIZE-10] = img_wrist
        cv2.rectangle(img_main, (IMG_SIZE-10-wrist_img_size, 10), (IMG_SIZE-10, 10+wrist_img_size), (255, 255, 255), 2)
        cv2.putText(img_main, "Wrist Cam", (IMG_SIZE-10-wrist_img_size+5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        frames.append(img_main)

def run_logic():
    frames = []
    grasp_orn = [np.pi, 0, 0]
    target_z = TOOL_Z + 0.15

    move_robot_safely([TOOL_XY[0], TOOL_XY[1], target_z], grasp_orn, steps=100, frames=frames)
    
    out_path = os.path.join(OUT_DIR, 'standard_ur5_logic.mp4')
    writer = imageio.get_writer(out_path, fps=30)
    for f in frames:
        writer.append_data(f)
    writer.close()
    print(f"\n✅ 视频已保存: {out_path}")

if __name__ == '__main__':
    run_logic()
    p.disconnect()
