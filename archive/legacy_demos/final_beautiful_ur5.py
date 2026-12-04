#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v110 完美外观版：加载真·UR5模型 + 坐标系硬修正 + 真·双视角视频
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, math, imageio
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140

OUT_DIR = '/root/autodl-tmp/final_beautiful_ur5'
os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE = 800
p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# ============================================================
# 1. 极致美化：手术室环境
# ============================================================
plane = p.loadURDF("plane.urdf")
p.changeVisualShape(plane, -1, rgbaColor=[0.1, 0.2, 0.15, 1]) # 深绿手术室地胶

# 手术台（浅绿无菌布）
TABLE_CENTER = [0.4, 0.5, 0.15] 
TABLE_HALF = [0.35, 0.35, 0.05] 
p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=TABLE_HALF),
                  p.createVisualShape(p.GEOM_BOX, halfExtents=TABLE_HALF, rgbaColor=[0.7, 0.85, 0.75, 1]),
                  TABLE_CENTER)
TABLE_TOP_Z = 0.20 

# ============================================================
# 2. 加载真正的 UR5 + Robotiq 140（带底座旋转修复）
# ============================================================
# 底座放在 0.15，并且旋转 -90 度，正对桌子
ROBOT_BASE_POS = [0.15, 0.5, 0.0]
ROBOT_BASE_ORN = p.getQuaternionFromEuler([0, 0, -np.pi/2]) 

# 这里加载真实模型
robot = UR5Robotiq140(ROBOT_BASE_POS, p.getEulerFromQuaternion(ROBOT_BASE_ORN))
robot.load()

# 重置为全 0 初始姿态（因为真实模型有它自己的初始姿态）
for i, jid in enumerate(robot.arm_controllable_joints):
    p.resetJointState(robot.id, jid, 0)
for _ in range(100): p.stepSimulation()

# ============================================================
# 3. 加载质感手术刀
# ============================================================
TOOL_XY = [0.4, 0.5]
path = '/root/autodl-tmp/models/edinburgh_real_tools/scalpel1.obj'
tc_tool = p.createCollisionShape(p.GEOM_MESH, fileName=path)
# 银白色金属材质
tv_tool = p.createVisualShape(p.GEOM_MESH, fileName=path, rgbaColor=[0.9, 0.9, 0.95, 1]) 
tid = p.createMultiBody(0.2, tc_tool, tv_tool, [TOOL_XY[0], TOOL_XY[1], TABLE_TOP_Z + 0.05], 
                        p.getQuaternionFromEuler([np.pi/2, 0, 0]))
for _ in range(1000): p.stepSimulation()
aabb_min, aabb_max = p.getAABB(tid)
TOOL_TOP_Z = aabb_max[2]
print(f"✅ 真实工具就位，顶面 Z: {TOOL_TOP_Z:.4f}")

# ============================================================
# 4. 相机
# ============================================================
main_view = p.computeViewMatrixFromYawPitchRoll(
    cameraTargetPosition=[0.4, 0.5, 0.2], distance=1.0,
    yaw=45, pitch=-40, roll=0, upAxisIndex=2)
main_proj = p.computeProjectionMatrixFOV(60, 1.0, 0.05, 5.0)
wrist_img_size = 300

# ============================================================
# 5. 动作逻辑
# ============================================================
def run_grasp_demo():
    frames = []
    target_pos_approach = [TOOL_XY[0], TOOL_XY[1], TOOL_TOP_Z + 0.15]
    target_orn = [np.pi, 0, 0] # 垂直向下

    print("🚀 开始接近...")
    for step in range(200):
        # 使用原生的 move_ee，因为我们修复了底座朝向
        robot.move_ee(target_pos_approach + target_orn, 'end')
        robot.move_gripper(0.085)
        p.stepSimulation()
        _record_frame(frames)

    print("⬇️ 准备下降...")
    # 为了不穿模，下降到工具上方 2cm
    target_pos_grasp = [TOOL_XY[0], TOOL_XY[1], TOOL_TOP_Z + 0.02]
    for step in range(150):
        robot.move_ee(target_pos_grasp + target_orn, 'end')
        robot.move_gripper(0.085)
        p.stepSimulation()
        _record_frame(frames)

    print("✋ 闭合夹爪...")
    for step in range(100):
        robot.move_ee(target_pos_grasp + target_orn, 'end')
        robot.move_gripper(0.0) # 闭合
        p.stepSimulation()
        _record_frame(frames)
        
    c_pts = p.getContactPoints(tid, robot.id)
    print(f"🔗 接触点数: {len(c_pts)}点 / {sum(x[9] for x in c_pts):.1f}N")

    print("⬆️ 抬起...")
    z_before = p.getBasePositionAndOrientation(tid)[0][2]
    for step in range(200):
        target_lift = [TOOL_XY[0], TOOL_XY[1], TOOL_TOP_Z + 0.15]
        robot.move_ee(target_lift + target_orn, 'end')
        robot.move_gripper(0.0)
        p.stepSimulation()
        _record_frame(frames)

    z_after = p.getBasePositionAndOrientation(tid)[0][2]
    print(f"📊 抬升高度: {(z_after - z_before)*1000:+.1f}mm")

    out_path = os.path.join(OUT_DIR, 'beautiful_grasp.mp4')
    writer = imageio.get_writer(out_path, fps=30)
    for f in frames: writer.append_data(f)
    writer.close()
    print(f"✅ 最终视频已保存: {out_path}")

def _record_frame(frames):
    _, _, rgb, _, _ = p.getCameraImage(IMG_SIZE, IMG_SIZE, main_view, main_proj)
    img_main = np.ascontiguousarray(rgb.reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3]).copy()
    
    # 腕部相机
    eef_pos = p.getLinkState(robot.id, robot.eef_id)[0]
    wrist_view = p.computeViewMatrix(eef_pos, [TOOL_XY[0], TOOL_XY[1], TABLE_TOP_Z], [0, 1, 0])
    _, _, rgb_w, _, _ = p.getCameraImage(wrist_img_size, wrist_img_size, wrist_view, main_proj)
    img_wrist = np.ascontiguousarray(rgb_w.reshape(wrist_img_size, wrist_img_size, 4)[:, :, :3]).copy()
    
    img_main[10:10+wrist_img_size, IMG_SIZE-10-wrist_img_size:IMG_SIZE-10] = img_wrist
    cv2.rectangle(img_main, (IMG_SIZE-10-wrist_img_size, 10), (IMG_SIZE-10, 10+wrist_img_size), (255, 255, 255), 2)
    cv2.putText(img_main, "Wrist Cam", (IMG_SIZE-10-wrist_img_size+5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    frames.append(img_main)

if __name__ == '__main__':
    run_grasp_demo()
    p.disconnect()
