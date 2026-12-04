#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v140 死锁终结版：不旋转底座，严格对齐夹爪，完整视频
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, math, imageio
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')

OUT_DIR = '/root/autodl-tmp/v140_gripper_truth'
os.makedirs(OUT_DIR, exist_ok=True)
IMG_SIZE = 800

p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# 环境
plane = p.loadURDF("plane.urdf")
p.changeVisualShape(plane, -1, rgbaColor=[0.15, 0.25, 0.2, 1])

TABLE_CENTER = [0.4, 0.5, 0.15]
TABLE_HALF = [0.35, 0.35, 0.05]
p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=TABLE_HALF),
                  p.createVisualShape(p.GEOM_BOX, halfExtents=TABLE_HALF, rgbaColor=[0.7, 0.85, 0.75, 1]),
                  TABLE_CENTER)
TABLE_TOP_Z = 0.20

# ⭐ 关键：底座放回原始位置，不旋转！
URDF_PATH = "/root/autodl-tmp/pybullet_ur5_robotiq/urdf/ur5_robotiq_140.urdf"
ROBOT_BASE_POS = [0.0, 0.5, 0]

robot_id = p.loadURDF(URDF_PATH, basePosition=ROBOT_BASE_POS, useFixedBase=True)

# 获取关节和夹爪
arm_joints = []
eef_id = -1
finger_joints = []
for i in range(p.getNumJoints(robot_id)):
    info = p.getJointInfo(robot_id, i)
    if info[2] == p.JOINT_REVOLUTE and len(arm_joints) < 6:
        arm_joints.append(i)
    name = info[12].decode()
    jname = info[1].decode()
    if 'ee_link' in name:
        eef_id = i
    if 'finger' in jname or 'gripper' in jname:
        finger_joints.append(i)

print(f"✅ UR5 就位: {len(arm_joints)} 关节, 末端 {eef_id}, 夹爪关节 {len(finger_joints)} 个")

# 初始全 0
for i, jid in enumerate(arm_joints):
    p.resetJointState(robot_id, jid, 0)
for _ in range(200): p.stepSimulation()

# 手术刀
TOOL_XY = [0.4, 0.5]
path = '/root/autodl-tmp/models/edinburgh_real_tools/scalpel1.obj'
tc_tool = p.createCollisionShape(p.GEOM_MESH, fileName=path)
tv_tool = p.createVisualShape(p.GEOM_MESH, fileName=path, rgbaColor=[0.9, 0.9, 0.95, 1])
tid = p.createMultiBody(0.2, tc_tool, tv_tool, [TOOL_XY[0], TOOL_XY[1], TABLE_TOP_Z + 0.05],
                        p.getQuaternionFromEuler([np.pi/2, 0, 0]))
for _ in range(1000): p.stepSimulation()
aabb_min, aabb_max = p.getAABB(tid)
TOOL_TOP_Z = aabb_max[2]
print(f"✅ 工具就位，顶面 Z: {TOOL_TOP_Z:.4f}")

# 相机
main_view = p.computeViewMatrixFromYawPitchRoll(
    cameraTargetPosition=[0.4, 0.5, 0.2], distance=1.0,
    yaw=45, pitch=-40, roll=0, upAxisIndex=2)
main_proj = p.computeProjectionMatrixFOV(60, 1.0, 0.05, 5.0)
wrist_size = 300

def run_grasp():
    frames = []
    target_orn = [np.pi, 0, 0]
    
    approach_z = TOOL_TOP_Z + 0.15
    target_approach = [TOOL_XY[0], TOOL_XY[1], approach_z]
    
    print(f"\n🚀 阶段1：飞向 {target_approach}")
    print(f"{'Step':>4} | {'末端 X':>8} {'Y':>8} {'Z':>8} | {'距离(mm)':>10}")
    print("-" * 50)
    
    for step in range(300):
        ik_joints = p.calculateInverseKinematics(
            robot_id, eef_id, target_approach, p.getQuaternionFromEuler(target_orn),
            maxNumIterations=200)[:6]
        
        for j, jid in enumerate(arm_joints):
            p.setJointMotorControl2(robot_id, jid, p.POSITION_CONTROL, ik_joints[j], force=150, maxVelocity=1.5)
        p.stepSimulation()
        
        if step % 30 == 0:
            eef_pos = p.getLinkState(robot_id, eef_id)[0]
            tool_pos = p.getBasePositionAndOrientation(tid)[0]
            dist = np.linalg.norm(np.array(eef_pos) - np.array(tool_pos)) * 1000
            print(f"{step:>4} | {eef_pos[0]:>8.4f} {eef_pos[1]:>8.4f} {eef_pos[2]:>8.4f} | {dist:>10.1f}")
        _record_frame(frames)
        
    # 打印指尖真实坐标
    pad_l = p.getLinkState(robot_id, 12)[0] if len(p.getNumJoints(robot_id)) > 12 else eef_pos
    pad_r = p.getLinkState(robot_id, 17)[0] if len(p.getNumJoints(robot_id)) > 17 else eef_pos
    print(f"   [指尖检测] 左指尖: {[f'{v:.3f}' for v in pad_l]}, 右指尖: {[f'{v:.3f}' for v in pad_r]}")

    # 阶段2：下降
    grasp_z = TOOL_TOP_Z + 0.03
    target_grasp = [TOOL_XY[0], TOOL_XY[1], grasp_z]
    
    print(f"\n⬇️ 阶段2：下降到 {target_grasp}")
    for step in range(200):
        ik_joints = p.calculateInverseKinematics(
            robot_id, eef_id, target_grasp, p.getQuaternionFromEuler(target_orn),
            maxNumIterations=200)[:6]
        
        for j, jid in enumerate(arm_joints):
            p.setJointMotorControl2(robot_id, jid, p.POSITION_CONTROL, ik_joints[j], force=150, maxVelocity=1.0)
        p.stepSimulation()
        
        if step % 20 == 0:
            eef_pos = p.getLinkState(robot_id, eef_id)[0]
            tool_pos = p.getBasePositionAndOrientation(tid)[0]
            dist = np.linalg.norm(np.array(eef_pos) - np.array(tool_pos)) * 1000
            print(f"{step:>4} | {eef_pos[0]:>8.4f} {eef_pos[1]:>8.4f} {eef_pos[2]:>8.4f} | {dist:>10.1f}")
        _record_frame(frames)

    # 阶段3：夹紧
    print(f"\n✋ 阶段3：强闭合夹爪")
    for step in range(100):
        for jid in finger_joints:
            # 强制给一个负角度，让夹爪死死夹住
            p.setJointMotorControl2(robot_id, jid, p.POSITION_CONTROL, -0.5, force=1000)
        p.stepSimulation()
        _record_frame(frames)

    # 打印当前真实接触力
    c_pts = p.getContactPoints(tid, robot_id)
    print(f"🔗 接触点数: {len(c_pts)}点 / {sum(x[9] for x in c_pts):.1f}N")

    # 阶段4：抬起
    print(f"\n⬆️ 阶段4：抬起")
    target_lift = [TOOL_XY[0], TOOL_XY[1], grasp_z + 0.15]
    z_before = p.getBasePositionAndOrientation(tid)[0][2]
    
    for step in range(200):
        ik_joints = p.calculateInverseKinematics(
            robot_id, eef_id, target_lift, p.getQuaternionFromEuler(target_orn),
            maxNumIterations=200)[:6]
        for j, jid in enumerate(arm_joints):
            p.setJointMotorControl2(robot_id, jid, p.POSITION_CONTROL, ik_joints[j], force=150, maxVelocity=1.5)
        for jid in finger_joints:
            p.setJointMotorControl2(robot_id, jid, p.POSITION_CONTROL, -0.5, force=1000)
        p.stepSimulation()
        _record_frame(frames)

    z_after = p.getBasePositionAndOrientation(tid)[0][2]
    print(f"\n📊 最终抬升高度: {(z_after - z_before)*1000:+.1f} mm")

    out_path = os.path.join(OUT_DIR, 'v140_grasp.mp4')
    writer = imageio.get_writer(out_path, fps=30)
    for f in frames: writer.append_data(f)
    writer.close()
    print(f"✅ 视频已保存: {out_path}")

def _record_frame(frames):
    _, _, rgb, _, _ = p.getCameraImage(IMG_SIZE, IMG_SIZE, main_view, main_proj)
    img = np.ascontiguousarray(rgb.reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3]).copy()

    eef_pos = p.getLinkState(robot_id, eef_id)[0]
    wrist_view = p.computeViewMatrix(eef_pos, [TOOL_XY[0], TOOL_XY[1], TABLE_TOP_Z], [0, 1, 0])
    _, _, rgb_w, _, _ = p.getCameraImage(wrist_size, wrist_size, wrist_view, main_proj)
    img_w = np.ascontiguousarray(rgb_w.reshape(wrist_size, wrist_size, 4)[:, :, :3]).copy()

    img[10:10+wrist_size, IMG_SIZE-10-wrist_size:IMG_SIZE-10] = img_w
    cv2.rectangle(img, (IMG_SIZE-10-wrist_size, 10), (IMG_SIZE-10, 10+wrist_size), (255,255,255), 2)
    cv2.putText(img, "Wrist Cam", (IMG_SIZE-10-wrist_size+5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    frames.append(img)

if __name__ == '__main__':
    run_grasp()
    p.disconnect()
