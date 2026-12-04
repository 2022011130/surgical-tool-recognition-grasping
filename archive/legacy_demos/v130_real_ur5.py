#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v130 真实 UR5 外观版：底座旋转 + 全程坐标打印 + 视频
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, math, imageio
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')

OUT_DIR = '/root/autodl-tmp/v130_real_ur5'
os.makedirs(OUT_DIR, exist_ok=True)
IMG_SIZE = 800

p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# ============================================================
# 1. 环境：真实手术室
# ============================================================
plane = p.loadURDF("plane.urdf")
p.changeVisualShape(plane, -1, rgbaColor=[0.15, 0.25, 0.2, 1])

TABLE_CENTER = [0.4, 0.5, 0.15]
TABLE_HALF = [0.35, 0.35, 0.05]
p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=TABLE_HALF),
                  p.createVisualShape(p.GEOM_BOX, halfExtents=TABLE_HALF, rgbaColor=[0.7, 0.85, 0.75, 1]),
                  TABLE_CENTER)
TABLE_TOP_Z = 0.20

# ============================================================
# 2. 加载你项目里的真·UR5 + Robotiq 140
# ============================================================
URDF_PATH = "/root/autodl-tmp/pybullet_ur5_robotiq/urdf/ur5_robotiq_140.urdf"

# ⭐ 核心：底座旋转 -90°，解决“飞向桌子后面”的致命 Bug
ROBOT_BASE_POS = [0.1, 0.5, 0]
ROBOT_BASE_ORN = p.getQuaternionFromEuler([0, 0, -np.pi/2])

robot_id = p.loadURDF(URDF_PATH, basePosition=ROBOT_BASE_POS, baseOrientation=ROBOT_BASE_ORN, useFixedBase=True)

# 自动识别 6 个运动关节 + 末端
arm_joints = []
eef_id = -1
for i in range(p.getNumJoints(robot_id)):
    info = p.getJointInfo(robot_id, i)
    if info[2] == p.JOINT_REVOLUTE and len(arm_joints) < 6:
        arm_joints.append(i)
    name = info[12].decode()
    if 'ee_link' in name:
        eef_id = i

if eef_id == -1:
    eef_id = arm_joints[-1]

print(f"✅ 加载真·UR5: {len(arm_joints)} 个运动关节，末端 link {eef_id}")

# 初始姿态：标准直立姿态
for i, jid in enumerate(arm_joints):
    p.resetJointState(robot_id, jid, 0)
for _ in range(200): p.stepSimulation()

# ============================================================
# 3. 手术工具
# ============================================================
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

# ============================================================
# 4. 相机
# ============================================================
main_view = p.computeViewMatrixFromYawPitchRoll(
    cameraTargetPosition=[0.4, 0.5, 0.2], distance=1.0,
    yaw=45, pitch=-40, roll=0, upAxisIndex=2)
main_proj = p.computeProjectionMatrixFOV(60, 1.0, 0.05, 5.0)
wrist_size = 300

# ============================================================
# 5. 抓取动作 + 全程坐标打印
# ============================================================
def run_grasp():
    frames = []
    target_orn = [np.pi, 0, 0]

    # 阶段1：接近工具上方
    approach_z = TOOL_TOP_Z + 0.15
    target_approach = [TOOL_XY[0], TOOL_XY[1], approach_z]

    print(f"\n🚀 阶段1：飞向工具上方 {target_approach}")
    print(f"{'Step':>4} | {'末端 X':>8} {'Y':>8} {'Z':>8} | {'工具 X':>8} {'Y':>8} {'Z':>8} | {'距离(mm)':>10}")
    print("-" * 80)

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
            print(f"{step:>4} | {eef_pos[0]:>8.4f} {eef_pos[1]:>8.4f} {eef_pos[2]:>8.4f} | "
                  f"{tool_pos[0]:>8.4f} {tool_pos[1]:>8.4f} {tool_pos[2]:>8.4f} | {dist:>10.1f}")

        _record_frame(frames)

    # 阶段2：下降
    grasp_z = TOOL_TOP_Z + 0.03
    target_grasp = [TOOL_XY[0], TOOL_XY[1], grasp_z]

    print(f"\n⬇️ 阶段2：下降到 {target_grasp}")
    print(f"{'Step':>4} | {'末端 X':>8} {'Y':>8} {'Z':>8} | {'距离(mm)':>10}")
    print("-" * 50)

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

    # 阶段3：闭合夹爪
    print(f"\n✋ 阶段3：闭合夹爪")
    gripper_joints = []
    for i in range(p.getNumJoints(robot_id)):
        info = p.getJointInfo(robot_id, i)
        name = info[1].decode().lower()
        if 'finger' in name or 'gripper' in name:
            gripper_joints.append(i)

    if gripper_joints:
        print(f"   发现 {len(gripper_joints)} 个夹爪关节")
        for step in range(100):
            for jid in gripper_joints:
                p.setJointMotorControl2(robot_id, jid, p.POSITION_CONTROL, 0.0, force=500)
            p.stepSimulation()
            _record_frame(frames)
    else:
        print("   ⚠️ 该 URDF 未包含夹爪关节，跳过闭合")

    # 阶段4：抬起
    print(f"\n⬆️ 阶段4：抬起")
    lift_z = grasp_z + 0.15
    target_lift = [TOOL_XY[0], TOOL_XY[1], lift_z]

    z_before = p.getBasePositionAndOrientation(tid)[0][2]
    for step in range(200):
        ik_joints = p.calculateInverseKinematics(
            robot_id, eef_id, target_lift, p.getQuaternionFromEuler(target_orn),
            maxNumIterations=200)[:6]

        for j, jid in enumerate(arm_joints):
            p.setJointMotorControl2(robot_id, jid, p.POSITION_CONTROL, ik_joints[j], force=150, maxVelocity=1.5)
        if gripper_joints:
            for jid in gripper_joints:
                p.setJointMotorControl2(robot_id, jid, p.POSITION_CONTROL, 0.0, force=500)
        p.stepSimulation()
        _record_frame(frames)

    z_after = p.getBasePositionAndOrientation(tid)[0][2]

    print(f"\n📊 最终结果：")
    print(f"   工具抬起高度：{(z_after - z_before)*1000:+.1f} mm")
    print(f"   最终末端坐标：{p.getLinkState(robot_id, eef_id)[0]}")
    print(f"   最终工具坐标：{p.getBasePositionAndOrientation(tid)[0]}")

    out_path = os.path.join(OUT_DIR, 'v130_grasp.mp4')
    writer = imageio.get_writer(out_path, fps=30)
    for f in frames:
        writer.append_data(f)
    writer.close()
    print(f"\n✅ 视频保存：{out_path}")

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
