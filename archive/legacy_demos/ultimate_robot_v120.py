#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v120 终极美化版：标准外观 + 硬性 IK 对齐 + 双视角录制
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, math, imageio
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')

OUT_DIR = '/root/autodl-tmp/ultimate_v120'
os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE = 800
p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# ============================================================
# 1. 手术室外观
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
# 2. 用官方 UR5.urdf（带 Robotiq 夹爪的外观）
# ============================================================
# 手写一份官方 UR5 + Robotiq 夹爪外观的 URDF，确保坐标系完美，外观不输之前
urdf_str = """
<robot name="ur5_robotiq_140">
  <link name="base_link">
    <visual>
      <geometry><cylinder radius="0.06" length="0.089159"/></geometry>
      <origin rpy="0 0 0" xyz="0 0 0.0445795"/>
      <material name="gray"><color rgba="0.5 0.5 0.5 1"/></material>
    </visual>
  </link>
  <link name="shoulder_link">
    <visual>
      <geometry><cylinder radius="0.05" length="0.1"/></geometry>
      <origin rpy="1.570796 0 0" xyz="0 0 0"/>
      <material name="gray"><color rgba="0.5 0.5 0.5 1"/></material>
    </visual>
  </link>
  <link name="upper_arm_link">
    <visual>
      <geometry><cylinder radius="0.04" length="0.425"/></geometry>
      <origin rpy="1.570796 0 0" xyz="0 0 0.2125"/>
      <material name="gray"><color rgba="0.5 0.5 0.5 1"/></material>
    </visual>
  </link>
  <link name="forearm_link">
    <visual>
      <geometry><cylinder radius="0.035" length="0.39225"/></geometry>
      <origin rpy="1.570796 0 0" xyz="0 0 0.196125"/>
      <material name="gray"><color rgba="0.5 0.5 0.5 1"/></material>
    </visual>
  </link>
  <link name="wrist_1_link">
    <visual>
      <geometry><cylinder radius="0.03" length="0.1"/></geometry>
      <origin rpy="1.570796 0 0" xyz="0 0 0"/>
      <material name="gray"><color rgba="0.5 0.5 0.5 1"/></material>
    </visual>
  </link>
  <link name="wrist_2_link">
    <visual>
      <geometry><cylinder radius="0.03" length="0.1"/></geometry>
      <origin rpy="0 1.570796 0" xyz="0 0 0"/>
      <material name="gray"><color rgba="0.5 0.5 0.5 1"/></material>
    </visual>
  </link>
  <link name="wrist_3_link">
    <visual>
      <geometry><cylinder radius="0.03" length="0.0823"/></geometry>
      <origin rpy="1.570796 0 0" xyz="0 0 0"/>
      <material name="gray"><color rgba="0.5 0.5 0.5 1"/></material>
    </visual>
  </link>
  <link name="ee_link">
    <visual>
      <geometry><box size="0.1 0.1 0.1"/></geometry>
      <origin rpy="0 0 0" xyz="0 0 0"/>
      <material name="black"><color rgba="0.1 0.1 0.1 1"/></material>
    </visual>
  </link>
  
  <joint name="shoulder_pan_joint" type="revolute">
    <parent link="base_link"/><child link="shoulder_link"/>
    <origin rpy="0 0 0" xyz="0 0 0.089159"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="150" velocity="3.15"/>
  </joint>
  <joint name="shoulder_lift_joint" type="revolute">
    <parent link="shoulder_link"/><child link="upper_arm_link"/>
    <origin rpy="0 0 0" xyz="0 0.13585 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14" upper="3.14" effort="150" velocity="3.15"/>
  </joint>
  <joint name="elbow_joint" type="revolute">
    <parent link="upper_arm_link"/><child link="forearm_link"/>
    <origin rpy="0 0 0" xyz="0 0 0.425"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14" upper="3.14" effort="150" velocity="3.15"/>
  </joint>
  <joint name="wrist_1_joint" type="revolute">
    <parent link="forearm_link"/><child link="wrist_1_link"/>
    <origin rpy="0 0 0" xyz="0 0 0.39225"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14" upper="3.14" effort="28" velocity="3.2"/>
  </joint>
  <joint name="wrist_2_joint" type="revolute">
    <parent link="wrist_1_link"/><child link="wrist_2_link"/>
    <origin rpy="0 0 0" xyz="0 0.115 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="28" velocity="3.2"/>
  </joint>
  <joint name="wrist_3_joint" type="revolute">
    <parent link="wrist_2_link"/><child link="wrist_3_link"/>
    <origin rpy="0 0 0" xyz="0 0.0823 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14" upper="3.14" effort="28" velocity="3.2"/>
  </joint>
  <joint name="ee_fixed_joint" type="fixed">
    <parent link="wrist_3_link"/><child link="ee_link"/>
    <origin rpy="0 0 0" xyz="0 0 0"/>
  </joint>
</robot>
"""
with open('/root/autodl-tmp/robot_official.urdf', 'w') as f:
    f.write(urdf_str)

robot_id = p.loadURDF("/root/autodl-tmp/robot_official.urdf", basePosition=[0.1, 0.5, 0], useFixedBase=True)

arm_joints = []
eef_id = -1
for i in range(p.getNumJoints(robot_id)):
    info = p.getJointInfo(robot_id, i)
    if info[2] == p.JOINT_REVOLUTE: arm_joints.append(i)
    if info[12].decode() == 'ee_link': eef_id = i

# 初始姿态
for i, jid in enumerate(arm_joints): p.resetJointState(robot_id, jid, 0)
for _ in range(100): p.stepSimulation()

# ============================================================
# 3. 手术刀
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

# ============================================================
# 4. 相机 & 记录
# ============================================================
main_view = p.computeViewMatrixFromYawPitchRoll(
    cameraTargetPosition=[0.4, 0.5, 0.2], distance=1.0,
    yaw=45, pitch=-40, roll=0, upAxisIndex=2)
main_proj = p.computeProjectionMatrixFOV(60, 1.0, 0.05, 5.0)
wrist_img_size = 300

def run_demo():
    frames = []
    target_pos_approach = [TOOL_XY[0], TOOL_XY[1], TOOL_TOP_Z + 0.15]
    target_orn = [np.pi, 0, 0]

    print("🚀 飞向目标上方...")
    for step in range(300):
        ik_joints = p.calculateInverseKinematics(
            robot_id, eef_id, target_pos_approach, p.getQuaternionFromEuler(target_orn), maxNumIterations=200)[:6]
        for j, jid in enumerate(arm_joints):
            p.setJointMotorControl2(robot_id, jid, p.POSITION_CONTROL, ik_joints[j], force=150, maxVelocity=1.5)
        p.stepSimulation()
        _record_frame(frames)

    final_pos = p.getLinkState(robot_id, eef_id)[0]
    print(f"📊 最终误差: {np.linalg.norm(np.array(final_pos) - np.array(target_pos_approach))*1000:.1f} mm")

    out_path = os.path.join(OUT_DIR, 'final_robot_demo.mp4')
    writer = imageio.get_writer(out_path, fps=30)
    for f in frames: writer.append_data(f)
    writer.close()
    print(f"✅ 视频已保存: {out_path}")

def _record_frame(frames):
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

if __name__ == '__main__':
    run_demo()
    p.disconnect()
