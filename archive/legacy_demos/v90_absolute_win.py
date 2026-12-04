#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v90 绝对胜利版：基座旋转对齐 + 坐标系强制匹配 + 自运行测试
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, math, imageio
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')

OUT_DIR = '/root/autodl-tmp/v90_absolute_win'
os.makedirs(OUT_DIR, exist_ok=True)

p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# ============================================================
# 1. 环境：手术台
# ============================================================
plane = p.loadURDF("plane.urdf")
p.changeVisualShape(plane, -1, rgbaColor=[0.2, 0.3, 0.25, 1])

# 桌子放在正前方 (x=0.4)
TABLE_CENTER = [0.4, 0.5, 0.15] 
TABLE_HALF = [0.35, 0.35, 0.05] 
p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=TABLE_HALF),
                  p.createVisualShape(p.GEOM_BOX, halfExtents=TABLE_HALF, rgbaColor=[0.6, 0.8, 0.7, 1]),
                  TABLE_CENTER)
TABLE_TOP_Z = 0.20 

# ============================================================
# 2. 手搓 UR5（加上了底座旋转矫正）
# ============================================================
tmp_urdf = """
<robot name="pure_ur5">
  <link name="base_link">
    <visual>
      <geometry><cylinder radius="0.05" length="0.089159"/></geometry>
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
  <link name="ee_link"/>

  <joint name="shoulder_pan_joint" type="revolute">
    <parent link="base_link"/><child link="shoulder_link"/>
    <origin rpy="0 0 0" xyz="0 0 0.089159"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14159" upper="3.14159" effort="150" velocity="3.15"/>
  </joint>
  <joint name="shoulder_lift_joint" type="revolute">
    <parent link="shoulder_link"/><child link="upper_arm_link"/>
    <origin rpy="0 0 0" xyz="0 0.13585 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14159" upper="3.14159" effort="150" velocity="3.15"/>
  </joint>
  <joint name="elbow_joint" type="revolute">
    <parent link="upper_arm_link"/><child link="forearm_link"/>
    <origin rpy="0 0 0" xyz="0 0 0.425"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14159" upper="3.14159" effort="150" velocity="3.15"/>
  </joint>
  <joint name="wrist_1_joint" type="revolute">
    <parent link="forearm_link"/><child link="wrist_1_link"/>
    <origin rpy="0 0 0" xyz="0 0 0.39225"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14159" upper="3.14159" effort="28" velocity="3.2"/>
  </joint>
  <joint name="wrist_2_joint" type="revolute">
    <parent link="wrist_1_link"/><child link="wrist_2_link"/>
    <origin rpy="0 0 0" xyz="0 0.115 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14159" upper="3.14159" effort="28" velocity="3.2"/>
  </joint>
  <joint name="wrist_3_joint" type="revolute">
    <parent link="wrist_2_link"/><child link="wrist_3_link"/>
    <origin rpy="0 0 0" xyz="0 0.0823 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14159" upper="3.14159" effort="28" velocity="3.2"/>
  </joint>
  <joint name="ee_fixed_joint" type="fixed">
    <parent link="wrist_3_link"/><child link="ee_link"/>
    <origin rpy="0 0 0" xyz="0 0 0"/>
  </joint>
</robot>
"""
with open('/root/autodl-tmp/pure_ur5_v90.urdf', 'w') as f:
    f.write(tmp_urdf)

# ⭐ 核心修改：基座放在 y=0.5，但强制绕 Z 轴旋转 -90 度 (-1.5708 弧度) 指向正前方 X 轴
ROBOT_BASE_POS = [0.1, 0.5, 0.0]
ROBOT_BASE_ORN = p.getQuaternionFromEuler([0, 0, -np.pi/2]) 
robot_id = p.loadURDF("/root/autodl-tmp/pure_ur5_v90.urdf", 
                      basePosition=ROBOT_BASE_POS, baseOrientation=ROBOT_BASE_ORN, 
                      useFixedBase=True)

arm_joints = []
eef_id = -1
for i in range(p.getNumJoints(robot_id)):
    info = p.getJointInfo(robot_id, i)
    if info[2] == p.JOINT_REVOLUTE:
        arm_joints.append(i)
    if info[12].decode() == 'ee_link':
        eef_id = i

# 初始全 0 姿态
for i, jid in enumerate(arm_joints):
    p.resetJointState(robot_id, jid, 0)
for _ in range(100): p.stepSimulation()

# ============================================================
# 3. 飞行测试
# ============================================================
target_pos = [0.4, 0.5, TABLE_TOP_Z + 0.15]
target_orn = [np.pi, 0, 0]
print(f"🚀 目标位置: {target_pos}")

for step in range(400):
    ik_joints = p.calculateInverseKinematics(
        robot_id, eef_id, target_pos, p.getQuaternionFromEuler(target_orn),
        maxNumIterations=200)[:6]
    
    for j, jid in enumerate(arm_joints):
        p.setJointMotorControl2(robot_id, jid, p.POSITION_CONTROL, ik_joints[j], force=150, maxVelocity=1.5)
    p.stepSimulation()

    if step % 100 == 0:
        actual = p.getLinkState(robot_id, eef_id)[0]
        print(f"  Step {step:03d} | 末端: ({actual[0]:.3f}, {actual[1]:.3f}, {actual[2]:.3f})")

final_pos = p.getLinkState(robot_id, eef_id)[0]
err = np.linalg.norm(np.array(final_pos) - np.array(target_pos))
print(f"\n最终误差: {err*1000:.1f} mm")

p.disconnect()
