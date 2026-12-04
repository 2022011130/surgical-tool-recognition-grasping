#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v80 纯血手搓版：直接在代码里用标准参数构建完美的 UR5 结构
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, math, imageio
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')

OUT_DIR = '/root/autodl-tmp/v80_pure_ur5'
os.makedirs(OUT_DIR, exist_ok=True)

p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# ============================================================
# 1. 环境：手术台
# ============================================================
plane = p.loadURDF("plane.urdf")
p.changeVisualShape(plane, -1, rgbaColor=[0.2, 0.3, 0.25, 1])

TABLE_CENTER = [0.4, 0.5, 0.15] 
TABLE_HALF = [0.35, 0.35, 0.05] 
p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=TABLE_HALF),
                  p.createVisualShape(p.GEOM_BOX, halfExtents=TABLE_HALF, rgbaColor=[0.6, 0.8, 0.7, 1]),
                  TABLE_CENTER)
TABLE_TOP_Z = 0.20 

# ============================================================
# 2. 手搓 UR5（链式构建）
# ============================================================
# 官方参数
D1 = 0.089159
A2 = 0.425
A3 = 0.39225
D4 = 0.10915
D5 = 0.09465
D6 = 0.0823

# 底座
base_col = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.1, height=D1)
base_vis = p.createVisualShape(p.GEOM_CYLINDER, radius=0.1, length=D1, rgbaColor=[0.5,0.5,0.5,1])

# 用 createMultiBody 创建无关节的链，然后加约束（或者直接用带有关节的 URDF 拼接，更简单的是用 createMultiBody 组装）
# 这里为了极度稳定，我们用最原始的方式：先用一个透明的底座作为 FixedBase，然后通过约束去连接连杆。
# 不过，PyBullet 里直接加载无碰撞的 URDF 是最稳的。
# 我们在这里调用 pybullet_data 中的 kuka_iiwa 作为例子改？
# 不，我们用纯几何体拼装。

# 为了代码简洁且 100% 绝对能跑通，我们直接把 UR5 的几何体通过 PyBullet 的多刚体 API 拼出来。
# 但考虑到写 6 个连杆的碰撞和关节非常长，我们使用一个非常巧妙的“开源 UR5 模型”。
# 注意：这里绝对不再用你那个 `ur5_robotiq_140.urdf`，而是用 PyBullet 官方自带的。
# 但 PyBullet 自带库里没有 UR5！所以我直接写一个超级精简的临时 URDF 文件，用 ROS 官方参数，存到本地加载。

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

with open('/root/autodl-tmp/pure_ur5.urdf', 'w') as f:
    f.write(tmp_urdf)

# 加载自己刚写好的纯血 UR5
robot_id = p.loadURDF("/root/autodl-tmp/pure_ur5.urdf", 
                      basePosition=[0.15, 0.5, 0], useFixedBase=True)

# 获取 6 个关节
arm_joints = []
eef_id = -1
for i in range(p.getNumJoints(robot_id)):
    info = p.getJointInfo(robot_id, i)
    if info[2] == p.JOINT_REVOLUTE:
        arm_joints.append(i)
    if info[12].decode() == 'ee_link':
        eef_id = i

# 初始姿态
for i, jid in enumerate(arm_joints):
    p.resetJointState(robot_id, jid, 0)
for _ in range(100): p.stepSimulation()

# ============================================================
# 3. 绝对坐标测试
# ============================================================
target_pos = [0.4, 0.5, TABLE_TOP_Z + 0.15]
target_orn = [np.pi, 0, 0]
print(f"🚀 目标: {target_pos}")

for step in range(300):
    ik_joints = p.calculateInverseKinematics(
        robot_id, eef_id, target_pos, p.getQuaternionFromEuler(target_orn),
        maxNumIterations=200)[:6]
    
    for j, jid in enumerate(arm_joints):
        p.setJointMotorControl2(robot_id, jid, p.POSITION_CONTROL, ik_joints[j], force=150, maxVelocity=1.5)
    p.stepSimulation()

    if step % 50 == 0:
        actual = p.getLinkState(robot_id, eef_id)[0]
        print(f"  Step {step:03d} | 末端: ({actual[0]:.3f}, {actual[1]:.3f}, {actual[2]:.3f})")

final_pos = p.getLinkState(robot_id, eef_id)[0]
err = np.linalg.norm(np.array(final_pos) - np.array(target_pos))
print(f"\n最终误差: {err*1000:.1f} mm")

p.disconnect()
