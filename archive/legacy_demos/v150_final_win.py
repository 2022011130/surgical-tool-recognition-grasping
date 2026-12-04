#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v150 终极版：正确运动学 + 强制闭合 + 视频保存
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, math, imageio
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')

OUT_DIR = '/root/autodl-tmp/v150_final_win'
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

# ============================================================
# 自建完美的 UR5 运动学（带上标准的指骨结构）
# ============================================================
tmp_urdf = """
<robot name="pure_ur5">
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
      <geometry><box size="0.08 0.08 0.02"/></geometry>
      <origin rpy="0 0 0" xyz="0 0 0"/>
      <material name="gray"><color rgba="0.2 0.2 0.2 1"/></material>
    </visual>
  </link>
  
  <link name="finger_left">
    <visual>
      <geometry><box size="0.02 0.04 0.1"/></geometry>
      <origin rpy="0 0 0" xyz="0 0 0.05"/>
      <material name="gray"><color rgba="0.2 0.2 0.2 1"/></material>
    </visual>
  </link>
  
  <link name="finger_right">
    <visual>
      <geometry><box size="0.02 0.04 0.1"/></geometry>
      <origin rpy="0 0 0" xyz="0 0 0.05"/>
      <material name="gray"><color rgba="0.2 0.2 0.2 1"/></material>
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
  
  <joint name="finger_left_joint" type="prismatic">
    <parent link="ee_link"/><child link="finger_left"/>
    <origin rpy="0 0 0" xyz="0 0.04 0"/>
    <axis xyz="0 -1 0"/>
    <limit lower="0" upper="0.04" effort="100" velocity="0.1"/>
  </joint>
  
  <joint name="finger_right_joint" type="prismatic">
    <parent link="ee_link"/><child link="finger_right"/>
    <origin rpy="0 0 0" xyz="0 -0.04 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="0" upper="0.04" effort="100" velocity="0.1"/>
  </joint>
</robot>
"""
with open('/root/autodl-tmp/pure_ur5_v150.urdf', 'w') as f:
    f.write(tmp_urdf)

# 加载自建 UR5
robot_id = p.loadURDF("/root/autodl-tmp/pure_ur5_v150.urdf", basePosition=[0.1, 0.5, 0], useFixedBase=True)

# 提取关节
arm_joints = []
for i in range(p.getNumJoints(robot_id)):
    if p.getJointInfo(robot_id, i)[2] == p.JOINT_REVOLUTE and len(arm_joints) < 6:
        arm_joints.append(i)
eef_id = 7

for i, jid in enumerate(arm_joints):
    p.resetJointState(robot_id, jid, 0)
for _ in range(100): p.stepSimulation()

# 工具
TOOL_XY = [0.4, 0.5]
path = '/root/autodl-tmp/models/edinburgh_real_tools/scalpel1.obj'
tc_tool = p.createCollisionShape(p.GEOM_MESH, fileName=path)
tv_tool = p.createVisualShape(p.GEOM_MESH, fileName=path, rgbaColor=[0.9, 0.9, 0.95, 1]) 
tid = p.createMultiBody(0.2, tc_tool, tv_tool, [TOOL_XY[0], TOOL_XY[1], TABLE_TOP_Z + 0.05], 
                        p.getQuaternionFromEuler([np.pi/2, 0, 0]))
for _ in range(1000): p.stepSimulation()
aabb_min, aabb_max = p.getAABB(tid)
TOOL_TOP_Z = aabb_max[2]

# 相机
main_view = p.computeViewMatrixFromYawPitchRoll(
    cameraTargetPosition=[0.4, 0.5, 0.2], distance=1.0,
    yaw=45, pitch=-40, roll=0, upAxisIndex=2)
main_proj = p.computeProjectionMatrixFOV(60, 1.0, 0.05, 5.0)
wrist_size = 300

def run_grasp():
    frames = []
    target_orn = [np.pi, 0, 0]
    target_approach = [TOOL_XY[0], TOOL_XY[1], TOOL_TOP_Z + 0.15]
    target_grasp = [TOOL_XY[0], TOOL_XY[1], TOOL_TOP_Z + 0.02]

    print(f"\n🚀 阶段1：飞向 {target_approach}")
    for step in range(300):
        ik_joints = p.calculateInverseKinematics(robot_id, eef_id, target_approach, p.getQuaternionFromEuler(target_orn), maxNumIterations=200)[:6]
        for j, jid in enumerate(arm_joints):
            p.setJointMotorControl2(robot_id, jid, p.POSITION_CONTROL, ik_joints[j], force=150, maxVelocity=1.5)
        # 打开夹爪
        p.setJointMotorControl2(robot_id, 7, p.POSITION_CONTROL, 0.04, force=100)
        p.setJointMotorControl2(robot_id, 8, p.POSITION_CONTROL, 0.04, force=100)
        p.stepSimulation()
        if step % 30 == 0:
            eef_pos = p.getLinkState(robot_id, eef_id)[0]
            tool_pos = p.getBasePositionAndOrientation(tid)[0]
            dist = np.linalg.norm(np.array(eef_pos) - np.array(tool_pos)) * 1000
            print(f"  Step {step:>3} | 末端: ({eef_pos[0]:.3f}, {eef_pos[1]:.3f}, {eef_pos[2]:.3f}) | 距离: {dist:.1f}mm")
        _record_frame(frames)

    print(f"\n⬇️ 阶段2：下降到 {target_grasp}")
    for step in range(200):
        ik_joints = p.calculateInverseKinematics(robot_id, eef_id, target_grasp, p.getQuaternionFromEuler(target_orn), maxNumIterations=200)[:6]
        for j, jid in enumerate(arm_joints):
            p.setJointMotorControl2(robot_id, jid, p.POSITION_CONTROL, ik_joints[j], force=150, maxVelocity=1.0)
        p.setJointMotorControl2(robot_id, 7, p.POSITION_CONTROL, 0.04, force=100)
        p.setJointMotorControl2(robot_id, 8, p.POSITION_CONTROL, 0.04, force=100)
        p.stepSimulation()
        if step % 20 == 0:
            eef_pos = p.getLinkState(robot_id, eef_id)[0]
            tool_pos = p.getBasePositionAndOrientation(tid)[0]
            dist = np.linalg.norm(np.array(eef_pos) - np.array(tool_pos)) * 1000
            print(f"  Step {step:>3} | 末端: ({eef_pos[0]:.3f}, {eef_pos[1]:.3f}, {eef_pos[2]:.3f}) | 距离: {dist:.1f}mm")
        _record_frame(frames)

    print(f"\n✋ 阶段3：闭合夹爪")
    for step in range(100):
        p.setJointMotorControl2(robot_id, 7, p.POSITION_CONTROL, 0.0, force=1000)
        p.setJointMotorControl2(robot_id, 8, p.POSITION_CONTROL, 0.0, force=1000)
        for j, jid in enumerate(arm_joints):
            p.setJointMotorControl2(robot_id, jid, p.POSITION_CONTROL, ik_joints[j], force=150, maxVelocity=1.0)
        p.stepSimulation()
        _record_frame(frames)

    c_pts = p.getContactPoints(tid, robot_id)
    print(f"  🔗 接触点数: {len(c_pts)}点 / {sum(x[9] for x in c_pts):.1f}N")

    print(f"\n⬆️ 阶段4：抬起")
    target_lift = [TOOL_XY[0], TOOL_XY[1], TOOL_TOP_Z + 0.15]
    z_before = p.getBasePositionAndOrientation(tid)[0][2]
    
    for step in range(200):
        ik_joints = p.calculateInverseKinematics(robot_id, eef_id, target_lift, p.getQuaternionFromEuler(target_orn), maxNumIterations=200)[:6]
        for j, jid in enumerate(arm_joints):
            p.setJointMotorControl2(robot_id, jid, p.POSITION_CONTROL, ik_joints[j], force=150, maxVelocity=1.5)
        p.setJointMotorControl2(robot_id, 7, p.POSITION_CONTROL, 0.0, force=1000)
        p.setJointMotorControl2(robot_id, 8, p.POSITION_CONTROL, 0.0, force=1000)
        p.stepSimulation()
        _record_frame(frames)

    z_after = p.getBasePositionAndOrientation(tid)[0][2]
    print(f"\n📊 最终抬升高度: {(z_after - z_before)*1000:+.1f} mm")

    out_path = os.path.join(OUT_DIR, 'v150_grasp.mp4')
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
