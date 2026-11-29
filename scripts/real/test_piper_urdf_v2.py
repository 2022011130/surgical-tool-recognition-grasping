# -*- coding: utf-8 -*-
"""验证 URDF v2 (无 theta_offset) 的 FK + Piper6DoF 正确的 offset 换算"""
import os, math, sys
import pybullet as p
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)

p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)

urdf = os.path.join(_ROOT, "urdf", "piper.urdf")
arm = p.loadURDF(urdf, [0, 0, 0], p.getQuaternionFromEuler([0, 0, 0]),
                 useFixedBase=True)

print(f"Loaded joints: {p.getNumJoints(arm)}")
for j in range(p.getNumJoints(arm)):
    info = p.getJointInfo(arm, j)
    print(f"  joint {j}: {info[1].decode()} link={info[12].decode()} lim=[{info[8]:.3f},{info[9]:.3f}]")

# Modified DH theta_offset (手册). θ_i = offset_i + physical_angle_i
DH_OFFSETS = [0.0, -172.22*math.pi/180, -102.78*math.pi/180, 0.0, 0.0, 0.0]
# Physical zero: 所有物理关节角 = 0°
# Modified DH θ_i = offset_i + physical_angle_i = offset_i
# URDF v2 joint position = θ_i（origin 不含 offset）
urdf_q_zero_phys = list(DH_OFFSETS)
print(f"物理零位 → Modified DH θ → URDF q = {[round(math.degrees(q),2) for q in urdf_q_zero_phys]} deg")

# 设置 URDF joint positions
for j in range(6):
    p.resetJointState(arm, j, urdf_q_zero_phys[j])

ee = p.getLinkState(arm, 6, computeForwardKinematics=True)[4]  # ee_link
print(f"FK (phys zero → URDF q) = ({ee[0]*1000:.3f}, {ee[1]*1000:.3f}, {ee[2]*1000:.3f}) mm")
print(f"Manual ref               = (56.128, 0, 213.266) mm")
print(f"Error: {math.hypot(ee[0]*1000-56.128, ee[2]*1000-213.266):.4f} mm")

# 验证 IK 能不能解出：先把 target = FK zero，看 IK 能不能找到 urdf_q_zero_phys
print("\n--- IK solve test (target = FK result) ---")
target_pos = [ee[0], ee[1], ee[2]]
target_orn = p.getQuaternionFromEuler([0, math.pi/2, 0])
seed = [urdf_q_zero_phys[i] for i in range(6)]
q_ik = p.calculateInverseKinematics(
    arm, 6, target_pos, target_orn,
    lowerLimits=[-3.1416]*6, upperLimits=[3.1416]*6,
    jointRanges=[6.2832]*6, restPoses=seed, maxNumIterations=300)[:6]
err = [q_ik[i] - urdf_q_zero_phys[i] for i in range(6)]
print(f"IK result: {[round(math.degrees(q),2) for q in q_ik]} deg")
print(f"Expected:  {[round(math.degrees(q),2) for q in urdf_q_zero_phys]} deg")
print(f"Diff:      {[round(math.degrees(e),2) for e in err]} deg")

# 物理角度校验：IK 解 → 物理角度
phys_q = [q_ik[i] + DH_OFFSETS[i] for i in range(6)]
print(f"Physical angles: {[round(math.degrees(q),2) for q in phys_q]} deg (should all be ~0)")

p.disconnect()
