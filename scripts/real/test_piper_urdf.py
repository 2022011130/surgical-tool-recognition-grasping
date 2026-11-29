# -*- coding: utf-8 -*-
"""PyBullet 加载 piper.urdf，验证零位末端坐标 vs 手册 56.127/213.266 mm"""
import os, math, sys
import pybullet as p
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)

p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)

urdf_path = os.path.join(_ROOT, "urdf", "piper.urdf")
print(f"Loading: {urdf_path}")
arm = p.loadURDF(urdf_path, useFixedBase=True)

# 列出所有关节
n_joints = p.getNumJoints(arm)
joint_names = []
for j in range(n_joints):
    info = p.getJointInfo(arm, j)
    joint_names.append((j, info[1].decode(), info[2], info[8], info[9]))
    print(f"  joint {j}: {info[1].decode()} type={info[2]} lower={info[8]:.3f} upper={info[9]:.3f}")

# 零位：所有可变关节置 0
ee_link = n_joints - 1  # ee_link 通常是最后一个
for j, name, jtype, lo, hi in joint_names:
    if jtype != p.JOINT_FIXED:
        p.resetJointState(arm, j, 0.0)

p.stepSimulation()
ee_pos, ee_orn = p.getLinkState(arm, ee_link, computeForwardKinematics=True)[4:6]
ee_mm = [ee_pos[0]*1000, ee_pos[1]*1000, ee_pos[2]*1000]
print(f"\nPyBullet FK zero pos:  X={ee_mm[0]:.3f} Y={ee_mm[1]:.3f} Z={ee_mm[2]:.3f} mm")
print(f"Manual reference:      X=56.128          Y=0            Z=213.266 mm")
err = math.hypot(ee_mm[0]-56.128, ee_mm[1]-0, ee_mm[2]-213.266)
print(f"Error: {err:.4f} mm")

if err < 1.0:
    print("[OK] URDF verified in PyBullet!")
else:
    print(f"[WARN] Error too large ({err:.2f} mm) - check URDF origins")

p.disconnect()
sys.exit(0 if err < 1.0 else 1)
