#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""自动判断每个姿态下 Robotiq 140 夹爪的指向 + IK 是否成功"""
import sys, numpy as np, pybullet as p
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140

p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)

POSES = [
    ('A [π,0,0]',      [np.pi, 0, 0]),
    ('B [0,0,0]',      [0, 0, 0]),
    ('C [π/2,0,0]',    [np.pi/2, 0, 0]),
    ('D [π,π/2,0]',    [np.pi, np.pi/2, 0]),
    ('E [π,0,π/2]',    [np.pi, 0, np.pi/2]),
    ('F [π,π/2,π/2]',  [np.pi, np.pi/2, np.pi/2]),
    ('G [-π/2,0,0]',   [-np.pi/2, 0, 0]),
    ('H [0,π,0]',      [0, np.pi, 0]),
]

TARGET = [0.45, 0.5, 0.3]

print("=" * 100)
print(f"{'姿态':14s} | {'末端实际位置 (err)':32s} | {'指尖中点-末端 delta':38s} | 主方向")
print("=" * 100)

for label, orn in POSES:
    robot = UR5Robotiq140((0, 0.5, 0), (0, 0, 0))
    robot.load()
    for i, jid in enumerate(robot.arm_controllable_joints):
        p.resetJointState(robot.id, jid, robot.arm_rest_poses[i])
    for _ in range(100):
        p.stepSimulation()

    action = TARGET + orn
    for _ in range(400):
        robot.move_ee(action, 'end')
        p.stepSimulation()

    ee = np.array(p.getLinkState(robot.id, 7)[0])
    pad_l = np.array(p.getLinkState(robot.id, 12)[0])
    pad_r = np.array(p.getLinkState(robot.id, 17)[0])
    pad_mid = (pad_l + pad_r) / 2
    delta = pad_mid - ee

    err = np.linalg.norm(ee - np.array(TARGET))
    axes = ['x', 'y', 'z']
    mi = int(np.argmax(np.abs(delta)))
    main = f"{'+' if delta[mi]>0 else '-'}{axes[mi]}"
    dist = np.linalg.norm(delta)

    print(f"{label:14s} | "
          f"({ee[0]:+.3f},{ee[1]:+.3f},{ee[2]:+.3f}) err={err:.3f} | "
          f"({delta[0]:+.3f},{delta[1]:+.3f},{delta[2]:+.3f}) | "
          f"{main}  |d|={dist:.3f}")

    p.removeBody(robot.id)

p.disconnect()
print("\n判断标准:")
print("  - err < 0.02   → IK 成功，末端到达目标点")
print("  - err > 0.05   → IK 失败，这个姿态不可达")
print("  - 主方向 +x    → 夹爪水平朝前（我们要的方向）")
print("  - 主方向 -z    → 夹爪朝下（当前用的，抓不到）")
