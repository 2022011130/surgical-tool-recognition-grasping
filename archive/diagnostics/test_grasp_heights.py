#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试：在不同高度抓取，找出最容易成功的位置
"""
import sys, numpy as np, pybullet as p, pybullet_data, cv2
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140

TOOL_MESH = '/root/autodl-tmp/models/edinburgh_real_tools/scalpel1.obj'
GRASP_ORN = [np.pi, np.pi/2, np.pi/2]  # 姿态 F（IK 完美）
FINGER_LEN = 0.20

def run_trial(grasp_z_ratio, label):
    """grasp_z_ratio: 0=工具底, 1=工具顶"""
    p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.8)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.loadURDF("plane.urdf")

    # 桌子
    tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02])
    tv = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02],
                             rgbaColor=[0.9, 0.85, 0.75, 1])
    p.createMultiBody(0, tc, tv, [0.42, 0.5, 0.0])

    # 工具（竖直）
    tc = p.createCollisionShape(p.GEOM_MESH, fileName=TOOL_MESH)
    tv = p.createVisualShape(p.GEOM_MESH, fileName=TOOL_MESH,
                             rgbaColor=[0.9, 0.2, 0.2, 1])
    tid = p.createMultiBody(0.2, tc, tv, [0.45, 0.5, 0.2],
                            p.getQuaternionFromEuler([0, 0, 0]))
    p.changeDynamics(tid, -1, lateralFriction=0.3,
                     spinningFriction=0.05, rollingFriction=0.01)
    for _ in range(1500):
        p.stepSimulation()

    aabb_min, aabb_max = p.getAABB(tid)
    tool_h = aabb_max[2] - aabb_min[2]
    grasp_z = aabb_min[2] + tool_h * grasp_z_ratio  # 绝对 z

    # 机器人
    robot = UR5Robotiq140((0, 0.5, 0), (0, 0, 0))
    robot.load()
    for i, jid in enumerate(robot.arm_controllable_joints):
        p.resetJointState(robot.id, jid, robot.arm_rest_poses[i])
    for _ in range(200):
        p.stepSimulation()

    cx = (aabb_min[0] + aabb_max[0]) / 2
    cy = (aabb_min[1] + aabb_max[1]) / 2
    end_z = grasp_z + FINGER_LEN  # 末端高度（指尖落在 grasp_z）

    # 接近
    start = list(p.getLinkState(robot.id, robot.eef_id)[0])
    for i in range(120):
        t = i / 120
        pos = [start[j] + ([cx, cy, end_z + 0.15][j] - start[j]) * t for j in range(3)]
        for _ in range(3):
            robot.move_ee(pos + GRASP_ORN, 'end')
            robot.move_gripper(0.085)
            p.stepSimulation()

    # 下降
    for i in range(80):
        t = i / 80
        pos = [cx, cy, (end_z + 0.15) + (end_z - (end_z + 0.15)) * t]
        for _ in range(3):
            robot.move_ee(pos + GRASP_ORN, 'end')
            robot.move_gripper(0.085)
            p.stepSimulation()

    # 闭合
    for i in range(80):
        t = i / 80
        g = 0.085 * (1 - t)
        for _ in range(5):
            robot.move_ee([cx, cy, end_z] + GRASP_ORN, 'end')
            robot.move_gripper(g)
            p.stepSimulation()

    contacts = p.getContactPoints(tid, robot.id)
    n_c = len(contacts)
    f_max = max([c[9] for c in contacts], default=0)

    # 抬起
    z_before = p.getBasePositionAndOrientation(tid)[0][2]
    for i in range(80):
        t = i / 80
        pos = [cx, cy, end_z + 0.15 * t]
        for _ in range(3):
            robot.move_ee(pos + GRASP_ORN, 'end')
            robot.move_gripper(0.0)
            p.stepSimulation()
    z_after = p.getBasePositionAndOrientation(tid)[0][2]

    contacts_after = len(p.getContactPoints(tid, robot.id))
    lift = (z_after - z_before) * 1000

    # 渲染
    view = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=[0.42, 0.5, 0.12], distance=1.1,
        yaw=45, pitch=-30, roll=0, upAxisIndex=2)
    proj = p.computeProjectionMatrixFOV(60, 1.0, 0.05, 5.0)
    _, _, rgb, _, _ = p.getCameraImage(800, 800, view, proj)
    cv2.imwrite(f'/root/autodl-tmp/grasp_{label}.png',
                cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR))

    p.disconnect()
    return {
        'label': label, 'ratio': grasp_z_ratio, 'z': grasp_z,
        'contact': n_c, 'force': f_max,
        'contact_after': contacts_after, 'lift_mm': lift
    }

print("=" * 90)
print("扫描抓取高度：顶部 / 中部 / 底部")
print("=" * 90)

results = []
for ratio, label in [(0.9, 'top'), (0.6, 'upper_mid'),
                     (0.5, 'mid'), (0.4, 'lower_mid'), (0.2, 'bottom')]:
    r = run_trial(ratio, label)
    results.append(r)
    print(f"  {label:10s} (z比={ratio}, 实际z={r['z']:.3f}): "
          f"接触={r['contact']}点 Fmax={r['force']:.1f}N | "
          f"抬起后={r['contact_after']}点 | 抬升={r['lift_mm']:+.1f}mm")

print("\n" + "=" * 90)
print("汇总")
print("=" * 90)
best = max(results, key=lambda r: r['lift_mm'])
print(f"  最佳位置: {best['label']} (z={best['z']:.3f})")
print(f"  抬升: {best['lift_mm']:+.1f} mm")
print(f"  接触: {best['contact']} 点 / {best['force']:.1f}N")
print()
print("  图片: /root/autodl-tmp/grasp_top.png")
print("        /root/autodl-tmp/grasp_upper_mid.png")
print("        /root/autodl-tmp/grasp_mid.png")
print("        /root/autodl-tmp/grasp_lower_mid.png")
print("        /root/autodl-tmp/grasp_bottom.png")
