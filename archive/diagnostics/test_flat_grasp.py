#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
真实测试：工具【平躺】时，夹爪朝下（姿态 F）能否抓取

已知约束：
- 姿态 F = [π,π/2,π/2]，IK 完美，夹爪朝 -z（朝下）
- 工具平躺：绕 x 轴旋转 90°，长轴沿 y 方向
- 夹爪从工具上方垂直下来，夹住工具的"顶面"

测试：沿工具长度方向扫描 5 个抓取位置
输出：每个位置的真实接触点数、力、抬升
"""
import sys, os, numpy as np, pybullet as p, pybullet_data, cv2
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140

TOOL_DIR = '/root/autodl-tmp/models/edinburgh_real_tools'
GRASP_ORN = [np.pi, np.pi/2, np.pi/2]   # 姿态 F
FINGER_LEN = 0.201

TOOLS = [
    ('scalpel', 'scalpel1.obj'),
    ('clamp',   'clamp1.obj'),
]

def run_trial(tool_name, mesh_file, ratio, label):
    """
    tool_name: 'scalpel' or 'clamp'
    ratio: 沿工具长度方向的抓取位置 (0=一端, 1=另一端)
    """
    p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.8)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.loadURDF("plane.urdf")

    # 桌子
    tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02])
    tv = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02],
                             rgbaColor=[0.9, 0.85, 0.75, 1])
    p.createMultiBody(0, tc, tv, [0.42, 0.5, 0.0])

    # 工具平躺（绕 x 轴 90°）
    path = os.path.join(TOOL_DIR, mesh_file)
    tc = p.createCollisionShape(p.GEOM_MESH, fileName=path)
    tv = p.createVisualShape(p.GEOM_MESH, fileName=path,
                             rgbaColor=[0.9, 0.2, 0.2, 1])
    tid = p.createMultiBody(
        0.2, tc, tv,
        basePosition=[0.42, 0.5, 0.15],
        baseOrientation=p.getQuaternionFromEuler([np.pi/2, 0, 0])
    )
    p.changeDynamics(tid, -1, lateralFriction=0.3,
                     spinningFriction=0.05, rollingFriction=0.01)
    for _ in range(2000):
        p.stepSimulation()

    pos, orn = p.getBasePositionAndOrientation(tid)
    aabb_min, aabb_max = p.getAABB(tid)
    size = [aabb_max[i] - aabb_min[i] for i in range(3)]

    print(f"\n  [{tool_name} @ {label}]")
    print(f"    稳定位置: {[f'{v:.4f}' for v in pos]}")
    print(f"    AABB min: {[f'{v:.4f}' for v in aabb_min]}")
    print(f"    AABB max: {[f'{v:.4f}' for v in aabb_max]}")
    print(f"    尺寸(x,y,z): ({size[0]:.4f}, {size[1]:.4f}, {size[2]:.4f})")

    # 沿长度方向（这里应该是 y 轴）
    # 抓取位置沿 y 从 aabb_min[1] 到 aabb_max[1]
    length_axis = 1 if size[1] > size[0] else 0
    length = size[length_axis]
    length_min = aabb_min[length_axis]

    # 抓取点
    grasp_along = length_min + length * ratio
    if length_axis == 1:
        cx = (aabb_min[0] + aabb_max[0]) / 2
        cy = grasp_along
    else:
        cx = grasp_along
        cy = (aabb_min[1] + aabb_max[1]) / 2

    # 抓取高度：工具顶面
    cz_top = aabb_max[2]
    # 夹爪从上方下来，指尖正好到工具顶面
    end_z = cz_top + FINGER_LEN
    approach_z = end_z + 0.15

    print(f"    长度方向: {'y' if length_axis==1 else 'x'}, 长度={length:.3f}")
    print(f"    抓取点: x={cx:.3f}, y={cy:.3f}, 工具顶 z={cz_top:.3f}")

    # 机器人
    robot = UR5Robotiq140((0, 0.5, 0), (0, 0, 0))
    robot.load()
    for i, jid in enumerate(robot.arm_controllable_joints):
        p.resetJointState(robot.id, jid, robot.arm_rest_poses[i])
    for _ in range(200):
        p.stepSimulation()

    # 接近
    start = list(p.getLinkState(robot.id, robot.eef_id)[0])
    for i in range(120):
        t = i / 120
        pos = [start[j] + ([cx, cy, approach_z][j] - start[j]) * t for j in range(3)]
        for _ in range(3):
            robot.move_ee(pos + GRASP_ORN, 'end')
            robot.move_gripper(0.085)
            p.stepSimulation()

    ee_now = p.getLinkState(robot.id, robot.eef_id)[0]
    err1 = np.linalg.norm(np.array(ee_now) - np.array([cx, cy, approach_z]))

    # 下降
    for i in range(80):
        t = i / 80
        pos = [cx, cy, approach_z + (end_z - approach_z) * t]
        for _ in range(3):
            robot.move_ee(pos + GRASP_ORN, 'end')
            robot.move_gripper(0.085)
            p.stepSimulation()

    ee_now = p.getLinkState(robot.id, robot.eef_id)[0]
    err2 = np.linalg.norm(np.array(ee_now) - np.array([cx, cy, end_z]))
    print(f"    IK 误差: 接近={err1*1000:.1f}mm, 下降={err2*1000:.1f}mm")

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
    print(f"    闭合后: {n_c} 点 / Fmax={f_max:.1f}N")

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
    print(f"    抬起后: {contacts_after} 点, 抬升={lift:+.1f}mm")

    # 渲染
    view = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=[0.42, 0.5, 0.08], distance=0.9,
        yaw=45, pitch=-40, roll=0, upAxisIndex=2)
    proj = p.computeProjectionMatrixFOV(60, 1.0, 0.05, 5.0)
    _, _, rgb, _, _ = p.getCameraImage(800, 800, view, proj)
    cv2.imwrite(f'/root/autodl-tmp/flat_{tool_name}_{label}.png',
                cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR))

    p.disconnect()
    return {
        'tool': tool_name, 'label': label, 'ratio': ratio,
        'grasp_xy': (cx, cy), 'grasp_z': cz_top,
        'ik_err_mm': err2 * 1000,
        'n_contacts': n_c, 'f_max': f_max,
        'contacts_after': contacts_after, 'lift_mm': lift
    }


if __name__ == '__main__':
    print("=" * 90)
    print("平躺工具抓取测试")
    print("=" * 90)

    ratios = [(0.2, 'end1'), (0.4, 'near_end1'),
              (0.5, 'middle'), (0.6, 'near_end2'), (0.8, 'end2')]

    all_results = []
    for tool_name, mesh in TOOLS:
        for ratio, label in ratios:
            try:
                r = run_trial(tool_name, mesh, ratio, label)
                all_results.append(r)
            except Exception as e:
                print(f"  ❌ {tool_name} @ {label}: {e}")
                import traceback
                traceback.print_exc()

    # 汇总
    print("\n" + "=" * 90)
    print("汇总")
    print("=" * 90)
    print(f"{'工具':10s} {'位置':10s} {'接触':5s} {'Fmax':8s} {'抬起后':5s} {'抬升mm':10s} {'IK误差':8s}")
    print("-" * 90)
    for r in all_results:
        print(f"{r['tool']:10s} {r['label']:10s} "
              f"{r['n_contacts']:5d} {r['f_max']:7.1f}N "
              f"{r['contacts_after']:5d} {r['lift_mm']:+9.1f} "
              f"{r['ik_err_mm']:7.1f}mm")

    # 最佳
    if all_results:
        best = max(all_results, key=lambda r: r['lift_mm'])
        print(f"\n最佳: {best['tool']} @ {best['label']} "
              f"(抬升 {best['lift_mm']:+.1f}mm, 接触 {best['contacts_after']}点)")

    print(f"\n图片: /root/autodl-tmp/flat_*.png")
