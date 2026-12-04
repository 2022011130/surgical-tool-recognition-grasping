#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
真实测试：夹爪朝下（姿态 F=[π,π/2,π/2]）能不能抓住【立着的】工具

已知事实（来自 8 姿态实测）：
- 姿态 F: [π,π/2,π/2]  →  IK 完美 (err=0.000)，夹爪朝 -z（朝下）
- 夹爪两指从末端沿 -z 伸出约 20cm
- 两指水平开合，最大开口 0.17m

测试思路：
1. 工具【立着】放在桌上（不旋转）
2. 夹爪垂直下降到工具两侧（末端在工具正上方 0.25m，指尖刚好到工具顶部）
3. 闭合夹爪
4. 抬起

真实输出：
- 接触点数、接触力（真实 PyBullet 数据）
- 工具最终 z 变化（真实物理结果）
- 4 张渲染图
"""
import sys, os, numpy as np, pybullet as p, pybullet_data, cv2
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140

# ============================================================
# 初始化
# ============================================================
p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# 地面
plane = p.loadURDF("plane.urdf")
p.changeVisualShape(plane, -1, rgbaColor=[0.92, 0.93, 0.95, 1])

# 桌子（桌面顶 z=0.02）
table_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02])
table_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02],
                                rgbaColor=[0.90, 0.85, 0.75, 1.0])
p.createMultiBody(0, table_col, table_vis, [0.42, 0.5, 0.0])

# ============================================================
# 加载工具：这次【不旋转】，保持原始竖直姿态
# ============================================================
TOOL_MESH = '/root/autodl-tmp/models/edinburgh_real_tools/scalpel1.obj'

tool_col = p.createCollisionShape(p.GEOM_MESH, fileName=TOOL_MESH, meshScale=[1, 1, 1])
tool_vis = p.createVisualShape(p.GEOM_MESH, fileName=TOOL_MESH, meshScale=[1, 1, 1],
                               rgbaColor=[0.9, 0.2, 0.2, 1.0])

# 从空中落下，让它自然稳定在桌上
tool_id = p.createMultiBody(
    baseMass=0.2,
    baseCollisionShapeIndex=tool_col,
    baseVisualShapeIndex=tool_vis,
    basePosition=[0.45, 0.5, 0.20],
    baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),  # 竖直
)

# 真实物理参数
p.changeDynamics(tool_id, -1,
                 lateralFriction=0.3,
                 spinningFriction=0.05,
                 rollingFriction=0.01)

print("=" * 70)
print("📦 工具落下中（1500 步）...")
for _ in range(1500):
    p.stepSimulation()

tool_pos, tool_orn = p.getBasePositionAndOrientation(tool_id)
tool_euler = np.degrees(p.getEulerFromQuaternion(tool_orn))
aabb_min, aabb_max = p.getAABB(tool_id)

print(f"\n工具稳定位置: {[f'{v:.4f}' for v in tool_pos]}")
print(f"工具姿态欧拉: {[f'{v:.2f}°' for v in tool_euler]}")
print(f"AABB min: {[f'{v:.4f}' for v in aabb_min]}")
print(f"AABB max: {[f'{v:.4f}' for v in aabb_max]}")
print(f"AABB 尺寸: ({aabb_max[0]-aabb_min[0]:.4f}, "
      f"{aabb_max[1]-aabb_min[1]:.4f}, {aabb_max[2]-aabb_min[2]:.4f})")

# ============================================================
# 机器人
# ============================================================
print("\n🤖 加载 UR5 + Robotiq 140 ...")
robot = UR5Robotiq140((0, 0.5, 0), (0, 0, 0))
robot.load()

# 用 arm_rest_poses 作为初始姿态
for i, jid in enumerate(robot.arm_controllable_joints):
    p.resetJointState(robot.id, jid, robot.arm_rest_poses[i])
for _ in range(200):
    p.stepSimulation()

ee0 = p.getLinkState(robot.id, robot.eef_id)[0]
print(f"初始末端: {[f'{v:.3f}' for v in ee0]}")

# ============================================================
# 相机
# ============================================================
CAM_TARGET = [0.42, 0.5, 0.10]
CAM_DIST = 1.1
CAM_YAW = 45
CAM_PITCH = -35
view = p.computeViewMatrixFromYawPitchRoll(
    cameraTargetPosition=CAM_TARGET, distance=CAM_DIST,
    yaw=CAM_YAW, pitch=CAM_PITCH, roll=0, upAxisIndex=2)
proj = p.computeProjectionMatrixFOV(60, 1.0, 0.05, 5.0)

def render(tag):
    _, _, rgb, _, _ = p.getCameraImage(800, 800, view, proj)
    fn = f'/root/autodl-tmp/vert_{tag}.png'
    cv2.imwrite(fn, cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR))
    print(f"  📷 {fn}")

# ============================================================
# 抓取姿态：F = [π, π/2, π/2]  ← 实测 IK 完美
# ============================================================
GRASP_ORN = [np.pi, np.pi/2, np.pi/2]

# 工具中心
cx = (aabb_min[0] + aabb_max[0]) / 2
cy = (aabb_min[1] + aabb_max[1]) / 2
cz_top = aabb_max[2]
print(f"\n工具中心 xy: ({cx:.4f}, {cy:.4f})")
print(f"工具顶部 z: {cz_top:.4f}")

# 末端目标位置：
# - 夹爪从末端伸出约 0.20m（实测 -z 方向 0.201m）
# - 想让指尖到工具顶部上方 0.02m
# - 那末端应该在工具顶部上方 0.20+0.02 = 0.22m 处
FINGER_LEN = 0.20  # 从末端到指尖的真实距离（来自实测 0.201）
descend_z = cz_top + 0.02 + FINGER_LEN   # 末端位置（工具顶部上方）
approach_z = descend_z + 0.15             # 接近起点再高 15cm

print(f"\n目标末端 z:")
print(f"  接近点: {approach_z:.4f} (工具上方 {(approach_z - cz_top)*100:.0f}cm)")
print(f"  下压点: {descend_z:.4f} (夹爪尖端到工具顶部 {(descend_z - FINGER_LEN - cz_top)*100:.1f}cm)")

# ============================================================
# 阶段 1：接近（从侧上方到工具正上方）
# ============================================================
print("\n[阶段1] 接近工具正上方")
start_pos = list(ee0)
target_pos = [cx, cy, approach_z]
STEPS = 120
for i in range(STEPS):
    t = i / STEPS
    # 平滑插值
    pos = [start_pos[j] + (target_pos[j] - start_pos[j]) * t for j in range(3)]
    for _ in range(3):
        robot.move_ee(pos + GRASP_ORN, 'end')
        robot.move_gripper(0.085)  # 夹爪张开
        p.stepSimulation()
    if i % 20 == 0:
        print(f"  t={t:.2f} 末端={[f'{v:.3f}' for v in pos]}")

# 检查末端是否真的到了
ee_now = p.getLinkState(robot.id, robot.eef_id)[0]
err1 = np.linalg.norm(np.array(ee_now) - np.array(target_pos))
print(f"  接近后末端误差: {err1*1000:.1f}mm")
render("1_approach")

# ============================================================
# 阶段 2：垂直下降
# ============================================================
print("\n[阶段2] 垂直下降")
for i in range(80):
    t = i / 80
    pos = [cx, cy, approach_z + (descend_z - approach_z) * t]
    for _ in range(3):
        robot.move_ee(pos + GRASP_ORN, 'end')
        robot.move_gripper(0.085)
        p.stepSimulation()

ee_now = p.getLinkState(robot.id, robot.eef_id)[0]
err2 = np.linalg.norm(np.array(ee_now) - np.array([cx, cy, descend_z]))
print(f"  下降后末端误差: {err2*1000:.1f}mm")

# 打印此刻两个 finger pad 的位置
pad_l = p.getLinkState(robot.id, 12)[0]
pad_r = p.getLinkState(robot.id, 17)[0]
print(f"  link12 (左 pad): {[f'{v:.4f}' for v in pad_l]}")
print(f"  link17 (右 pad): {[f'{v:.4f}' for v in pad_r]}")
print(f"  两 pad 间距: {np.linalg.norm(np.array(pad_l)-np.array(pad_r))*1000:.1f}mm")
render("2_descend")

# ============================================================
# 阶段 3：闭合夹爪
# ============================================================
print("\n[阶段3] 闭合夹爪")
for i in range(80):
    t = i / 80
    g = 0.085 * (1 - t)
    for _ in range(5):
        robot.move_ee([cx, cy, descend_z] + GRASP_ORN, 'end')
        robot.move_gripper(g)
        p.stepSimulation()

contacts = p.getContactPoints(tool_id, robot.id)
print(f"  接触点数: {len(contacts)}")
if contacts:
    forces = [c[9] for c in contacts]
    print(f"  接触力: max={max(forces):.3f}N, sum={sum(forces):.3f}N")
    # 打印每个接触点的位置
    for i, c in enumerate(contacts[:5]):
        print(f"    contact {i}: link={c[3]} pos={[f'{v:.4f}' for v in c[5]]} F={c[9]:.3f}")
render("3_closed")

# ============================================================
# 阶段 4：抬起
# ============================================================
print("\n[阶段4] 抬起")
tool_z_before = p.getBasePositionAndOrientation(tool_id)[0][2]
lift_z = descend_z + 0.20
for i in range(100):
    t = i / 100
    pos = [cx, cy, descend_z + (lift_z - descend_z) * t]
    for _ in range(3):
        robot.move_ee(pos + GRASP_ORN, 'end')
        robot.move_gripper(0.0)  # 保持闭合
        p.stepSimulation()

tool_z_after = p.getBasePositionAndOrientation(tool_id)[0][2]
print(f"  工具 z 前: {tool_z_before:.4f}")
print(f"  工具 z 后: {tool_z_after:.4f}")
print(f"  真实抬升: {(tool_z_after - tool_z_before)*1000:.1f} mm")

# 最终接触
contacts_final = p.getContactPoints(tool_id, robot.id)
print(f"  抬起后接触点数: {len(contacts_final)}")
render("4_lifted")

# ============================================================
# 结果汇总
# ============================================================
print("\n" + "=" * 70)
print("📊 真实结果")
print("=" * 70)
print(f"  工具初始 z:  {aabb_min[2]:.4f}")
print(f"  闭合后接触:  {len(contacts)} 点")
print(f"  抬起后接触:  {len(contacts_final)} 点")
print(f"  工具实际抬升: {(tool_z_after - tool_z_before)*1000:.1f} mm")
print()
if len(contacts_final) > 0 and (tool_z_after - tool_z_before) > 0.01:
    print("  ✅ 抓取成功！工具被抬起 > 10mm")
elif len(contacts_final) > 0:
    print("  ⚠️ 抓到了但没抬起（打滑，真实物理现象）")
elif len(contacts) > 0:
    print("  ⚠️ 闭合时有接触但抬起后脱离")
else:
    print("  ❌ 没有接触，抓取失败")

print("\n  图片: /root/autodl-tmp/vert_1_approach.png")
print("        /root/autodl-tmp/vert_2_descend.png")
print("        /root/autodl-tmp/vert_3_closed.png")
print("        /root/autodl-tmp/vert_4_lifted.png")

p.disconnect()
