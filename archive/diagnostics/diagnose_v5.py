#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v5 诊断：为什么 ROI 内没有检测？

流程：
1. 建立和 v5 完全一样的环境（工具平躺）
2. 渲染一张图
3. 用真值 3D → 投影 → 像素，算工具在图像中的真实位置
4. YOLO 检测 → 打印所有框
5. 每个框反投影 → 打印 3D 坐标
6. 对比：真值像素 vs YOLO 框像素
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140
from ultralytics import YOLO

TOOL_MESH_DIR = '/root/autodl-tmp/models/edinburgh_real_tools'
YOLO_PATH = '/root/autodl-tmp/sim_full_pipeline/runs/sim_tools/weights/best.pt'

GRASP_ORN = [np.pi, np.pi/2, np.pi/2]
IMG_SIZE = 800
NEAR_PLANE = 0.05
FAR_PLANE = 5.0
FOV = 60
CAM_TARGET = [0.42, 0.5, 0.10]
CAM_DIST = 1.05
CAM_YAW = 45
CAM_PITCH = -35
CAM_ROLL = 0

TOOL_MASS = 0.2
LATERAL_FRICTION = 0.3

print("📦 加载 YOLO ...")
yolo = YOLO(YOLO_PATH)
print("✅ YOLO 加载完成")

# ============================================================
# 建环境
# ============================================================
p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.loadURDF("plane.urdf")
p.changeVisualShape(0, -1, rgbaColor=[0.92, 0.93, 0.95, 1])

# 桌子
tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02])
tv = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02],
                         rgbaColor=[0.9, 0.85, 0.75, 1])
p.createMultiBody(0, tc, tv, [0.42, 0.5, 0.0])

# 机器人
robot = UR5Robotiq140((0, 0.5, 0), (0, 0, 0))
robot.load()
for i, jid in enumerate(robot.arm_controllable_joints):
    p.resetJointState(robot.id, jid, robot.arm_rest_poses[i])
for _ in range(200):
    p.stepSimulation()

# 工具平躺
path = os.path.join(TOOL_MESH_DIR, 'scalpel1.obj')
tc = p.createCollisionShape(p.GEOM_MESH, fileName=path)
tv = p.createVisualShape(p.GEOM_MESH, fileName=path,
                         rgbaColor=[0.9, 0.2, 0.2, 1])
tid = p.createMultiBody(
    TOOL_MASS, tc, tv,
    basePosition=[0.45, 0.5, 0.15],
    baseOrientation=p.getQuaternionFromEuler([np.pi/2, 0, 0]))
p.changeDynamics(tid, -1, lateralFriction=LATERAL_FRICTION)
for _ in range(2000):
    p.stepSimulation()

aabb_min, aabb_max = p.getAABB(tid)
tool_cx = (aabb_min[0] + aabb_max[0]) / 2
tool_cy = (aabb_min[1] + aabb_max[1]) / 2
tool_cz = (aabb_min[2] + aabb_max[2]) / 2
print(f"\n工具真值中心: ({tool_cx:.4f}, {tool_cy:.4f}, {tool_cz:.4f})")
print(f"工具真值 AABB: min={[f'{v:.4f}' for v in aabb_min]}")
print(f"              max={[f'{v:.4f}' for v in aabb_max]}")

# ============================================================
# 相机
# ============================================================
view = p.computeViewMatrixFromYawPitchRoll(
    cameraTargetPosition=CAM_TARGET, distance=CAM_DIST,
    yaw=CAM_YAW, pitch=CAM_PITCH, roll=CAM_ROLL, upAxisIndex=2)
proj = p.computeProjectionMatrixFOV(FOV, 1.0, NEAR_PLANE, FAR_PLANE)
view_np = np.array(view, dtype=np.float64).reshape(4, 4)
proj_np = np.array(proj, dtype=np.float64).reshape(4, 4)

# 渲染
_, _, rgb_raw, depth_raw, _ = p.getCameraImage(
    IMG_SIZE, IMG_SIZE, view, proj)
rgb = np.array(rgb_raw, dtype=np.uint8).reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3]
depth = np.array(depth_raw, dtype=np.float32).reshape(IMG_SIZE, IMG_SIZE)
z_m = NEAR_PLANE * FAR_PLANE / (FAR_PLANE - depth * (FAR_PLANE - NEAR_PLANE))

cv2.imwrite('/root/autodl-tmp/diag_scene.png',
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
print(f"\n[图] /root/autodl-tmp/diag_scene.png")

# ============================================================
# 真值 3D → 投影 → 像素（验证投影矩阵对不对）
# ============================================================
def project_world_to_pixel(world_xyz):
    """世界 3D → 像素 (u, v)。用标准 OpenGL 投影。"""
    w = np.array([world_xyz[0], world_xyz[1], world_xyz[2], 1.0])
    # view 矩阵
    cam = view_np @ w
    # proj 矩阵
    ndc = proj_np @ cam
    # 齐次归一
    if abs(ndc[3]) < 1e-9:
        return None
    ndc = ndc / ndc[3]
    # NDC → 像素
    u = (ndc[0] + 1.0) * 0.5 * IMG_SIZE
    v = (1.0 - ndc[1]) * 0.5 * IMG_SIZE
    return u, v, ndc[3]

print("\n" + "=" * 70)
print("真值 3D → 投影 → 像素")
print("=" * 70)
print(f"工具 AABB 8 个角点的像素位置：")
for dx in [aabb_min[0], aabb_max[0]]:
    for dy in [aabb_min[1], aabb_max[1]]:
        for dz in [aabb_min[2], aabb_max[2]]:
            r = project_world_to_pixel([dx, dy, dz])
            if r:
                u, v, cam_z = r
                print(f"  ({dx:+.3f},{dy:+.3f},{dz:+.3f}) → pixel ({u:.0f},{v:.0f}) "
                      f"cam_z={cam_z:.3f}")

# ============================================================
# 反投影：像素 + 深度 → 世界 3D（标准 OpenGL unproject）
# ============================================================
def unproject(u, v, z_meters):
    """标准 OpenGL unproject"""
    ndc_x = 2.0 * u / IMG_SIZE - 1.0
    ndc_y = 1.0 - 2.0 * v / IMG_SIZE
    ndc_z = 2.0 * z_meters / (FAR_PLANE + NEAR_PLANE) - \
            (FAR_PLANE - NEAR_PLANE) / (FAR_PLANE + NEAR_PLANE)
    ndc = np.array([ndc_x, ndc_y, ndc_z, 1.0])
    proj_inv = np.linalg.inv(proj_np)
    cam = proj_inv @ ndc
    cam = cam[:3] / cam[3]
    cam_h = np.array([cam[0], cam[1], cam[2], 1.0])
    view_inv = np.linalg.inv(view_np)
    world = view_inv @ cam_h
    return world[:3]

# 测试：反投影工具的像素位置（用真值投影出的像素），看能否还原
print("\n" + "=" * 70)
print("像素 + 深度 → 反投影 → 世界 3D（自检）")
print("=" * 70)

# 用真值中心投影得到像素
r = project_world_to_pixel([tool_cx, tool_cy, tool_cz])
if r:
    u_true, v_true, cam_z_true = r
    print(f"工具真值中心 ({tool_cx:.3f},{tool_cy:.3f},{tool_cz:.3f})")
    print(f"  → 投影像素: ({u_true:.0f}, {v_true:.0f}), 相机z={cam_z_true:.3f}")

    # 读该像素的深度
    ix, iy = int(u_true), int(v_true)
    if 0 <= ix < IMG_SIZE and 0 <= iy < IMG_SIZE:
        depth_z = float(z_m[iy, ix])
        print(f"  → 深度图读数: {depth_z:.4f} m")

        # 用深度反投影
        world_back = unproject(u_true, v_true, depth_z)
        print(f"  → 反投影回: ({world_back[0]:.4f}, {world_back[1]:.4f}, {world_back[2]:.4f})")
        err = np.linalg.norm(world_back - np.array([tool_cx, tool_cy, tool_cz]))
        print(f"  → 误差: {err*1000:.1f} mm")

# ============================================================
# YOLO 检测
# ============================================================
print("\n" + "=" * 70)
print("YOLO 检测结果")
print("=" * 70)
results = yolo(rgb, conf=0.25, verbose=False)
print(f"检测到 {len(results[0].boxes) if results and results[0].boxes is not None else 0} 个框")
for r in results:
    if r.boxes is None:
        continue
    for i, b in enumerate(r.boxes):
        cls = int(b.cls[0])
        conf = float(b.conf[0])
        name = r.names[cls]
        x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().tolist()
        cx_pix = (x1 + x2) / 2
        cy_pix = (y1 + y2) / 2
        ix, iy = int(np.clip(cx_pix, 0, IMG_SIZE - 1)), int(np.clip(cy_pix, 0, IMG_SIZE - 1))
        depth_z = float(z_m[iy, ix])
        world = unproject(cx_pix, cy_pix, depth_z)
        print(f"\n  [{i}] {name} conf={conf:.2f}")
        print(f"      bbox: ({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f})")
        print(f"      中心像素: ({cx_pix:.0f}, {cy_pix:.0f})")
        print(f"      深度: {depth_z:.4f} m")
        print(f"      反投影 3D: ({world[0]:.4f}, {world[1]:.4f}, {world[2]:.4f})")
        dxy = np.sqrt((world[0]-tool_cx)**2 + (world[1]-tool_cy)**2)
        print(f"      与真值中心 dxy: {dxy*1000:.1f} mm")

        # 与真值投影像素对比
        if r:
            print(f"      真值中心像素: ({u_true:.0f}, {v_true:.0f})")
            err_pix = np.sqrt((cx_pix-u_true)**2 + (cy_pix-v_true)**2)
            print(f"      像素差: {err_pix:.1f} px")

p.disconnect()
print("\n✅ 诊断完成")
