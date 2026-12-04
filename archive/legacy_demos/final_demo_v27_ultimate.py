#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v27 终局：手动 IK 200 次迭代 + 深度图过滤 + 真实抓取
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, math
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140
from ultralytics import YOLO

TOOL_MESH_DIR = '/root/autodl-tmp/models/edinburgh_real_tools'
YOLO_PATH = '/root/autodl-tmp/sim_full_pipeline/runs/sim_tools/weights/best.pt'
OUT_DIR = '/root/autodl-tmp/final_demo_v27'
os.makedirs(OUT_DIR, exist_ok=True)

GRASP_ORN = [np.pi, np.pi/2, 0] 
FINGER_LEN = 0.201
TOOL_MASS = 0.2
LATERAL_FRICTION = 0.3
IMG_SIZE = 800
NEAR, FAR, FOV = 0.05, 5.0, 60

print("📦 加载 YOLO ...")
yolo = YOLO(YOLO_PATH)
print("✅ YOLO 加载完成")

class Camera:
    def __init__(self):
        self.proj = p.computeProjectionMatrixFOV(FOV, 1.0, NEAR, FAR)

    def update(self):
        self.view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[0.42, 0.5, 0.10], distance=1.05,
            yaw=45, pitch=-35, roll=0, upAxisIndex=2)

    def get_rgbd(self):
        _, _, rgb, depth, _ = p.getCameraImage(IMG_SIZE, IMG_SIZE, self.view, self.proj)
        rgb = np.array(rgb, dtype=np.uint8).reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3]
        depth = np.array(depth, dtype=np.float32).reshape(IMG_SIZE, IMG_SIZE)
        return rgb, depth

    def get_3d_by_pixel(self, u, v, depth_ndc):
        z_m = NEAR * FAR / (FAR - depth_ndc * (FAR - NEAR))
        ndc_x = 2.0 * u / IMG_SIZE - 1.0
        ndc_y = 1.0 - 2.0 * v / IMG_SIZE
        ndc_z = 2.0 * z_m / (FAR + NEAR) - (FAR - NEAR) / (FAR + NEAR)
        
        view_mat = np.array(self.view).reshape(4, 4).T
        proj_mat = np.array(self.proj).reshape(4, 4).T
        proj_inv = np.linalg.inv(proj_mat)
        view_inv = np.linalg.inv(view_mat)
        
        cam = proj_inv @ np.array([ndc_x, ndc_y, ndc_z, 1.0])
        cam = cam[:3] / cam[3]
        world = view_inv @ np.array([cam[0], cam[1], cam[2], 1.0])
        return world[:3]

p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.loadURDF("plane.urdf")
p.changeVisualShape(0, -1, rgbaColor=[0.92, 0.93, 0.95, 1])

tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02])
tv = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02], rgbaColor=[0.9, 0.85, 0.75, 1])
p.createMultiBody(0, tc, tv, [0.42, 0.5, 0.0])

robot = UR5Robotiq140((0, 0.5, 0), (0, 0, 0))
robot.load()
main_cam = Camera()

def safe_move_ee(pos, gripper=0.085, steps=15):
    """
    ⭐ 核心修复：
    1. 手动 200 次迭代
    2. 使用当前关节角作为种子
    3. 检查 IK 有效性
    """
    target_orn = p.getQuaternionFromEuler(GRASP_ORN)
    # 使用当前关节角作为种子，防止 IK 跳变
    current_joints = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
    
    joint_poses = p.calculateInverseKinematics(
        robot.id, robot.eef_id, pos, target_orn,
        robot.arm_lower_limits, robot.arm_upper_limits,
        robot.arm_joint_ranges, current_joints,
        maxNumIterations=200)  # ⭐ 200 次迭代
    
    # 检查 IK 返回的关节角度，如果严重不合理则跳过
    if not np.all(np.isfinite(joint_poses[:6])):
        print(f"  ⚠️ IK 解算失败（NaN），跳过此步")
        return
    
    # 设置电机并步进
    for i, jid in enumerate(robot.arm_controllable_joints):
        p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, joint_poses[i],
                                force=150, maxVelocity=3.15)
    # 夹爪控制
    open_angle = 0.715 - math.asin((gripper - 0.010) / 0.1143)
    p.setJointMotorControl2(robot.id, robot.mimic_parent_id, p.POSITION_CONTROL,
                            targetPosition=open_angle, force=1000, maxVelocity=2.0)
    
    for _ in range(steps):
        p.stepSimulation()

def run_task(text, target_mesh, target_color):
    print(f"\n{'='*60}\n🗣️ 指令: {text}\n{'='*60}")
    target_class = "scalpel" if "scalpel" in text.lower() else "clamp"

    for i, jid in enumerate(robot.arm_controllable_joints):
        p.resetJointState(robot.id, jid, robot.arm_rest_poses[i])
    for _ in range(100): p.stepSimulation()

    path = os.path.join(TOOL_MESH_DIR, target_mesh)
    tc = p.createCollisionShape(p.GEOM_MESH, fileName=path)
    tv = p.createVisualShape(p.GEOM_MESH, fileName=path, rgbaColor=target_color)
    tid = p.createMultiBody(TOOL_MASS, tc, tv, [0.45, 0.5, 0.15], p.getQuaternionFromEuler([np.pi/2, 0, 0]))
    for _ in range(1000): p.stepSimulation()

    aabb_min, aabb_max = p.getAABB(tid)
    tool_cx = (aabb_min[0] + aabb_max[0]) / 2
    tool_cy = (aabb_min[1] + aabb_max[1]) / 2
    tool_cz_top = aabb_max[2]
    tool_h = tool_cz_top - aabb_min[2]
    print(f"  真值中心: ({tool_cx:.3f}, {tool_cy:.3f})")

    main_cam.update()
    rgb, depth = main_cam.get_rgbd()
    results = yolo(rgb, conf=0.1, verbose=False)

    target_found = False
    gx, gy = 0, 0
    
    for r in results:
        if r.boxes is None: continue
        for b in r.boxes:
            cls_name = r.names[int(b.cls[0])]
            conf = float(b.conf[0])
            if target_class in cls_name.lower():
                x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().astype(int)
                # ⭐ 核心修复：过滤框内的深度，只取有效像素
                roi_depth = depth[y1:y2, x1:x2]
                valid_mask = (roi_depth > 0.001) & (roi_depth < 0.999)
                if valid_mask.sum() > 0:
                    # 计算有效像素的质心像素坐标
                    ys, xs = np.where(valid_mask)
                    cy_pix = y1 + int(ys.mean())
                    cx_pix = x1 + int(xs.mean())
                    
                    # 获取该像素的真实深度
                    depth_ndc = float(np.median(roi_depth[valid_mask]))
                    world = main_cam.get_3d_by_pixel(cx_pix, cy_pix, depth_ndc)
                    
                    gx, gy = world[0], world[1]
                    target_found = True
                    print(f"  🎯 匹配到 {cls_name} conf={conf:.2f}")
                    print(f"     定位 3D: ({gx:.3f}, {gy:.3f}) 误差: ({(gx-tool_cx)*1000:+.0f}mm, {(gy-tool_cy)*1000:+.0f}mm)")
                    break
        if target_found: break

    if not target_found:
        print(f"  ❌ 未找到目标")
        p.removeBody(tid)
        return

    # 抓取流程
    grasp_z = aabb_min[2] + tool_h * 0.6
    end_z = grasp_z + FINGER_LEN
    approach_z = end_z + 0.15

    print(f"  🦾 接近工具上方...")
    safe_move_ee([gx, gy, approach_z], 0.085, steps=15)

    print(f"  ⬇️ 垂直下降...")
    safe_move_ee([gx, gy, end_z], 0.085, steps=15)

    print(f"  ✋ 闭合夹爪...")
    safe_move_ee([gx, gy, end_z], 0.0, steps=15)

    c = p.getContactPoints(tid, robot.id)
    print(f"  🔗 接触点数: {len(c)}点 / {sum(x[9] for x in c):.1f}N")

    print(f"  ⬆️ 抬起...")
    z_before = p.getBasePositionAndOrientation(tid)[0][2]
    safe_move_ee([gx, gy, end_z + 0.15], 0.0, steps=15)
    z_after = p.getBasePositionAndOrientation(tid)[0][2]
    lifted = (z_after - z_before) * 1000
    
    print(f"  📊 抬升高度: {lifted:+.1f}mm")
    print(f"  {'✅ 成功' if lifted > 100 else '❌ 失败'}")
    p.removeBody(tid)

if __name__ == '__main__':
    run_task("Pick up the scalpel", "scalpel1.obj", [0.9, 0.2, 0.2, 1])
    run_task("Grab the clamp", "clamp1.obj", [0.2, 0.5, 0.9, 1])
    p.disconnect()
