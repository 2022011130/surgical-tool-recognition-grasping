#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v25 视觉终极修复：在 YOLO 框内利用深度图寻找真实三维表面点
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140
from ultralytics import YOLO

TOOL_MESH_DIR = '/root/autodl-tmp/models/edinburgh_real_tools'
YOLO_PATH = '/root/autodl-tmp/sim_full_pipeline/runs/sim_tools/weights/best.pt'
OUT_DIR = '/root/autodl-tmp/final_demo_v25'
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

    def get_3d_by_ray(self, u, v, tool_id):
        """获取射线并仅返回打到工具上的坐标"""
        view_mat = np.array(self.view).reshape(4, 4).T
        proj_mat = np.array(self.proj).reshape(4, 4).T
        view_inv = np.linalg.inv(view_mat)
        proj_inv = np.linalg.inv(proj_mat)
        cam_eye = -view_mat[:3, :3].T @ view_mat[:3, 3]

        ndc_x = 2.0 * u / IMG_SIZE - 1.0
        ndc_y = 1.0 - 2.0 * v / IMG_SIZE
        
        cam_pt = proj_inv @ np.array([ndc_x, ndc_y, -1.0, 1.0])
        cam_pt = cam_pt[:3] / cam_pt[3]
        world_pt = view_inv @ np.array([cam_pt[0], cam_pt[1], cam_pt[2], 1.0])
        world_pt = world_pt[:3]
        
        ray_dir = world_pt - cam_eye
        ray_to = cam_eye + ray_dir / np.linalg.norm(ray_dir) * 5.0
        
        res = p.rayTest(cam_eye, ray_to)[0]
        if res[0] == tool_id:
            return np.array(res[3])
        return None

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

def execute_vla_task(text_instruction, target_mesh, target_color):
    print(f"\n{'='*60}")
    print(f"🗣️ 接收文本指令: '{text_instruction}'")
    print(f"{'='*60}")
    
    target_class = "scalpel" if "scalpel" in text_instruction.lower() else "clamp"

    for i, jid in enumerate(robot.arm_controllable_joints):
        p.resetJointState(robot.id, jid, robot.arm_rest_poses[i])
    for _ in range(100): p.stepSimulation()

    path = os.path.join(TOOL_MESH_DIR, target_mesh)
    tc = p.createCollisionShape(p.GEOM_MESH, fileName=path)
    tv = p.createVisualShape(p.GEOM_MESH, fileName=path, rgbaColor=target_color)
    tid = p.createMultiBody(TOOL_MASS, tc, tv, [0.45, 0.5, 0.15], p.getQuaternionFromEuler([np.pi/2, 0, 0]))
    p.changeDynamics(tid, -1, lateralFriction=LATERAL_FRICTION, spinningFriction=0.05, rollingFriction=0.01)
    for _ in range(1000): p.stepSimulation()

    aabb_min, aabb_max = p.getAABB(tid)
    tool_cx = (aabb_min[0] + aabb_max[0]) / 2
    tool_cy = (aabb_min[1] + aabb_max[1]) / 2
    
    print(f"  [系统] 场景已加载，真值中心: ({tool_cx:.3f}, {tool_cy:.3f})")

    main_cam.update()
    rgb, depth = main_cam.get_rgbd()
    results = yolo(rgb, conf=0.1, verbose=False)
    
    print("  [视觉] YOLO 正在扫描画面...")
    target_found = False
    best_world = None
    
    for r in results:
        if r.boxes is None: continue
        for b in r.boxes:
            cls_name = r.names[int(b.cls[0])]
            conf = float(b.conf[0])
            x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().astype(int)
            
            print(f"    - 发现物体: {cls_name} (置信度 {conf:.2f})")
            
            if target_class in cls_name.lower():
                print(f"    ✅ 匹配成功！寻找框内最近点...")
                # ⭐ 终极绝杀：提取 YOLO 框内的深度图 ROI
                roi_depth = depth[y1:y2, x1:x2]
                
                # 深度越近，值越小（在 0-1 范围）
                if roi_depth.size > 0:
                    # 找到最近的那个像素的索引
                    min_idx = np.argmin(roi_depth)
                    roi_h, roi_w = roi_depth.shape
                    dy, dx = np.unravel_index(min_idx, (roi_h, roi_w))
                    
                    # 恢复回全图的像素坐标
                    cx = x1 + dx
                    cy = y1 + dy
                    
                    world = main_cam.get_3d_by_ray(cx, cy, tid)
                    if world is not None:
                        best_world = world
                        target_found = True
                        print(f"      🎯 提取到目标真实 3D 点: ({cx}, {cy})")
                        break
        if target_found: break

    if not target_found:
        print("  ❌ 识别失败：没有找到目标，或射线未命中工具。")
        p.removeBody(tid)
        return

    gx, gy = best_world[0], best_world[1]
    print(f"  🎯 [定位完成] 目标 3D 坐标: ({gx:.3f}, {gy:.3f})")
    print(f"     (定位误差: X={(gx-tool_cx)*1000:+.0f}mm, Y={(gy-tool_cy)*1000:+.0f}mm)")

    grasp_z = aabb_min[2] + (aabb_max[2] - aabb_min[2]) * 0.6
    end_z = grasp_z + FINGER_LEN
    approach_z = end_z + 0.15

    print("  🦾 [动作] 接近工具上方...")
    for _ in range(15):
        robot.move_ee([gx, gy, approach_z] + GRASP_ORN, 'end')
        robot.move_gripper(0.085)
        p.stepSimulation()

    print("  ⬇️ [动作] 垂直下降...")
    for _ in range(15):
        robot.move_ee([gx, gy, end_z] + GRASP_ORN, 'end')
        robot.move_gripper(0.085)
        p.stepSimulation()

    print("  ✋ [动作] 闭合夹爪...")
    for _ in range(15):
        robot.move_ee([gx, gy, end_z] + GRASP_ORN, 'end')
        robot.move_gripper(0.0)
        p.stepSimulation()

    c = p.getContactPoints(tid, robot.id)
    print(f"  🔗 [物理] 闭合接触: {len(c)}点 / {sum(x[9] for x in c):.1f}N")

    print("  ⬆️ [动作] 抬起...")
    z_before = p.getBasePositionAndOrientation(tid)[0][2]
    for _ in range(15):
        robot.move_ee([gx, gy, end_z + 0.15] + GRASP_ORN, 'end')
        robot.move_gripper(0.0)
        p.stepSimulation()
    z_after = p.getBasePositionAndOrientation(tid)[0][2]
    lifted = (z_after - z_before) * 1000
    
    print(f"  📊 [结果] 抬升高度: {lifted:+.1f}mm")
    print(f"  {'✅ 任务成功完成' if lifted > 100 else '❌ 任务失败'}")
    
    p.removeBody(tid)

if __name__ == '__main__':
    execute_vla_task("Pick up the red scalpel", "scalpel1.obj", [0.9, 0.2, 0.2, 1])
    execute_vla_task("Grab the blue clamp", "clamp1.obj", [0.2, 0.5, 0.9, 1])
    p.disconnect()
