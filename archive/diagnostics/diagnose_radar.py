#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
终极排查：画射线、打物理、输出可视化图
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140
from ultralytics import YOLO

OUT_DIR = '/root/autodl-tmp/diagnose_out'
os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE = 800
NEAR, FAR, FOV = 0.05, 5.0, 60
TOOL_MESH_DIR = '/root/autodl-tmp/models/edinburgh_real_tools'
YOLO_PATH = '/root/autodl-tmp/sim_full_pipeline/runs/sim_tools/weights/best.pt'

print("📦 加载 YOLO ...")
yolo = YOLO(YOLO_PATH)

p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.loadURDF("plane.urdf")

# 建桌子
tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02])
tv = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02], rgbaColor=[0.9, 0.85, 0.75, 1])
table_id = p.createMultiBody(0, tc, tv, [0.42, 0.5, 0.0])

# 加载工具
path = os.path.join(TOOL_MESH_DIR, 'scalpel1.obj')
tc_tool = p.createCollisionShape(p.GEOM_MESH, fileName=path)
tv_tool = p.createVisualShape(p.GEOM_MESH, fileName=path, rgbaColor=[0.9, 0.2, 0.2, 1])
tool_id = p.createMultiBody(0.2, tc_tool, tv_tool, [0.45, 0.5, 0.15], p.getQuaternionFromEuler([np.pi/2, 0, 0]))
for _ in range(1000): p.stepSimulation()

aabb_min, aabb_max = p.getAABB(tool_id)
print(f"✅ 工具真实 AABB: {aabb_min} -> {aabb_max}")

# 建相机
view = p.computeViewMatrixFromYawPitchRoll(
    cameraTargetPosition=[0.42, 0.5, 0.10], distance=1.05,
    yaw=45, pitch=-35, roll=0, upAxisIndex=2)
proj = p.computeProjectionMatrixFOV(FOV, 1.0, NEAR, FAR)

# 渲染
_, _, rgb, _, _ = p.getCameraImage(IMG_SIZE, IMG_SIZE, view, proj)
img = np.array(rgb, dtype=np.uint8).reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3]
img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

# YOLO 检测
results = yolo(img, conf=0.25, verbose=False)
detected = False

for r in results:
    if r.boxes is None: continue
    for b in r.boxes:
        name = r.names[int(b.cls[0])]
        conf = float(b.conf[0])
        x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().tolist()
        cx, cy = (x1+x2)/2, (y1+y2)/2
        
        print(f"\n🔍 YOLO 发现: {name} conf={conf:.2f}")
        print(f"   框中心像素: ({cx:.0f}, {cy:.0f})")
        
        # 画 YOLO 框
        cv2.rectangle(img_bgr, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
        cv2.putText(img_bgr, f"{name} {conf:.2f}", (int(x1), int(y1)-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.circle(img_bgr, (int(cx), int(cy)), 10, (0, 0, 255), -1)
        cv2.putText(img_bgr, "Center", (int(cx)+15, int(cy)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # ⭐ 手动射线计算
        ndc_x = 2.0 * cx / IMG_SIZE - 1.0
        ndc_y = 1.0 - 2.0 * cy / IMG_SIZE
        
        view_mat = np.array(view).reshape(4, 4).T
        proj_mat = np.array(proj).reshape(4, 4).T
        view_inv = np.linalg.inv(view_mat)
        proj_inv = np.linalg.inv(proj_mat)
        
        cam_pt = proj_inv @ np.array([ndc_x, ndc_y, -1.0, 1.0])
        cam_pt = cam_pt[:3] / cam_pt[3]
        world_pt = view_inv @ np.array([cam_pt[0], cam_pt[1], cam_pt[2], 1.0])
        world_pt = world_pt[:3]
        cam_eye = -view_mat[:3, :3].T @ view_mat[:3, 3]
        
        ray_dir = world_pt - cam_eye
        ray_to = cam_eye + ray_dir / np.linalg.norm(ray_dir) * 5.0
        
        print(f"   射线起点(Camera): ({cam_eye[0]:.3f}, {cam_eye[1]:.3f}, {cam_eye[2]:.3f})")
        print(f"   射线终点(World) : ({ray_to[0]:.3f}, {ray_to[1]:.3f}, {ray_to[2]:.3f})")
        
        # 物理射线
        res = p.rayTest(cam_eye, ray_to)[0]
        hit_id, link_idx, frac, hit_pos = res[0], res[1], res[2], res[3]
        
        hit_name = "Miss (打中空气)"
        if hit_id == tool_id: hit_name = "TOOL (工具)"
        elif hit_id == table_id: hit_name = "TABLE (桌子)"
        elif hit_id == 0: hit_name = "PLANE (地面)"
        elif hit_id >= 0: hit_name = f"OBJ_{hit_id}"
        
        print(f"   🎯 物理射线命中: {hit_name}")
        print(f"   命中世界坐标: ({hit_pos[0]:.3f}, {hit_pos[1]:.3f}, {hit_pos[2]:.3f})")
        
        # 在图上画出打中的 3D 点的 2D 投影
        if hit_id >= 0:
            # 将命中点投影回像素
            w_hit = np.array([hit_pos[0], hit_pos[1], hit_pos[2], 1.0])
            cam_hit = view_mat @ w_hit
            ndc_hit = proj_mat @ cam_hit
            ndc_hit = ndc_hit / ndc_hit[3]
            u_hit = (ndc_hit[0] + 1) * 0.5 * IMG_SIZE
            v_hit = (1 - ndc_hit[1]) * 0.5 * IMG_SIZE
            cv2.circle(img_bgr, (int(u_hit), int(v_hit)), 8, (0, 255, 255), -1)
            cv2.putText(img_bgr, hit_name, (int(u_hit)+10, int(v_hit)+20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
        detected = True

if not detected:
    print("❌ YOLO 完全没有检测到任何东西！")

cv2.imwrite(f'{OUT_DIR}/diagnose_radar.png', img_bgr)
print(f"\n✅ 诊断图已保存到: {OUT_DIR}/diagnose_radar.png")
p.disconnect()
