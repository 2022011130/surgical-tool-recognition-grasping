import os, sys, numpy as np, pybullet as p, pybullet_data, cv2
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from ultralytics import YOLO

yolo = YOLO('/root/autodl-tmp/sim_full_pipeline/runs/sim_tools/weights/best.pt')

p.connect(p.DIRECT)
p.setGravity(0,0,-9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.loadURDF("plane.urdf")

# 桌子
tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.4,0.4,0.02])
tv = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.4,0.4,0.02], rgbaColor=[0.9,0.85,0.75,1])
p.createMultiBody(0, tc, tv, [0.42, 0.5, 0.0])

# 工具
path = '/root/autodl-tmp/models/edinburgh_real_tools/scalpel1.obj'
tc_tool = p.createCollisionShape(p.GEOM_MESH, fileName=path)
tv_tool = p.createVisualShape(p.GEOM_MESH, fileName=path, rgbaColor=[0.9, 0.2, 0.2, 1])
tid = p.createMultiBody(0.2, tc_tool, tv_tool, [0.45, 0.5, 0.15], p.getQuaternionFromEuler([np.pi/2, 0, 0]))
for _ in range(1000): p.stepSimulation()

# 相机
IMG=800; NEAR=0.05; FAR=5.0; FOV=60
view = p.computeViewMatrixFromYawPitchRoll(
    cameraTargetPosition=[0.42,0.5,0.10], distance=1.05,
    yaw=45, pitch=-35, roll=0, upAxisIndex=2)
proj = p.computeProjectionMatrixFOV(FOV, 1.0, NEAR, FAR)

_, _, rgb, depth, _ = p.getCameraImage(IMG, IMG, view, proj)
img = np.array(rgb, dtype=np.uint8).reshape(IMG,IMG,4)[:,:,:3]
depth = np.array(depth, dtype=np.float32).reshape(IMG,IMG)

# YOLO 找框
results = yolo(img, conf=0.1, verbose=False)
for r in results:
    if r.boxes is None: continue
    for b in r.boxes:
        cls_name = r.names[int(b.cls[0])]
        if "scalpel" in cls_name.lower():
            x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().astype(int)
            cx, cy = (x1+x2)//2, (y1+y2)//2
            
            # 获取框中心深度的原始值
            depth_val = depth[cy, cx]
            
            print("\n" + "="*50)
            print(f"【深度校验】YOLO 框中心像素: ({cx}, {cy})")
            print(f"  PyBullet 原始深度值: {depth_val:.6f}")
            print(f"  真值坐标: (0.451, 0.455, 0.033)")
            
            # 强制用射线获取真实 3D 坐标，来对比
            ndc_x = 2.0 * cx / IMG - 1.0
            ndc_y = 1.0 - 2.0 * cy / IMG
            view_mat = np.array(view).reshape(4, 4).T
            proj_mat = np.array(proj).reshape(4, 4).T
            view_inv = np.linalg.inv(view_mat)
            proj_inv = np.linalg.inv(proj_mat)
            cam_eye = -view_mat[:3, :3].T @ view_mat[:3, 3]
            
            cam_pt = proj_inv @ np.array([ndc_x, ndc_y, -1.0, 1.0])
            cam_pt = cam_pt[:3] / cam_pt[3]
            world_pt = view_inv @ np.array([cam_pt[0], cam_pt[1], cam_pt[2], 1.0])
            world_pt = world_pt[:3]
            ray_dir = world_pt - cam_eye
            ray_to = cam_eye + ray_dir / np.linalg.norm(ray_dir) * 5.0
            
            res = p.rayTest(cam_eye, ray_to)[0]
            hit_pos = res[3]
            print(f"  物理射线打中的 3D 坐标: ({hit_pos[0]:.3f}, {hit_pos[1]:.3f}, {hit_pos[2]:.3f})")
            print(f"  相机 Eye 位置: ({cam_eye[0]:.3f}, {cam_eye[1]:.3f}, {cam_eye[2]:.3f})")
            
            # 计算相机 Eye 到命中点的真实距离
            real_dist = np.linalg.norm(np.array(hit_pos) - cam_eye)
            print(f"  Eye 到命中点的绝对距离: {real_dist:.4f} 米")
            print("="*50)
            
p.disconnect()
