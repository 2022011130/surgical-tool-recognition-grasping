#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v22 最终防漏网版：9 点射线容错 + 完美姿态抓取
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140
from ultralytics import YOLO

TOOL_MESH_DIR = '/root/autodl-tmp/models/edinburgh_real_tools'
YOLO_PATH = '/root/autodl-tmp/sim_full_pipeline/runs/sim_tools/weights/best.pt'
OUT_DIR = '/root/autodl-tmp/final_demo_v22'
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
    def __init__(self, fixed=True):
        self.fixed = fixed
        self.proj = p.computeProjectionMatrixFOV(FOV, 1.0, NEAR, FAR)

    def update(self, robot=None):
        if self.fixed:
            self.view = p.computeViewMatrixFromYawPitchRoll(
                cameraTargetPosition=[0.42, 0.5, 0.10], distance=1.05,
                yaw=45, pitch=-35, roll=0, upAxisIndex=2)
        elif robot is not None:
            eef_pos = p.getLinkState(robot.id, robot.eef_id)[0]
            target_pos = [0.45, 0.5, 0.02]
            self.view = p.computeViewMatrix(eef_pos, target_pos, [0, 1, 0])

    def get_rgb(self):
        _, _, rgb, _, _ = p.getCameraImage(IMG_SIZE, IMG_SIZE, self.view, self.proj)
        return np.array(rgb, dtype=np.uint8).reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3]

    def get_3d_by_ray(self, u, v, tool_id):
        """⭐ 9 点容错射线：防打穿桌面"""
        offsets = [(0,0), (5,0), (-5,0), (0,5), (0,-5), (5,5), (-5,-5), (5,-5), (-5,5)]
        
        view_mat = np.array(self.view).reshape(4, 4).T
        proj_mat = np.array(self.proj).reshape(4, 4).T
        view_inv = np.linalg.inv(view_mat)
        proj_inv = np.linalg.inv(proj_mat)
        cam_eye = -view_mat[:3, :3].T @ view_mat[:3, 3]

        for du, dv in offsets:
            cu, cv = u + du, v + dv
            ndc_x = 2.0 * cu / IMG_SIZE - 1.0
            ndc_y = 1.0 - 2.0 * cv / IMG_SIZE
            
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
plane = p.loadURDF("plane.urdf")
p.changeVisualShape(plane, -1, rgbaColor=[0.92, 0.93, 0.95, 1])
tc_table = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02])
tv_table = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02], rgbaColor=[0.9, 0.85, 0.75, 1])
table_id = p.createMultiBody(0, tc_table, tv_table, [0.42, 0.5, 0.0])

robot = UR5Robotiq140((0, 0.5, 0), (0, 0, 0))
robot.load()
main_cam = Camera(fixed=True)


def run(tool_name, mesh, color):
    print(f"\n{'='*60}\n🎬 {tool_name.upper()}\n{'='*60}")
    
    for i, jid in enumerate(robot.arm_controllable_joints):
        p.resetJointState(robot.id, jid, robot.arm_rest_poses[i])
    for _ in range(100): p.stepSimulation()

    path = os.path.join(TOOL_MESH_DIR, mesh)
    tc = p.createCollisionShape(p.GEOM_MESH, fileName=path)
    tv = p.createVisualShape(p.GEOM_MESH, fileName=path, rgbaColor=color)
    tid = p.createMultiBody(TOOL_MASS, tc, tv, [0.45, 0.5, 0.15], p.getQuaternionFromEuler([np.pi/2, 0, 0]))
    p.changeDynamics(tid, -1, lateralFriction=LATERAL_FRICTION, spinningFriction=0.05, rollingFriction=0.01)
    for _ in range(1000): p.stepSimulation()

    aabb_min, aabb_max = p.getAABB(tid)
    tool_cx = (aabb_min[0] + aabb_max[0]) / 2
    tool_cy = (aabb_min[1] + aabb_max[1]) / 2
    tool_cz_top = aabb_max[2]
    tool_h = tool_cz_top - aabb_min[2]
    
    print(f"  真值中心: ({tool_cx:.3f}, {tool_cy:.3f}), 顶面 z={tool_cz_top:.3f}")

    main_cam.update()
    rgb = main_cam.get_rgb()
    results = yolo(rgb, conf=0.3, verbose=False)
    
    best = None
    for r in results:
        if r.boxes is None: continue
        for b in r.boxes:
            name = r.names[int(b.cls[0])]
            if tool_name not in name.lower(): continue
            conf = float(b.conf[0])
            if best is None or conf > best['conf']:
                x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().tolist()
                cx, cy = (x1+x2)/2, (y1+y2)/2
                world = main_cam.get_3d_by_ray(cx, cy, tid)
                if world is not None:
                    best = {'class': name, 'conf': conf, 'world': world}
    
    if best:
        gx, gy = best['world'][0], best['world'][1]
        print(f"  主相机 3D: ({gx:.3f}, {gy:.3f}) 误差: ({(gx-tool_cx)*1000:+.0f}mm, {(gy-tool_cy)*1000:+.0f}mm)")
    else:
        print("  ❌ 主相机没检测到（或射线没打中工具）")
        p.removeBody(tid)
        return

    grasp_z = aabb_min[2] + tool_h * 0.6
    end_z = grasp_z + FINGER_LEN
    approach_z = end_z + 0.15

    print("  🦾 接近工具上方")
    for _ in range(10):
        robot.move_ee([gx, gy, approach_z] + GRASP_ORN, 'end')
        robot.move_gripper(0.085)
        p.stepSimulation()

    print("  ⬇️ 垂直下降")
    for _ in range(10):
        robot.move_ee([gx, gy, end_z] + GRASP_ORN, 'end')
        robot.move_gripper(0.085)
        p.stepSimulation()

    print("  ✋ 闭合夹爪")
    for _ in range(10):
        robot.move_ee([gx, gy, end_z] + GRASP_ORN, 'end')
        robot.move_gripper(0.0)
        p.stepSimulation()

    c = p.getContactPoints(tid, robot.id)
    nc_g, f_g = len(c), sum(x[9] for x in c)
    print(f"  闭合接触: {nc_g}点 / {f_g:.1f}N")

    print("  ⬆️ 抬起")
    z_before = p.getBasePositionAndOrientation(tid)[0][2]
    for _ in range(10):
        robot.move_ee([gx, gy, end_z + 0.15] + GRASP_ORN, 'end')
        robot.move_gripper(0.0)
        p.stepSimulation()
    z_after = p.getBasePositionAndOrientation(tid)[0][2]
    lifted = (z_after - z_before) * 1000
    
    print(f"  抬升高度: {lifted:+.1f}mm")
    print(f"  {'✅ 成功' if lifted > 100 else '❌ 失败'}")
    
    p.removeBody(tid)

if __name__ == '__main__':
    run('scalpel', 'scalpel1.obj', [0.9, 0.2, 0.2, 1])
    run('clamp', 'clamp1.obj', [0.2, 0.5, 0.9, 1])
    p.disconnect()
