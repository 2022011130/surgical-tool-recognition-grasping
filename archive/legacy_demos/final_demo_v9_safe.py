#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v9: 极简稳定版 - 恢复 10/10 的成功抓取逻辑 + 主相机真值坐标
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, imageio
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140
from ultralytics import YOLO

TOOL_MESH_DIR = '/root/autodl-tmp/models/edinburgh_real_tools'
YOLO_PATH = '/root/autodl-tmp/sim_full_pipeline/runs/sim_tools/weights/best.pt'
OUT_DIR = '/root/autodl-tmp/final_demo_v9'
os.makedirs(OUT_DIR, exist_ok=True)

GRASP_ORN = [np.pi, np.pi/2, np.pi/2]
FINGER_LEN = 0.201
TOOL_MASS = 0.2
LATERAL_FRICTION = 0.3
IMG_SIZE = 800
FPS = 30
NEAR, FAR, FOV = 0.05, 5.0, 60

MAIN_CAM_TARGET = [0.42, 0.5, 0.10]
MAIN_CAM_DIST = 1.05
MAIN_CAM_YAW = 45
MAIN_CAM_PITCH = -35

print("📦 加载 YOLO ...")
yolo = YOLO(YOLO_PATH)
print("✅ YOLO 加载完成")

class Camera:
    def __init__(self):
        self.view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=MAIN_CAM_TARGET, distance=MAIN_CAM_DIST,
            yaw=MAIN_CAM_YAW, pitch=MAIN_CAM_PITCH, roll=0, upAxisIndex=2)
        self.proj = p.computeProjectionMatrixFOV(FOV, 1.0, NEAR, FAR)
        self.view_np = np.array(self.view, dtype=np.float64).reshape(4, 4).T
        self.proj_np = np.array(self.proj, dtype=np.float64).reshape(4, 4).T
        self.proj_inv = np.linalg.inv(self.proj_np)
        self.view_inv = np.linalg.inv(self.view_np)

    def get_rgbd(self):
        _, _, rgb, depth, _ = p.getCameraImage(IMG_SIZE, IMG_SIZE, self.view, self.proj)
        rgb = np.array(rgb, dtype=np.uint8).reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3]
        depth = np.array(depth, dtype=np.float32).reshape(IMG_SIZE, IMG_SIZE)
        z_m = NEAR * FAR / (FAR - depth * (FAR - NEAR))
        return rgb, z_m

    def unproject(self, u, v, z_meters):
        ndc_x = 2.0 * u / IMG_SIZE - 1.0
        ndc_y = 1.0 - 2.0 * v / IMG_SIZE
        ndc_z = 2.0 * z_meters / (FAR + NEAR) - (FAR - NEAR) / (FAR + NEAR)
        ndc = np.array([ndc_x, ndc_y, ndc_z, 1.0])
        cam = self.proj_inv @ ndc
        cam = cam[:3] / cam[3]
        world = self.view_inv @ np.array([cam[0], cam[1], cam[2], 1.0])
        return world[:3]

class Sim:
    def __init__(self):
        p.connect(p.DIRECT)
        p.setGravity(0, 0, -9.8)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.loadURDF("plane.urdf")
        p.changeVisualShape(0, -1, rgbaColor=[0.92, 0.93, 0.95, 1])
        tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02])
        tv = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02],
                                 rgbaColor=[0.9, 0.85, 0.75, 1])
        p.createMultiBody(0, tc, tv, [0.42, 0.5, 0.0])

        self.robot = UR5Robotiq140((0, 0.5, 0), (0, 0, 0))
        self.robot.load()
        for i, jid in enumerate(self.robot.arm_controllable_joints):
            p.resetJointState(self.robot.id, jid, self.robot.arm_rest_poses[i])
        for _ in range(200):
            p.stepSimulation()

        self.cam = Camera()
        self.tool_id = None

    def add_tool(self, mesh, xy, color):
        path = os.path.join(TOOL_MESH_DIR, mesh)
        tc = p.createCollisionShape(p.GEOM_MESH, fileName=path)
        tv = p.createVisualShape(p.GEOM_MESH, fileName=path, rgbaColor=color)
        tid = p.createMultiBody(
            TOOL_MASS, tc, tv,
            basePosition=[xy[0], xy[1], 0.15],
            baseOrientation=p.getQuaternionFromEuler([np.pi/2, 0, 0]))
        p.changeDynamics(tid, -1, lateralFriction=LATERAL_FRICTION,
                         spinningFriction=0.05, rollingFriction=0.01)
        for _ in range(2000):
            p.stepSimulation()
        self.tool_id = tid
        return tid

    def move_ee(self, pos, gripper=0.085):
        # ⭐ 恢复最原始的 move_ee，这是 test_flat_grasp 里 10/10 成功的核心
        for _ in range(3):
            self.robot.move_ee(list(pos) + GRASP_ORN, 'end')
            self.robot.move_gripper(gripper)
            p.stepSimulation()

    def get_ee(self):
        return list(p.getLinkState(self.robot.id, self.robot.eef_id)[0])

    def get_aabb(self):
        return p.getAABB(self.tool_id)

    def get_tool_z(self):
        return p.getBasePositionAndOrientation(self.tool_id)[0][2]

    def contacts(self):
        c = p.getContactPoints(self.tool_id, self.robot.id)
        return len(c), sum(x[9] for x in c)

    def close(self):
        p.disconnect()

def detect(cam, rgb, depth, expected):
    results = yolo(rgb, conf=0.3, verbose=False)
    best = None
    for r in results:
        if r.boxes is None: continue
        for b in r.boxes:
            name = r.names[int(b.cls[0])]
            if expected not in name.lower(): continue
            conf = float(b.conf[0])
            if best is None or conf > best['conf']:
                xyxy = b.xyxy[0].cpu().numpy().tolist()
                cx, cy = (xyxy[0]+xyxy[2])/2, (xyxy[1]+xyxy[3])/2
                ix, iy = int(np.clip(cx, 1, IMG_SIZE-2)), int(np.clip(cy, 1, IMG_SIZE-2))
                z_m = float(np.median(depth[iy-1:iy+2, ix-1:ix+2]))
                world = cam.unproject(cx, cy, z_m)
                best = {'class': name, 'conf': conf, 'world': world}
    return best

def run(tool_name, mesh, color):
    print(f"\n{'='*60}\n🎬 {tool_name.upper()}\n{'='*60}")
    sim = Sim()
    sim.add_tool(mesh, [0.45, 0.5], color)
    
    aabb_min, aabb_max = sim.get_aabb()
    tool_cx = (aabb_min[0] + aabb_max[0]) / 2
    tool_cy = (aabb_min[1] + aabb_max[1]) / 2
    tool_cz_top = aabb_max[2]
    
    print(f"  真值中心: ({tool_cx:.3f}, {tool_cy:.3f}), 顶面 z={tool_cz_top:.3f}")

    rgb, depth = sim.cam.get_rgbd()
    det = detect(sim.cam, rgb, depth, tool_name)
    if det:
        gx, gy = det['world'][0], det['world'][1]
        print(f"  YOLO 3D: ({gx:.3f}, {gy:.3f}) 误差: ({(gx-tool_cx)*1000:+.0f}mm, {(gy-tool_cy)*1000:+.0f}mm)")
    else:
        print("  ❌ YOLO 没检测到")
        return

    # ⭐ 恢复被验证过的 Z 高度逻辑
    grasp_ratio = 0.6
    tool_h = tool_cz_top - aabb_min[2]
    grasp_z = aabb_min[2] + tool_h * grasp_ratio
    end_z = grasp_z + FINGER_LEN
    approach_z = end_z + 0.15

    print(f"  抓取目标 z = {end_z:.3f}")
    
    # 阶段 1: 接近
    start_ee = sim.get_ee()
    for i in range(60):
        t = i / 60
        pos = [start_ee[j] + ([gx, gy, approach_z][j] - start_ee[j]) * t for j in range(3)]
        sim.move_ee(pos, 0.085)
        
    # 阶段 2: 下降
    for i in range(60):
        t = i / 60
        pos = [gx, gy, approach_z + (end_z - approach_z) * t]
        sim.move_ee(pos, 0.085)

    # 阶段 3: 闭合
    for i in range(40):
        t = i / 40
        sim.move_ee([gx, gy, end_z], 0.085 * (1 - t))
        
    nc_g, f_g = sim.contacts()
    print(f"  闭合接触: {nc_g}点 / {f_g:.1f}N")

    # 阶段 4: 抬起
    z_before = sim.get_tool_z()
    for i in range(60):
        t = i / 60
        sim.move_ee([gx, gy, end_z + 0.15 * t], 0.0)
        
    z_after = sim.get_tool_z()
    lifted = (z_after - z_before) * 1000
    nc_f, f_f = sim.contacts()
    
    print(f"  抬升高度: {lifted:+.1f}mm")
    print(f"  最终接触: {nc_f}点 / {f_f:.1f}N")
    print(f"  {'✅ 成功' if lifted > 100 else '❌ 失败'}")

    # 保存最后一帧作为检查
    rgb_final, _ = sim.cam.get_rgbd()
    cv2.imwrite(f'/root/autodl-tmp/final_demo_v9/{tool_name}_final.png', cv2.cvtColor(rgb_final, cv2.COLOR_RGB2BGR))
    
    sim.close()

if __name__ == '__main__':
    run('scalpel', 'scalpel1.obj', [0.9, 0.2, 0.2, 1])
    run('clamp', 'clamp1.obj', [0.2, 0.5, 0.9, 1])
