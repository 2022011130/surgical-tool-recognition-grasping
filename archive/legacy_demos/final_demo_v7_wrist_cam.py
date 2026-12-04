#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v7 终版: 主相机 + 腕部相机 双相机闭环抓取
修复：手动构建 OpenGL View 矩阵，避开 PyBullet computeViewMatrix 的坑
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, imageio
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140
from ultralytics import YOLO

TOOL_MESH_DIR = '/root/autodl-tmp/models/edinburgh_real_tools'
YOLO_PATH = '/root/autodl-tmp/sim_full_pipeline/runs/sim_tools/weights/best.pt'
OUT_DIR = '/root/autodl-tmp/final_demo_v7'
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
    def __init__(self, fixed=False, target=None, dist=None, yaw=None, pitch=None):
        self.fixed = fixed
        self.target = target
        self.dist = dist
        self.yaw = yaw
        self.pitch = pitch
        
        self.proj = p.computeProjectionMatrixFOV(FOV, 1.0, NEAR, FAR)
        self.proj_np = np.array(self.proj, dtype=np.float64).reshape(4, 4).T
        self.proj_inv = np.linalg.inv(self.proj_np)

    def update(self, robot=None):
        """更新相机位姿，生成 PyBullet 用的 view 和 我们自己算的 view_np"""
        if self.fixed:
            self.view = p.computeViewMatrixFromYawPitchRoll(
                cameraTargetPosition=self.target, distance=self.dist,
                yaw=self.yaw, pitch=self.pitch, roll=0, upAxisIndex=2)
            self.view_np = np.array(self.view, dtype=np.float64).reshape(4, 4).T
        elif robot is not None:
            # 获取末端位姿
            eef_pos = p.getLinkState(robot.id, robot.eef_id)[0]
            eef_orn = p.getLinkState(robot.id, robot.eef_id)[1]
            eef_mat = np.array(p.getMatrixFromQuaternion(eef_orn)).reshape(3, 3)
            
            # 假设 -z 是朝前，y 是朝上
            forward = -eef_mat[:, 2]
            up = eef_mat[:, 1] 
            target_pos = [eef_pos[i] + forward[i] * 0.1 for i in range(3)]
            
            # 1. 生成给 PyBullet 渲染用的 view
            self.view = p.computeViewMatrix(
                cameraEyePosition=eef_pos,
                cameraTargetPosition=target_pos,
                cameraUpVector=up)
            
            # 2. 我们手动构建绝对正确的 OpenGL View 矩阵！
            # 公式: R = [s, u, -f]^T, T = -R * eye
            f = forward / np.linalg.norm(forward)
            s = np.cross(f, up) / np.linalg.norm(np.cross(f, up))
            u = np.cross(s, f)
            
            R = np.array([s, u, -f])
            T = -R @ np.array(eef_pos)
            
            self.view_np = np.eye(4)
            self.view_np[:3, :3] = R
            self.view_np[:3, 3] = T
            
        self.view_inv = np.linalg.inv(self.view_np)

    def get_rgbd(self):
        _, _, rgb, depth, _ = p.getCameraImage(
            IMG_SIZE, IMG_SIZE, self.view, self.proj)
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

        self.main_cam = Camera(fixed=True, target=MAIN_CAM_TARGET,
                               dist=MAIN_CAM_DIST, yaw=MAIN_CAM_YAW,
                               pitch=MAIN_CAM_PITCH)
        self.wrist_cam = Camera(fixed=False)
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

    def step(self, n=1):
        for _ in range(n):
            p.stepSimulation()

    def move_ee(self, pos, gripper=0.085):
        for _ in range(2):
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


def detect_and_project(cam, rgb, depth_m, expected):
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
                z_m = float(np.median(depth_m[iy-1:iy+2, ix-1:ix+2]))
                world = cam.unproject(cx, cy, z_m)
                best = {'class': name, 'conf': conf, 'bbox': xyxy,
                        'world': world, 'pixel': (cx, cy)}
    return best


def run(tool_name, mesh, color):
    print(f"\n{'='*70}\n🎬 {tool_name.upper()}\n{'='*70}")
    sim = Sim()

    sim.add_tool(mesh, [0.45, 0.5], color)
    aabb_min, aabb_max = sim.get_aabb()
    tool_cx = (aabb_min[0] + aabb_max[0]) / 2
    tool_cy = (aabb_min[1] + aabb_max[1]) / 2
    tool_cz_top = aabb_max[2]
    print(f"  真值中心: ({tool_cx:.4f}, {tool_cy:.4f}), 顶面 z={tool_cz_top:.4f}")

    frames = []
    
    # 阶段 1: 主相机
    print("  📷 主相机检测")
    sim.main_cam.update()
    rgb, depth = sim.main_cam.get_rgbd()
    det_main = detect_and_project(sim.main_cam, rgb, depth, tool_name)
    if det_main:
        print(f"    主相机: {det_main['class']} conf={det_main['conf']:.2f} 3D={[f'{v:.3f}' for v in det_main['world']]}")
    for _ in range(40):
        sim.step(2)
        frames.append(cv2.resize(rgb, (400, 400)))

    # 阶段 2: 腕部相机
    print("  📷 腕部相机接近")
    approach_z = tool_cz_top + 0.20
    start_ee = sim.get_ee()
    for i in range(60):
        t = i / 60
        pos = [start_ee[j] + ([tool_cx, tool_cy, approach_z][j] - start_ee[j]) * t for j in range(3)]
        sim.move_ee(pos, 0.085)
        sim.step(1)
        sim.wrist_cam.update(sim.robot)
        rgb_w, depth_w = sim.wrist_cam.get_rgbd()
        det_wrist = detect_and_project(sim.wrist_cam, rgb_w, depth_w, tool_name)
        if det_wrist and i % 10 == 0:
            print(f"    腕部: conf={det_wrist['conf']:.2f} 3D={[f'{v:.3f}' for v in det_wrist['world']]}")
        frames.append(cv2.resize(rgb_w, (400, 400)))

    # 阶段 3: 定位
    sim.wrist_cam.update(sim.robot)
    rgb_w, depth_w = sim.wrist_cam.get_rgbd()
    final_det = detect_and_project(sim.wrist_cam, rgb_w, depth_w, tool_name)

    if final_det:
        gx, gy = final_det['world'][0], final_det['world'][1]
        err_x = (gx - tool_cx) * 1000
        err_y = (gy - tool_cy) * 1000
        print(f"    ⭐ 腕部最终坐标: ({gx:.4f}, {gy:.4f})")
        print(f"       误差: x={err_x:+.1f}mm, y={err_y:+.1f}mm")
    else:
        print(f"    ❌ 腕部未检测到，退回主相机坐标")
        gx = det_main['world'][0] if det_main else tool_cx
        gy = det_main['world'][1] if det_main else tool_cy

    # 阶段 4: 抓取
    end_z = tool_cz_top + FINGER_LEN
    for i in range(60):
        t = i / 60
        pos = [gx, gy, approach_z + (end_z - approach_z) * t]
        sim.move_ee(pos, 0.085)
        sim.step(2)
        frames.append(cv2.resize(sim.wrist_cam.get_rgbd()[0], (400, 400)))

    for i in range(60):
        t = i / 60
        sim.move_ee([gx, gy, end_z], 0.085 * (1 - t))
        sim.step(2)
        frames.append(cv2.resize(sim.wrist_cam.get_rgbd()[0], (400, 400)))

    nc_g, f_g = sim.contacts()
    print(f"    闭合后接触: {nc_g}点 / {f_g:.1f}N")

    # 阶段 5: 抬起
    z_before = sim.get_tool_z()
    for i in range(60):
        t = i / 60
        pos = [gx, gy, end_z + 0.15 * t]
        sim.move_ee(pos, 0.0)
        sim.step(2)
        sim.wrist_cam.update(sim.robot)
        frames.append(cv2.resize(sim.wrist_cam.get_rgbd()[0], (400, 400)))
    z_after = sim.get_tool_z()
    lifted = (z_after - z_before) * 1000

    nc_f, f_f = sim.contacts()

    print(f"  📊 结果:")
    print(f"    抓取前接触: {nc_g}点 / {f_g:.1f}N")
    print(f"    抓取后接触: {nc_f}点 / {f_f:.1f}N")
    print(f"    抬升高度: {lifted:+.1f}mm")

    success = lifted > 100 and nc_f > 0
    print(f"    {'✅ 成功' if success else '❌ 失败'}")

    out = os.path.join(OUT_DIR, f'{tool_name}_v7.mp4')
    writer = imageio.get_writer(out, fps=FPS)
    for f in frames:
        writer.append_data(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.close()
    print(f"  📹 视频: {out}")

    sim.close()
    return success


if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("🎬 v7 双相机闭环抓取")
    print("=" * 70)

    run('scalpel', 'scalpel1.obj', [0.9, 0.2, 0.2, 1])
    run('clamp', 'clamp1.obj', [0.2, 0.5, 0.9, 1])

    print(f"\n✅ 输出目录: {OUT_DIR}")
