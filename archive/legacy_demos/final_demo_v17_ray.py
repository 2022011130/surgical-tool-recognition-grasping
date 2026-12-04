#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v17：工业级射线检测反投影 + 双视角融合
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140
from ultralytics import YOLO

TOOL_MESH_DIR = '/root/autodl-tmp/models/edinburgh_real_tools'
YOLO_PATH = '/root/autodl-tmp/sim_full_pipeline/runs/sim_tools/weights/best.pt'
OUT_DIR = '/root/autodl-tmp/final_demo_v17'
os.makedirs(OUT_DIR, exist_ok=True)

GRASP_ORN = [np.pi, np.pi/2, np.pi/2]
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
        rgb = np.array(rgb, dtype=np.uint8).reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3]
        return rgb

    def ray_test(self, u, v, tool_id):
        """
        ⭐ 工业级反投影：直接发射物理射线，求交得到 3D 坐标
        """
        # 像素坐标转 NDC 坐标 [-1, 1]
        ndc_x = (2.0 * u / IMG_SIZE) - 1.0
        ndc_y = 1.0 - (2.0 * v / IMG_SIZE)
        
        # 生成射线起点和终点
        ray_from, ray_to = p.getRayFromTo(self.view, self.proj, ndc_x, ndc_y)
        
        # 直接发射射线，只检测目标工具
        result = p.rayTest(ray_from, ray_to)[0]
        hit_object = result[0]
        hit_fraction = result[2]
        hit_pos = result[3]
        
        if hit_object == tool_id:
            return np.array(hit_pos)
        else:
            # 如果没打中，说明可能打在了桌面，或者 YOLO 框不准
            return None


class Sim:
    def __init__(self):
        p.connect(p.DIRECT)
        p.setGravity(0, 0, -9.8)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.loadURDF("plane.urdf")
        p.changeVisualShape(0, -1, rgbaColor=[0.92, 0.93, 0.95, 1])
        tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02])
        tv = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02], rgbaColor=[0.9, 0.85, 0.75, 1])
        p.createMultiBody(0, tc, tv, [0.42, 0.5, 0.0])

        self.robot = UR5Robotiq140((0, 0.5, 0), (0, 0, 0))
        self.robot.load()
        for i, jid in enumerate(self.robot.arm_controllable_joints):
            p.resetJointState(self.robot.id, jid, self.robot.arm_rest_poses[i])
        for _ in range(200):
            p.stepSimulation()

        self.main_cam = Camera(fixed=True)
        self.wrist_cam = Camera(fixed=False)
        self.tool_id = None

    def add_tool(self, mesh, xy, color):
        path = os.path.join(TOOL_MESH_DIR, mesh)
        tc = p.createCollisionShape(p.GEOM_MESH, fileName=path)
        tv = p.createVisualShape(p.GEOM_MESH, fileName=path, rgbaColor=color)
        tid = p.createMultiBody(TOOL_MASS, tc, tv, [xy[0], xy[1], 0.15], p.getQuaternionFromEuler([np.pi/2, 0, 0]))
        p.changeDynamics(tid, -1, lateralFriction=LATERAL_FRICTION, spinningFriction=0.05, rollingFriction=0.01)
        for _ in range(2000):
            p.stepSimulation()
        self.tool_id = tid
        return tid

    def move_ee(self, pos, gripper=0.085):
        for _ in range(5):
            self.robot.move_ee(list(pos) + GRASP_ORN, 'end')
            self.robot.move_gripper(gripper)
            p.stepSimulation()

    def get_aabb(self):
        return p.getAABB(self.tool_id)
        
    def get_tool_z(self):
        return p.getBasePositionAndOrientation(self.tool_id)[0][2]

    def contacts(self):
        c = p.getContactPoints(self.tool_id, self.robot.id)
        return len(c), sum(x[9] for x in c)

    def close(self):
        p.disconnect()


def detect_and_ray(cam, rgb, expected, tool_id):
    results = yolo(rgb, conf=0.3, verbose=False)
    best = None
    for r in results:
        if r.boxes is None: continue
        for b in r.boxes:
            name = r.names[int(b.cls[0])]
            if expected not in name.lower(): continue
            conf = float(b.conf[0])
            if best is None or conf > best['conf']:
                x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().tolist()
                # 提取 Mask 质心
                cx, cy = (x1+x2)/2, (y1+y2)/2
                world = cam.ray_test(cx, cy, tool_id)
                if world is not None:
                    best = {'class': name, 'conf': conf, 'world': world, 'pixel': (cx, cy)}
    return best


def run(tool_name, mesh, color):
    print(f"\n{'='*60}\n🎬 {tool_name.upper()}\n{'='*60}")
    sim = Sim()
    sim.add_tool(mesh, [0.45, 0.5], color)
    
    aabb_min, aabb_max = sim.get_aabb()
    tool_cx = (aabb_min[0] + aabb_max[0]) / 2
    tool_cy = (aabb_min[1] + aabb_max[1]) / 2
    tool_cz_top = aabb_max[2]
    tool_h = tool_cz_top - aabb_min[2]
    
    print(f"  真值中心: ({tool_cx:.3f}, {tool_cy:.3f}), 顶面 z={tool_cz_top:.3f}")

    # 1. 主相机检测 + 射线求交
    sim.main_cam.update()
    rgb = sim.main_cam.get_rgb()
    det_main = detect_and_ray(sim.main_cam, rgb, tool_name, sim.tool_id)
    
    if det_main:
        gx, gy = det_main['world'][0], det_main['world'][1]
        print(f"  主相机射线 3D: ({gx:.3f}, {gy:.3f}) 误差: ({(gx-tool_cx)*1000:+.0f}mm, {(gy-tool_cy)*1000:+.0f}mm)")
    else:
        print("  ❌ 主相机射线没打中工具")
        return

    # 2. 接近
    grasp_ratio = 0.6
    grasp_z = aabb_min[2] + tool_h * grasp_ratio
    end_z = grasp_z + FINGER_LEN
    approach_z = end_z + 0.15

    print("  🦾 接近工具上方")
    sim.move_ee([gx, gy, approach_z], 0.085)

    # 3. 腕部相机局部射线求交
    print("  📷 腕部相机融合")
    sim.wrist_cam.update(sim.robot)
    rgb_w = sim.wrist_cam.get_rgb()
    cv2.imwrite(f'/root/autodl-tmp/final_demo_v17/{tool_name}_wrist.png', cv2.cvtColor(rgb_w, cv2.COLOR_RGB2BGR))
    
    det_wrist = detect_and_ray(sim.wrist_cam, rgb_w, tool_name, sim.tool_id)
    if det_wrist:
        gx_w, gy_w = det_wrist['world'][0], det_wrist['world'][1]
        print(f"    腕部射线 3D: ({gx_w:.3f}, {gy_w:.3f}) 误差: ({(gx_w-tool_cx)*1000:+.0f}mm, {(gy_w-tool_cy)*1000:+.0f}mm)")
        gx, gy = gx_w, gy_w 
    else:
        print("    ❌ 腕部射线没打中工具")

    # 4. 抓取
    print("  ⬇️ 垂直下降")
    sim.move_ee([gx, gy, end_z], 0.085)

    print("  ✋ 闭合夹爪")
    sim.move_ee([gx, gy, end_z], 0.0)
        
    nc_g, f_g = sim.contacts()
    print(f"  闭合接触: {nc_g}点 / {f_g:.1f}N")

    # 5. 抬起
    print("  ⬆️ 抬起")
    z_before = sim.get_tool_z()
    sim.move_ee([gx, gy, end_z + 0.15], 0.0)
    z_after = sim.get_tool_z()
    lifted = (z_after - z_before) * 1000
    nc_f, f_f = sim.contacts()
    
    print(f"  抬升高度: {lifted:+.1f}mm")
    print(f"  最终接触: {nc_f}点 / {f_f:.1f}N")
    print(f"  {'✅ 成功' if lifted > 100 else '❌ 失败'}")

    sim.close()

if __name__ == '__main__':
    run('scalpel', 'scalpel1.obj', [0.9, 0.2, 0.2, 1])
    run('clamp', 'clamp1.obj', [0.2, 0.5, 0.9, 1])
