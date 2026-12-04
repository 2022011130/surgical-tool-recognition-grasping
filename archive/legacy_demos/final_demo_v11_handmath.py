#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v11 终极版：纯手工射线反投影 + 双相机闭环
彻底抛弃 PyBullet 的矩阵转换，数学公式 100% 正确。
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, imageio
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140
from ultralytics import YOLO

TOOL_MESH_DIR = '/root/autodl-tmp/models/edinburgh_real_tools'
YOLO_PATH = '/root/autodl-tmp/sim_full_pipeline/runs/sim_tools/weights/best.pt'
OUT_DIR = '/root/autodl-tmp/final_demo_v11'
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
    def __init__(self, fixed=True):
        self.fixed = fixed
        self.proj = p.computeProjectionMatrixFOV(FOV, 1.0, NEAR, FAR)
        if self.fixed:
            self.view = p.computeViewMatrixFromYawPitchRoll(
                cameraTargetPosition=MAIN_CAM_TARGET, distance=MAIN_CAM_DIST,
                yaw=MAIN_CAM_YAW, pitch=MAIN_CAM_PITCH, roll=0, upAxisIndex=2)
        else:
            self.view = None

    def get_camera_pose(self, robot=None):
        """获取相机的真实世界位置和朝向，不再依赖矩阵"""
        if self.fixed:
            cam_target = np.array(MAIN_CAM_TARGET)
            yaw, pitch = np.radians(MAIN_CAM_YAW), np.radians(MAIN_CAM_PITCH)
            # 根据球坐标反推 Eye 位置
            cam_eye = cam_target + MAIN_CAM_DIST * np.array([
                np.cos(pitch) * np.sin(yaw),
                -np.cos(pitch) * np.cos(yaw),
                np.sin(pitch)
            ])
            forward = (cam_target - cam_eye) / np.linalg.norm(cam_target - cam_eye)
            up = np.array([0, 0, 1])
        else:
            # 腕部相机
            eef_pos = np.array(p.getLinkState(robot.id, robot.eef_id)[0])
            cam_eye = eef_pos
            forward = np.array([0, 0, -1])
            up = np.array([0, 1, 0])
            
        # 手动生成 View 矩阵，用于 PyBullet 渲染（必须列主序）
        if self.fixed:
            self.view = p.computeViewMatrixFromYawPitchRoll(
                cameraTargetPosition=MAIN_CAM_TARGET, distance=MAIN_CAM_DIST,
                yaw=MAIN_CAM_YAW, pitch=MAIN_CAM_PITCH, roll=0, upAxisIndex=2)
        else:
            target_pos = cam_eye + forward * 0.1
            self.view = p.computeViewMatrix(cam_eye, target_pos, up)
            
        return cam_eye, forward, up

    def get_rgbd(self):
        _, _, rgb, depth, _ = p.getCameraImage(IMG_SIZE, IMG_SIZE, self.view, self.proj)
        rgb = np.array(rgb, dtype=np.uint8).reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3]
        depth = np.array(depth, dtype=np.float32).reshape(IMG_SIZE, IMG_SIZE)
        z_m = NEAR * FAR / (FAR - depth * (FAR - NEAR))
        return rgb, z_m

    def unproject(self, u, v, z_meters, cam_eye, forward, up):
        """纯手工射线投射（绝对精确）"""
        f = forward / np.linalg.norm(forward)
        s = np.cross(f, up) / np.linalg.norm(np.cross(f, up))
        u_vec = np.cross(s, f)
        
        # 像素 -> 相机平面偏移
        fov_y = np.radians(FOV)
        fov_x = 2 * np.arctan(np.tan(fov_y/2) * (IMG_SIZE/IMG_SIZE)) # 宽高比 1:1
        
        x_offset = (u - IMG_SIZE/2) / (IMG_SIZE/2)
        y_offset = (IMG_SIZE/2 - v) / (IMG_SIZE/2)
        
        # 对应视线上的方向
        ray_dir = f + s * x_offset * np.tan(fov_x/2) + u_vec * y_offset * np.tan(fov_y/2)
        ray_dir = ray_dir / np.linalg.norm(ray_dir)
        
        # 深度不是欧式距离，是投影到 forward 上的距离
        dist = z_meters / np.dot(ray_dir, f)
        world = cam_eye + ray_dir * dist
        return world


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

        self.main_cam = Camera(fixed=True)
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

    def move_ee(self, pos, gripper=0.085):
        for _ in range(10):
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


def detect_and_project(cam, rgb, depth, expected, robot=None):
    results = yolo(rgb, conf=0.3, verbose=False)
    best = None
    
    # 获取相机位姿
    cam_eye, forward, up = cam.get_camera_pose(robot)
    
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
                world = cam.unproject(cx, cy, z_m, cam_eye, forward, up)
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
    tool_h = tool_cz_top - aabb_min[2]
    
    print(f"  真值中心: ({tool_cx:.3f}, {tool_cy:.3f}), 顶面 z={tool_cz_top:.3f}")

    # 1. 主相机看全局
    rgb, depth = sim.main_cam.get_rgbd()
    det = detect_and_project(sim.main_cam, rgb, depth, tool_name)
    if det:
        gx, gy = det['world'][0], det['world'][1]
        print(f"  主相机 YOLO 3D: ({gx:.3f}, {gy:.3f}) 误差: ({(gx-tool_cx)*1000:+.0f}mm, {(gy-tool_cy)*1000:+.0f}mm)")
    else:
        print("  ❌ 主相机没检测到")
        return

    # 2. 移动到高处
    grasp_ratio = 0.6
    grasp_z = aabb_min[2] + tool_h * grasp_ratio
    end_z = grasp_z + FINGER_LEN
    approach_z = end_z + 0.20

    print("  🦾 接近工具上方")
    sim.move_ee([gx, gy, approach_z], 0.085)

    # 3. 腕部相机局部看
    print("  📷 腕部相机检测")
    rgb_w, depth_w = sim.wrist_cam.get_rgbd()
    cv2.imwrite(f'/root/autodl-tmp/final_demo_v11/{tool_name}_wrist.png', cv2.cvtColor(rgb_w, cv2.COLOR_RGB2BGR))
    det_wrist = detect_and_project(sim.wrist_cam, rgb_w, depth_w, tool_name, robot=sim.robot)
    
    if det_wrist:
        gx_w, gy_w = det_wrist['world'][0], det_wrist['world'][1]
        print(f"    腕部 YOLO 3D: ({gx_w:.3f}, {gy_w:.3f}) 误差: ({(gx_w-tool_cx)*1000:+.0f}mm, {(gy_w-tool_cy)*1000:+.0f}mm)")
        gx, gy = gx_w, gy_w # 完全相信腕部
    else:
        print("    ❌ 腕部没检测到")

    # 4. 下抓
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
