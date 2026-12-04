#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v40 真实视频生成版：指尖下探 + 真实录制
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, math, imageio
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140

TOOL_MESH_DIR = '/root/autodl-tmp/models/edinburgh_real_tools'
OUT_DIR = '/root/autodl-tmp/final_demo_v40'
os.makedirs(OUT_DIR, exist_ok=True)

CHOSEN_ORN = [0, np.pi/2, 0] 
FINGER_LEN = 0.22  # ⭐ 终极下探：比上次多 5cm
TOOL_MASS = 0.2
LATERAL_FRICTION = 0.3
IMG_SIZE = 800
NEAR, FAR, FOV = 0.05, 5.0, 60
TABLE_HEIGHT = 0.20

class Camera:
    def __init__(self):
        self.proj = p.computeProjectionMatrixFOV(FOV, 1.0, NEAR, FAR)
    def update(self):
        self.view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[0.42, 0.5, TABLE_HEIGHT + 0.05], distance=1.05,
            yaw=45, pitch=-35, roll=0, upAxisIndex=2)
    def get_rgb(self):
        _, _, rgb, _, _ = p.getCameraImage(IMG_SIZE, IMG_SIZE, self.view, self.proj)
        return np.array(rgb, dtype=np.uint8).reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3]
    def get_3d_by_ray(self, u, v):
        ndc_x = 2.0 * u / IMG_SIZE - 1.0
        ndc_y = 1.0 - 2.0 * v / IMG_SIZE
        view_mat = np.array(self.view).reshape(4, 4).T
        proj_mat = np.array(self.proj).reshape(4, 4).T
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
        if res[0] >= 0:
            return np.array(res[3])
        return None

p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.loadURDF("plane.urdf")
p.changeVisualShape(0, -1, rgbaColor=[0.92, 0.93, 0.95, 1])

tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, TABLE_HEIGHT / 2])
tv = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, TABLE_HEIGHT / 2], rgbaColor=[0.9, 0.85, 0.75, 1])
p.createMultiBody(0, tc, tv, [0.42, 0.5, TABLE_HEIGHT / 2])

robot = UR5Robotiq140((0, 0.5, 0), (0, 0, 0))
robot.load()
main_cam = Camera()

def drive_to_joints(target_joints, gripper, steps, frames=None):
    start_joints = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
    for i in range(steps):
        t = i / steps
        s = t * t * (3 - 2 * t)
        interp = [start_joints[j] + (target_joints[j] - start_joints[j]) * s for j in range(6)]
        for j, jid in enumerate(robot.arm_controllable_joints):
            p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, interp[j], force=500, maxVelocity=1.0)
        robot.move_gripper(gripper)
        p.stepSimulation()
        if frames is not None:
            frames.append(main_cam.get_rgb())

def get_joints_for_pos(pos):
    target_q = p.getQuaternionFromEuler(CHOSEN_ORN)
    seed = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
    return p.calculateInverseKinematics(
        robot.id, robot.eef_id, pos, target_q,
        robot.arm_lower_limits, robot.arm_upper_limits,
        robot.arm_joint_ranges, seed, maxNumIterations=500)[:6]

def run_task(text, target_mesh, filename):
    print(f"\n{'='*60}\n🗣️ 指令: {text}\n{'='*60}")
    frames = []
    
    for i, jid in enumerate(robot.arm_controllable_joints):
        p.resetJointState(robot.id, jid, robot.arm_rest_poses[i])
    for _ in range(100): p.stepSimulation()

    path = os.path.join(TOOL_MESH_DIR, target_mesh)
    tc_tool = p.createCollisionShape(p.GEOM_MESH, fileName=path)
    tv_tool = p.createVisualShape(p.GEOM_MESH, fileName=path, rgbaColor=[0.9, 0.2, 0.2, 1])
    tid = p.createMultiBody(TOOL_MASS, tc_tool, tv_tool, 
                            [0.45, 0.5, TABLE_HEIGHT + 0.1], p.getQuaternionFromEuler([np.pi/2, 0, 0]))
    for _ in range(1000): p.stepSimulation()

    aabb_min, aabb_max = p.getAABB(tid)
    tool_cx = (aabb_min[0] + aabb_max[0]) / 2
    tool_cy = (aabb_min[1] + aabb_max[1]) / 2
    tool_cz_top = aabb_max[2]
    print(f"  真值中心: ({tool_cx:.3f}, {tool_cy:.3f}), 工具顶面: {tool_cz_top:.3f}")

    main_cam.update()
    rgb = main_cam.get_rgb()
    frames.append(rgb)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) > 0:
        c = max(contours, key=cv2.contourArea)
        M = cv2.moments(c)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            world = main_cam.get_3d_by_ray(cx, cy)
            
            if world is not None:
                gx, gy = world[0], world[1]
                print(f"  🎯 物理射线 3D: ({gx:.3f}, {gy:.3f}) 误差: ({(gx-tool_cx)*1000:+.0f}mm, {(gy-tool_cy)*1000:+.0f}mm)")
                
                end_z = tool_cz_top + FINGER_LEN
                approach_z = end_z + 0.15

                j_approach = get_joints_for_pos([gx, gy, approach_z])
                j_grasp = get_joints_for_pos([gx, gy, end_z])

                print(f"  🦾 接近...")
                drive_to_joints(j_approach, 0.085, steps=40, frames=frames)
                
                print(f"  ⬇️ 下降...")
                drive_to_joints(j_grasp, 0.085, steps=40, frames=frames)

                # 检查指尖和工具的真实距离
                actual_z = p.getLinkState(robot.id, robot.eef_id)[0][2]
                print(f"  🚨 [物理检测] 末端实际 Z: {actual_z:.3f} (目标 {end_z:.3f})")
                print(f"  🚨 [指尖检测] 指尖实际 Z: {actual_z - FINGER_LEN:.3f} (工具顶面 {tool_cz_top:.3f})")

                print(f"  ✋ 强制闭合...")
                for _ in range(40):
                    robot.move_gripper(0.0)
                    p.stepSimulation()
                    frames.append(main_cam.get_rgb())

                c_pts = p.getContactPoints(tid, robot.id)
                print(f"  🔗 接触点数: {len(c_pts)}点 / {sum(x[9] for x in c_pts):.1f}N")

                print(f"  ⬆️ 抬起...")
                z_before = p.getBasePositionAndOrientation(tid)[0][2]
                j_lift = get_joints_for_pos([gx, gy, end_z + 0.15])
                drive_to_joints(j_lift, 0.0, steps=40, frames=frames)
                z_after = p.getBasePositionAndOrientation(tid)[0][2]
                lifted = (z_after - z_before) * 1000
                
                print(f"  📊 抬升高度: {lifted:+.1f}mm")
                print(f"  {'✅ 任务成功' if lifted > 100 else '❌ 任务失败'}")

                # 保存视频
                video_path = os.path.join(OUT_DIR, filename)
                writer = imageio.get_writer(video_path, fps=30)
                for f in frames:
                    writer.append_data(f)
                writer.close()
                print(f"  📹 视频: {video_path}")
                
                p.removeBody(tid)
                return

    print("  ❌ 未检测到目标")
    p.removeBody(tid)

if __name__ == '__main__':
    run_task("Pick up the red scalpel", "scalpel1.obj", "scalpel_demo.mp4")
    run_task("Grab the red clamp", "clamp1.obj", "clamp_demo.mp4")
    p.disconnect()
