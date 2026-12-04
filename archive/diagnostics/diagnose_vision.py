#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
视觉彻底诊断：3 视角渲染 + 物理射线真实坐标查询
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140

OUT_DIR = '/root/autodl-tmp/diagnose_out'
os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE = 800
NEAR, FAR, FOV = 0.05, 5.0, 60

# 1. 初始化
p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.loadURDF("plane.urdf")

# 桌子
tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02])
tv = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02], rgbaColor=[0.9, 0.85, 0.75, 1])
p.createMultiBody(0, tc, tv, [0.42, 0.5, 0.0])

# 红球（目标点，放在工具本该在的位置）
red_pos = [0.45, 0.5, 0.05]
vis_red = p.createVisualShape(p.GEOM_SPHERE, radius=0.03, rgbaColor=[1, 0, 0, 1])
red_id = p.createMultiBody(0, -1, vis_red, red_pos)

# 蓝球（作为空间参考点）
blue_pos = [0.3, 0.4, 0.05]
vis_blue = p.createVisualShape(p.GEOM_SPHERE, radius=0.03, rgbaColor=[0, 0, 1, 1])
blue_id = p.createMultiBody(0, -1, vis_blue, blue_pos)

# 机械臂
print("🦾 加载机械臂...")
robot = UR5Robotiq140((0, 0.5, 0), (0, 0, 0))
robot.load()
for i, jid in enumerate(robot.arm_controllable_joints):
    p.resetJointState(robot.id, jid, robot.arm_rest_poses[i])
for _ in range(200):
    p.stepSimulation()

# 把末端移动到桌面上方（验证腕部相机）
GRASP_ORN = [np.pi, np.pi/2, np.pi/2]
print("🦾 移动机械臂到目标上方...")
for _ in range(200):
    robot.move_ee([0.45, 0.5, 0.30] + GRASP_ORN, 'end')
    robot.move_gripper(0.085)
    p.stepSimulation()

proj = p.computeProjectionMatrixFOV(FOV, 1.0, NEAR, FAR)

def render_and_ray_test(name, view, test_uv_list):
    print(f"\n========== [{name}] ==========")
    
    # 渲染
    _, _, rgb, _, _ = p.getCameraImage(IMG_SIZE, IMG_SIZE, view, proj)
    img = np.array(rgb, dtype=np.uint8).reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3]
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    
    # 画出测试点
    for u, v, label in test_uv_list:
        cv2.circle(img_bgr, (int(u), int(v)), 10, (0, 255, 0), -1)
        cv2.putText(img_bgr, label, (int(u)+15, int(v)-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # ⭐ 物理射线真实检测（官方 API 只有 rayTest）
        # 注意：rayTest 需要从相机发出一条射线。
        # 我们先用最简单的 NDC -> 射线方向转换
        ndc_x = 2.0 * u / IMG_SIZE - 1.0
        ndc_y = 1.0 - 2.0 * v / IMG_SIZE
        
        # 提取相机矩阵
        view_mat = np.array(view).reshape(4, 4).T
        proj_mat = np.array(proj).reshape(4, 4).T
        view_inv = np.linalg.inv(view_mat)
        proj_inv = np.linalg.inv(proj_mat)
        
        # NDC -> 相机空间
        cam_pt = proj_inv @ np.array([ndc_x, ndc_y, -1.0, 1.0])
        cam_pt = cam_pt[:3] / cam_pt[3]
        
        # 相机空间 -> 世界空间
        world_pt = view_inv @ np.array([cam_pt[0], cam_pt[1], cam_pt[2], 1.0])
        world_pt = world_pt[:3]
        
        cam_eye = -view_mat[:3, :3].T @ view_mat[:3, 3]
        ray_dir = world_pt - cam_eye
        
        # 发射射线（从相机光心，朝方向走 5 米）
        ray_from = cam_eye
        ray_to = cam_eye + ray_dir / np.linalg.norm(ray_dir) * 5.0
        
        res = p.rayTest(ray_from, ray_to)[0]
        hit_id = res[0]
        hit_pos = res[3]
        
        hit_name = "Miss"
        if hit_id == red_id:
            hit_name = "Red Ball"
        elif hit_id == blue_id:
            hit_name = "Blue Ball"
        elif hit_id == robot.id:
            hit_name = "Robot"
        elif hit_id >= 0:
            hit_name = f"Obj_{hit_id}"
            
        print(f"  像素 ({u:.0f},{v:.0f}) [{label}] -> 射线命中: {hit_name}")
        print(f"    世界坐标: ({hit_pos[0]:.3f}, {hit_pos[1]:.3f}, {hit_pos[2]:.3f})")
        
    cv2.imwrite(f'{OUT_DIR}/{name}.png', img_bgr)
    return img_bgr

# ================= 1. 主相机 =================
# 与之前的主相机一致
view_main = p.computeViewMatrixFromYawPitchRoll(
    cameraTargetPosition=[0.42, 0.5, 0.10], distance=1.05,
    yaw=45, pitch=-35, roll=0, upAxisIndex=2)

# 测试点：红球中心、蓝球中心
# 由于我们没法提前知道它们投影到哪，干脆直接把屏幕中心作为测试点
test_main = [
    (IMG_SIZE/2, IMG_SIZE/2, "Center"),
]
img_main = render_and_ray_test("Main_Camera", view_main, test_main)

# ================= 2. 腕部相机 =================
# 获取当前末端位姿
eef_pos = p.getLinkState(robot.id, robot.eef_id)[0]
eef_orn = p.getLinkState(robot.id, robot.eef_id)[1]
# 强制看向正下方 (0.45, 0.5, 0.02)
view_wrist = p.computeViewMatrix(
    cameraEyePosition=eef_pos,
    cameraTargetPosition=[0.45, 0.5, 0.02],
    cameraUpVector=[0, 1, 0]
)
test_wrist = [
    (IMG_SIZE/2, IMG_SIZE/2, "Center"),
]
img_wrist = render_and_ray_test("Wrist_Camera", view_wrist, test_wrist)

# ================= 3. 斜视全局诊断相机 =================
# 从侧上方看整个区域，让你知道它们的位置关系
view_global = p.computeViewMatrixFromYawPitchRoll(
    cameraTargetPosition=[0.4, 0.5, 0.05], distance=1.5,
    yaw=135, pitch=-45, roll=0, upAxisIndex=2)
test_global = []
img_global = render_and_ray_test("Global_View", view_global, test_global)

# ================= 拼接大图 =================
print("\n🖼️ 正在拼接图片...")
h, w = img_main.shape[:2]
combined = np.zeros((h, w*3, 3), dtype=np.uint8)
combined[:, 0:w] = img_main
combined[:, w:w*2] = img_wrist
combined[:, w*2:w*3] = img_global

cv2.putText(combined, "MAIN CAMERA", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
cv2.putText(combined, "WRIST CAMERA", (w+20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
cv2.putText(combined, "GLOBAL DIAGNOSTIC", (w*2+20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)

out_path = f'{OUT_DIR}/combined_diagnose.png'
cv2.imwrite(out_path, combined)
print(f"\n✅ 请下载此图查看：{out_path}")

p.disconnect()
