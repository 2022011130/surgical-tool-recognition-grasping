#!/usr/bin/env python
# -*- coding: utf-8 -*-
import sys, numpy as np, pybullet as p, pybullet_data, cv2
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')

p.connect(p.DIRECT)
p.setGravity(0,0,-9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.loadURDF("plane.urdf")

# 放一个红球在已知位置
known_xyz = [0.45, 0.5, 0.3]
vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.02, rgbaColor=[1,0,0,1])
ball_id = p.createMultiBody(0, -1, vis, known_xyz)
for _ in range(10): p.stepSimulation()

IMG=800; NEAR=0.05; FAR=5.0; FOV=60
proj = p.computeProjectionMatrixFOV(FOV, 1.0, NEAR, FAR)

# 1. 测试主相机 (computeViewMatrixFromYawPitchRoll)
print("=" * 60)
print("主相机 (computeViewMatrixFromYawPitchRoll)")
view1 = p.computeViewMatrixFromYawPitchRoll(
    cameraTargetPosition=[0.42, 0.5, 0.10], distance=1.05,
    yaw=45, pitch=-35, roll=0, upAxisIndex=2)
_, _, rgb1, _, _ = p.getCameraImage(IMG, IMG, view1, proj)
cv2.imwrite('/root/autodl-tmp/check_main.png', cv2.cvtColor(np.array(rgb1).reshape(IMG,IMG,4)[:,:,:3], cv2.COLOR_RGB2BGR))

# 反投影自检
def check_proj(name, view, expected_xyz, img_file):
    v = np.array(view).reshape(4,4).T
    p_mat = np.array(proj).reshape(4,4).T
    w = np.array([*expected_xyz, 1.0])
    cam = v @ w
    ndc = p_mat @ cam
    ndc = ndc / ndc[3]
    u = (ndc[0]+1)*0.5*IMG
    v_pix = (1-ndc[1])*0.5*IMG
    print(f"{name}: 期望({expected_xyz}) → 像素({u:.0f},{v_pix:.0f}) (若在0~800内则正确)")
    print(f"  cam_z = {cam[2]:.3f} (应在 -5~-0.05 之间)")

check_proj("主相机", view1, known_xyz, '/root/autodl-tmp/check_main.png')

# 2. 测试腕部相机 (computeViewMatrix)
print("\n" + "=" * 60)
print("腕部相机 (computeViewMatrix)")
eye = [0.45, 0.5, 0.5]
target = [0.45, 0.5, 0.3]
view2 = p.computeViewMatrix(eye, target, [0,0,1])
_, _, rgb2, _, _ = p.getCameraImage(IMG, IMG, view2, proj)
cv2.imwrite('/root/autodl-tmp/check_wrist.png', cv2.cvtColor(np.array(rgb2).reshape(IMG,IMG,4)[:,:,:3], cv2.COLOR_RGB2BGR))
check_proj("腕部相机", view2, known_xyz, '/root/autodl-tmp/check_wrist.png')

p.disconnect()
