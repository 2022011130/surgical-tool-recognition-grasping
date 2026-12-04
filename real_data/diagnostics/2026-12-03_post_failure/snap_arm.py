# -*- coding: utf-8 -*-
"""只读：RealSense 拍一张彩色快照保存到磁盘，用于目视核对机械臂实际姿态。
不碰 CAN，不发任何运动指令。
"""
import os, sys, time
sys.path.insert(0, r"d:\robot_project\pybullet_grasp\pybullet_ur5_robotiq")
import cv2
import numpy as np
import pyrealsense2 as rs

SN = "263322070776"
OUT = r"d:\robot_project\pybullet_grasp\pybullet_ur5_robotiq\real_data\diagnostics\2026-12-03_post_failure\arm_snapshot.png"

ctx = rs.context()
found = None
for d in ctx.query_devices():
    try:
        if d.get_info(rs.camera_info.serial_number) == SN:
            found = d
    except Exception:
        pass
if found is None:
    print(f"相机 SN={SN} 未找到")
    sys.exit(2)
print(f"找到相机 {SN}")
pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_device(SN)
cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
profile = pipe.start(cfg)
# 暖机
for _ in range(15):
    pipe.wait_for_frames()
    time.sleep(0.05)
frames = pipe.wait_for_frames()
color = np.asanyarray(frames.get_color_frame().get_data())
cv2.imwrite(OUT, color)
print(f"已保存 {OUT}  shape={color.shape}")
pipe.stop()
