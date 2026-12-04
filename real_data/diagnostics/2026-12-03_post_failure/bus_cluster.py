# -*- coding: utf-8 -*-
"""只读聚类：统计 002B 总线上有几台控制器在广播（不发任何帧）。

采样 10s，记录每个完整的 6 关节快照（四舍五入到 1°），聚类计数。
同时统计 ctrl_mode / motion 的取值分布。
"""
import sys, time, collections
sys.path.insert(0, r"d:\robot_project\pybullet_grasp\pybullet_ur5_robotiq")
from core import piper_can

ch = "002B004A4648570220393831:0"
bus = piper_can.open_bus(ch)
print(f"opened {ch}, sampling 10s (read-only)...")
# 清积压
while bus.recv(timeout=0.0) is not None:
    pass

# 逐帧更新一个临时 state，每当 6 关节都非 None 且自上次快照后有新帧，记录一次
st = piper_can.PiperState()
pose_counts = collections.Counter()
ctrl_counts = collections.Counter()
motion_counts = collections.Counter()
seen_complete = 0
t0 = time.time()
last_pose = None
while time.time() - t0 < 10.0:
    msg = bus.recv(timeout=0.05)
    if msg is None or msg.is_extended_id:
        continue
    st.update(msg.arbitration_id, bytes(msg.data))
    if all(v is not None for v in st.joints):
        pose = tuple(round(v) for v in st.joints)
        if pose != last_pose:
            pose_counts[pose] += 1
            last_pose = pose
            seen_complete += 1
        if st.ctrl_mode is not None:
            ctrl_counts[st.ctrl_mode] += 1
        if st.motion_status is not None:
            motion_counts[st.motion_status] += 1
bus.shutdown()

print(f"\n完整快照数={seen_complete}  joint_jump={st.joint_jump:.2f}°  gripper_jump={st.gripper_jump:.2f}mm")
print(f"ctrl_mode 分布: {dict(ctrl_counts)}")
print(f"motion 分布: {dict(motion_counts)}")
print("\n关节姿态聚类 (按出现次数降序, 只显示>=2次):")
for pose, cnt in pose_counts.most_common():
    if cnt >= 2:
        print(f"  {cnt:5d}  {list(pose)}")
print(f"\n(共 {len(pose_counts)} 种不同姿态)")
