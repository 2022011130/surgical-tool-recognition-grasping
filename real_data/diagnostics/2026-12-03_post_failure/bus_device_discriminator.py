# -*- coding: utf-8 -*-
"""只读：区分 002B 总线上有几台设备 —— 聚类夹爪(0x2A8)、状态(0x2A1)、驱动状态(0x261-266)。
若夹爪出现两组不同开度，说明有两台带夹爪的臂；若只有一组，则第二台可能是非臂设备。
全程只读，不发帧。
"""
import sys, time, collections
sys.path.insert(0, r"d:\robot_project\pybullet_grasp\pybullet_ur5_robotiq")
from core import piper_can

ch = "002B004A4648570220393831:0"
bus = piper_can.open_bus(ch)
while bus.recv(timeout=0.0) is not None:
    pass

grip = collections.Counter()   # 开度(mm, 1mm桶) -> 帧数
grip_torque = collections.Counter()
stat = collections.Counter()   # (ctrl_mode, arm_status, motion) -> 帧数
motor = collections.Counter()  # (J1..J6 motor_status byte) -> 帧数
t0 = time.time()
n = 0
grip_seen = set()
last_g = None
while time.time() - t0 < 8.0:
    msg = bus.recv(timeout=0.05)
    if msg is None or msg.is_extended_id:
        continue
    cid = msg.arbitration_id
    data = bytes(msg.data)
    if cid == 0x2A8 and len(data) >= 7:
        mm = int.from_bytes(data[0:4], "big", signed=True) * 1e-3
        tq = int.from_bytes(data[4:6], "big", signed=True) * 1e-3
        bucket = round(mm)
        if bucket != last_g:
            grip[bucket] += 1
            grip_torque[round(tq, 2)] += 1
            last_g = bucket
    elif cid == 0x2A1 and len(data) >= 8:
        stat[(data[0], data[1], data[4])] += 1
    elif 0x261 <= cid <= 0x266 and len(data) >= 6:
        # 每个驱动器状态字节；聚合成 6 元组需要配对，这里单独存 (id, byte5)
        motor[(cid, data[5])] += 1
    n += 1
bus.shutdown()

print(f"采样 {n} 帧")
print(f"\n夹爪开度分布 (1mm桶 -> 切换次数): {dict(sorted(grip.items()))}")
print(f"夹爪扭矩分布: {dict(sorted(grip_torque.items()))}")
print(f"\n状态帧 (ctrl,arm_status,motion) -> 帧数: {dict(stat)}")
print(f"\n驱动状态帧 (can_id, status_byte) -> 帧数 (top 20):")
for k, v in motor.most_common(20):
    print(f"  0x{k[0]:03X} byte5=0x{k[1]:02X} ({k[1]}) -> {v}")
