# -*- coding: utf-8 -*-
"""只读表征：确认目标臂总线上是否混入另一台臂的反馈帧（不发送任何指令）。

打开 002B 通道，被动采样 5s，统计 J2 落在 [0°附近] vs [118°附近] 的帧数。
同时打印另一臂 0041 的使能位/控制模式（判断它是否会执行总线上的指令）。
全程只读，不发 0x150/0x155 等任何帧。
"""
import sys, time, collections
sys.path.insert(0, r"d:\robot_project\pybullet_grasp\pybullet_ur5_robotiq")
from core import piper_can

def sample_channel(ch, label, seconds=5.0):
    print(f"\n========== {label} (channel {ch}) 被动采样 {seconds}s ==========")
    bus = piper_can.open_bus(ch)
    try:
        st = piper_can.PiperState()
        t0 = time.time()
        j2_buckets = collections.Counter()
        frames = 0
        while time.time() - t0 < seconds:
            msg = bus.recv(timeout=0.05)
            if msg is None or msg.is_extended_id:
                continue
            cid = msg.arbitration_id
            data = bytes(msg.data)
            # 直接统计 J2 (0x2A5 的第二个 int32)
            if cid == 0x2A5 and len(data) >= 8:
                j1 = int.from_bytes(data[0:4], "big", signed=True) * 1e-3
                j2 = int.from_bytes(data[4:8], "big", signed=True) * 1e-3
                j2_buckets[round(j2 / 5.0) * 5] += 1  # 5° 桶
            st.update(cid, data)
            frames += 1
        print(f"总帧数={frames}  joint_jump={st.joint_jump:.2f}°(J{st.joint_jump_id+1 if st.joint_jump_id is not None else '?'})  "
              f"gripper_jump={st.gripper_jump:.2f}mm")
        print(f"J2 分布 (5°桶 -> 帧数): {dict(sorted(j2_buckets.items()))}")
        print(f"最终 joints={[round(v,2) if v is not None else None for v in st.joints]}")
        print(f"arm_status={st.arm_status} ctrl_mode={st.ctrl_mode} motion={st.motion_status} "
              f"enable_flags={st.enable_flags()}  motor_status={st.motor_status}")
    finally:
        bus.shutdown()

sample_channel("002B004A4648570220393831:0", "目标臂 002B", 5.0)
sample_channel("0041001B4648571220363032:0", "另一臂 0041（只读核对）", 3.0)
