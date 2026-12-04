# -*- coding: utf-8 -*-
"""枚举所有 candle USB-CAN，并逐路只读采样 PiPER 状态。"""
import sys, time
sys.path.insert(0, r"d:\robot_project\pybullet_grasp\pybullet_ur5_robotiq")
import candle_api as api
from core import piper_can

devs = api.list_device()
print("devices:", [(d.serial_number, len(d)) for d in devs])
for d in devs:
    for i in range(len(d)):
        ch = f"{d.serial_number}:{i}"
        print("\n=== channel", ch)
        try:
            bus = piper_can.open_bus(ch, piper_can.BITRATE)
        except Exception as e:
            print("open err:", repr(e)); continue
        st = piper_can.PiperState()
        t0 = time.time()
        try:
            piper_can.pump(bus, st, 2.0)
        except Exception as e:
            print("pump err:", repr(e))
        dt = max(time.time() - t0, 1e-6)
        print("frames=%d feedback=%d rate=%.1f Hz" % (st.frames, st.feedback_frames, st.feedback_frames / dt))
        print("ctrl_mode=%s arm_status=%s motion=%s err=%s" %
              (st.ctrl_mode, st.arm_status, st.motion_status,
               None if st.err_code is None else hex(st.err_code)))
        print("teach_status=%s mode_feed=%s" % (st.teach_status, st.mode_feed))
        print("joints(deg)=", [None if v is None else round(v, 3) for v in st.joints])
        print("pose(mm,deg)=", [None if v is None else round(v, 2) for v in st.pose])
        print("gripper mm=%s torque=%s status=%s" % (st.gripper_mm, st.gripper_torque, st.gripper_status))
        print("motor V=", st.motor_voltage, "FOC T=", st.motor_foc_temp, "T=", st.motor_temp)
        print("jump: joint=%.3f (J%s) gripper=%.3f" % (st.joint_jump, None if st.joint_jump_id is None else st.joint_jump_id + 1, st.gripper_jump))
        try:
            bus.shutdown()
        except Exception:
            pass
