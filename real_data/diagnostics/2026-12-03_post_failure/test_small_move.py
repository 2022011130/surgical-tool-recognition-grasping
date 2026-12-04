# -*- coding: utf-8 -*-
"""安全诊断：目标臂反馈洁净度 + 单关节小步跟随测试。

只动 J6 一个微小量（+10° -> 回到原位），低速 1°/s，全程打印跟随误差。
不碰其它关节，不碰夹爪。用于排查 piper_home "跟随误差 3° 超限" 的根因。
"""
import os, sys, time
sys.path.insert(0, r"d:\robot_project\pybullet_grasp\pybullet_ur5_robotiq")
from core.piper_driver import PiperDriver, PiperError
from core import piper_can

CHAN = "002B004A4648570220393831:0"

def main():
    arm = PiperDriver(channel=CHAN)
    arm.open()
    try:
        # 1) 反馈洁净度采样 3s
        print("=== 反馈采样 3s（检查跳变/故障位）===")
        st = piper_can.PiperState()
        piper_can.pump(arm.bus, st, 3.0)
        print(f"joint_jump={st.joint_jump:.3f}° (J{st.joint_jump_id+1 if st.joint_jump_id is not None else '?'})  "
              f"gripper_jump={st.gripper_jump:.3f}mm")
        print(f"joints={[round(v,3) if v is not None else None for v in st.joints]}")
        print(f"motor_status(raw)={st.motor_status}  enable_flags={st.enable_flags()}")
        print(f"arm_status={st.arm_status} ctrl_mode={st.ctrl_mode} motion={st.motion_status} err=0x{st.err_code or 0:04X}")

        # 2) 清急停锁存（即使 arm_status=0，也尝试发恢复帧，排软件急停残留）
        print("\n=== 发送恢复帧 0x150 0x02 (clear_estop) ===")
        arm.clear_estop()
        time.sleep(0.3)

        # 3) 使能
        print("=== 使能 ===")
        s = arm.enable()
        print(f"enable_flags={s.enable_flags()} joints={[round(v,2) for v in s.joints]}")

        # 4) J6 小步 +10°，1°/s，逐拍打印最大跟随误差
        cur = list(s.joints)
        target = list(cur)
        target[5] += 10.0   # J6 +10°（J6 限位 [-170,170]，安全）
        print(f"\n=== 测试 J6: {cur[5]:.2f} -> {target[5]:.2f}  speed=1°/s ===")
        try:
            # 手动复刻 move_joints 但加日志
            arm.read(0.25)
            start = list(arm._last.joints)
            goal = target
            span = max(abs(goal[i]-start[i]) for i in range(6))
            speed = 1.0
            dt = 1/100.0
            steps = max(1, int(__import__('math').ceil(1.5*span/(speed*dt))))
            last_log = 0
            for k in range(steps+1):
                t = arm._trapezoid_t(k, steps)
                cmd = [start[i]+(goal[i]-start[i])*t for i in range(6)]
                arm.command_joints(cmd)
                arm._pump_checked(arm._last, dt)
                if all(v is not None for v in arm._last.joints):
                    err = max(abs(arm._last.joints[i]-cmd[i]) for i in range(6))
                    if time.time()-last_log > 0.5:
                        print(f"  k={k}/{steps} cmd_J6={cmd[5]:.3f} fb_J6={arm._last.joints[5]:.3f} max_err={err:.3f}°")
                        last_log = time.time()
                    if err > 3.0:
                        print(f"  !!! 跟随误差 {err:.3f}° 超限 at k={k}")
                        break
            print(f"  最终 fb joints={[round(v,3) for v in arm._last.joints]}")
        except PiperError as e:
            print(f"  [PiperError] {e}")

        # 5) 回到原位 J6
        print("\n=== J6 回到原位 ===")
        try:
            arm.move_joints(cur, speed=1.0, hold=0.4, timeout=60)
            print(f"  到位 joints={[round(v,2) for v in arm.read(0.3).joints]}")
        except PiperError as e:
            print(f"  [回位失败] {e}")
    finally:
        arm.close()
        print("\nCAN closed.")

if __name__ == "__main__":
    main()
