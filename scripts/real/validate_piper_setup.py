# -*- coding: utf-8 -*-
r"""PiPER 真机开自检脚本。

每轮真机上电、连接 CAN、摆好机械臂后先跑一遍，确保所有关键状态正常。
**不依赖相机**，独立脚本，可以直接运行。

用法（PowerShell）：
    $env:REAL_GRASP_ENABLE="1"; & "C:/Users/HP/Miniconda3/envs/pybullet310/python.exe" -u scripts/real/validate_piper_setup.py

退出码：0 = 全绿，1 = 至少一项 FAIL
"""
import os
import sys
import time

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

_OK = "✅"
_FAIL = "❌"
_WARN = "⚠️"


def _section(title):
    print(f"\n{'=' * 56}")
    print(f"  {title}")
    print(f"{'=' * 56}")


def _check(name, cond, detail="", fail_hint=""):
    global _fails
    if cond:
        print(f"  {_OK} {name}  {detail}")
    else:
        _fails += 1
        print(f"  {_FAIL} {name}  {detail}")
        if fail_hint:
            print(f"       ↳ {fail_hint}")


_fails = 0


def main():
    global _fails
    _fails = 0

    _section("PiPER 真机开自检")
    print(f"  时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("  环境变量:")
    for v in ("REAL_GRASP_ENABLE", "ARM_BACKEND", "ROBOT_MODEL",
              "PIPER_TOUCH_TORQUE_NM", "SAFETY_ENABLE", "GRASP_JSON_LOG"):
        val = os.environ.get(v, "(未设置)")
        print(f"    {v} = {val}")

    # ---- 1. 环境变量守卫 ----
    _section("1. 环境变量守卫")
    _check("REAL_GRASP_ENABLE=1",
           os.environ.get("REAL_GRASP_ENABLE") == "1",
           fail_hint="真机后端强制守卫，必须先设 REAL_GRASP_ENABLE=1 才能 import")
    _check("ROBOT_MODEL=piper",
           os.environ.get("ROBOT_MODEL", "").lower().startswith("piper"),
           fail_hint="当前脚本专测 PiPER，其他机型不适用")

    # ---- 2. import 驱动层 ----
    _section("2. CAN 总线连通性")
    try:
        from core.piper_driver import PiperDriver
        from core.piper_can import ARM_STATUS
        driver = PiperDriver()
        _check("PiperDriver 初始化 OK", True)
    except Exception as e:
        _check("PiperDriver 初始化", False,
               f"异常: {e}",
               fail_hint="检查 USB-CAN 驱动（Zadig）、设备连接、DC 供电")
        _finish()
        return

    # ---- 3. 使能状态 + 关节读数 ----
    _section("3. 六轴使能状态 & 关节读数")
    try:
        state = driver.read(0.5)
        _check("CAN 反馈帧", state.complete(),
               f"joints={[None if v is None else round(v, 2) for v in state.joints]}"
               f" ctrl_mode={state.ctrl_mode}")

        if state.joints is not None:
            for i, jv in enumerate(state.joints):
                _check(f"J{i+1} 关节读数有效", jv is not None,
                       f"={jv if jv is not None else 'None'}°")

        # 六轴电压
        if state.motor_voltage is not None and all(v is not None for v in state.motor_voltage):
            vmax = max(state.motor_voltage)
            _check("六轴电压正常（>18V）", vmax > 18,
                   f"Vmax={vmax:.1f}V  Vmin={min(state.motor_voltage):.1f}V",
                   fail_hint="电压偏低可能 DC 电源适配器功率不够")

        # 使能标志：enable_flags() 返回 0/1/None 列表，None 表示该关节无反馈
        flags = state.enable_flags()
        enabled = sum(1 for f in flags if f == 1)
        _check("六轴使能 OK", enabled >= 6,
               f"flags={flags}  enabled={enabled}/6",
               fail_hint="先运行 piper_enable.py enable 使能六轴")
        _check("无报警/错误码",
               state.arm_status == 0 and not (state.err_code or 0),
               f"arm_status={ARM_STATUS.get(state.arm_status, state.arm_status)} "
               f"err=0x{(state.err_code or 0):04X}",
               fail_hint="有报警先查电机状态；急停锁存需 clear_estop")
    except Exception as e:
        _check("读取使能状态", False, f"异常: {e}")

    # ---- 4. 夹爪开度行程 ----
    _section("4. 夹爪开度行程")
    try:
        # 先读出当前状态
        s0 = driver.read(0.3)
        mm0 = s0.gripper_mm
        print(f"  当前开度: {mm0}mm (torque={s0.gripper_torque}N·m)")
        if os.environ.get("VALIDATE_GRIPPER") != "1":
            print(f"  {_WARN} 跳过行程测试：该测试会把夹爪开满再闭死，"
                  "夹着器械时会松脱/压坏。")
            print("      确认夹爪空载后设 VALIDATE_GRIPPER=1 再测")
        else:
            # 指令全开 → 等 1s → 读
            driver.set_gripper(100.0, effort_nm=0.30, hold=0.5)
            s_open = driver.read(0.3)
            mm_open = s_open.gripper_mm
            _check("夹爪全开（目标 100mm）",
                   mm_open is not None and mm_open >= 95.0,
                   f"实测={mm_open}mm",
                   fail_hint="小于 95mm 可能是传动齿轮磨损或零位偏")

            # 指令全闭 → 等 1s → 读（effort 用小一些，避免顶限位）
            driver.set_gripper(0.0, effort_nm=0.15, hold=0.5)
            s_close = driver.read(0.3)
            mm_close = s_close.gripper_mm
            _check("夹爪可闭合（≤ 2.5mm）",
                   mm_close is not None and mm_close <= 2.5,
                   f"实测={mm_close}mm")

            # 回到全开，方便后续
            driver.set_gripper(100.0, effort_nm=0.30, hold=0.3)
    except Exception as e:
        _check("夹爪行程检查", False, f"异常: {e}")

    # ---- 5. 反馈帧频率 ----
    _section("5. CAN 反馈帧频率")
    try:
        from core import piper_can
        t0 = time.time()
        before = driver._last.feedback_frames
        piper_can.pump(driver.bus, driver._last, 0.5)
        dt = time.time() - t0
        frames = driver._last.feedback_frames - before
        hz = frames / dt if dt > 0 else 0
        _check("反馈帧 ≥ 50Hz", hz >= 50,
               f"实测 {hz:.0f}Hz（{frames} 帧反馈 / {dt*1000:.0f}ms）",
               fail_hint="低于 50Hz 检查 CAN 负载/接线；同总线挂多台臂也会争抢带宽")
    except Exception as e:
        _check("反馈帧频率", False, f"异常: {e}")

    # ---- 6. 安全门开关 ----
    _section("6. 安全门开关状态")
    from core import safety
    lim = safety.SafetyLimits()
    _check("SAFETY_ENABLE", lim.enabled,
           f"={lim.enabled}",
           fail_hint="真机必须开启：设 SAFETY_ENABLE=1")
    _check("SAFETY_Z_MIN", lim.z_min > 0,
           f"={lim.z_min}m")
    _check("SAFETY_MAX_JOINT_SPEED", lim.max_joint_speed > 0,
           f"={lim.max_joint_speed}rad/s")
    _check("SAFETY_MAX_GRIP_FORCE", lim.max_grip_force > 0,
           f"={lim.max_grip_force}N")

    # ---- 7. 机械臂是否在零点（未移动过）----
    _section("7. 机械臂起始姿态")
    try:
        state = driver.read(0.3)
        jd = state.joints
        if jd is not None and all(v is not None for v in jd):
            zero_err = max(abs(v) for v in jd)
            _check("机械臂在零点（所有关节 ≈ 0°）", zero_err < 5,
                   f"max|j|={zero_err:.1f}°",
                   fail_hint="非零点不会立即有危险，但建议回零保持，避免长期带载")
            if zero_err >= 5 and zero_err < 30:
                # 不是急停、不是抓取后的状态，可能停在中位
                print("       ↳ 机械臂当前不在零点；若上一轮正常结束，先忽略")
    except Exception as e:
        _check("起始姿态检查", False, f"异常: {e}")

    # ---- 8. 标定完整性（与真机入口同一套 fail-closed 判据）----
    _section("8. 相机 / 桌面 / 基座标定")
    try:
        from core import calibration_check
        cal_res = calibration_check.check_calibration_file()
        _check("标定三份齐全且残差达标", cal_res["ok"],
               f"errors={len(cal_res['errors'])} warnings={len(cal_res['warnings'])}",
               fail_hint="运行 python scripts/real/check_calibration.py 看明细；"
                         "真机入口默认拒绝未标定运行（ALLOW_UNCALIBRATED=1 可降级）")
        for msg in cal_res["errors"][:3]:
            print(f"       ↳ {msg}")
        for msg in cal_res["warnings"]:
            print(f"       ↳ {msg}")
    except Exception as e:
        _check("标定完整性检查", False, f"异常: {e}")

    _finish()


def _finish():
    print(f"\n{'=' * 56}")
    if _fails == 0:
        print(f"  {_OK} 自检全部通过，真机可以进入抓取流程")
    else:
        print(f"  {_FAIL} 自检发现 {_fails} 项失败，先处理再动手")
    print(f"{'=' * 56}\n")
    sys.exit(0 if _fails == 0 else 1)


if __name__ == "__main__":
    main()
