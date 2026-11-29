#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PiPER 真机安全链离线 dry-run 验收。

只执行纯逻辑和内存替身：不打开 CAN/相机/PyBullet 连接，不使能或运动硬件，
也不验证真实 0x150 急停帧是否已经到达机械臂。任一验收项失败时退出码为 1。
"""
import math
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from core import backend, piper_can, safety
from core.piper_driver import (CMD_HZ, LIMIT_TOL_DEG, MAX_SPEED_DEG_S,
                               PHYS_LIMITS, PiperDriver, PiperError)


def _forbidden_can(*args, **kwargs):
    raise AssertionError("dry-run 禁止打开 CAN 总线")


# 即使测试路径发生意外变化，也不能经本进程打开真实 CAN。
piper_can.open_bus = _forbidden_can


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


class _NoHardwareBus(object):
    def send(self, *args, **kwargs):
        raise AssertionError("dry-run 禁止发送 CAN 帧")

    def shutdown(self):
        raise AssertionError("dry-run 禁止关闭真实 CAN 总线")


class _OfflineState(object):
    def __init__(self):
        self.joints = [0.0] * 6
        self.ctrl_mode = 1
        self.arm_status = 0

    def enable_flags(self):
        return [1] * 6


class _OfflineDriver(PiperDriver):
    """复用 PiperDriver 检查/插值逻辑，所有反馈和发送均为内存实现。"""

    def __init__(self, speed_limit=MAX_SPEED_DEG_S):
        super().__init__(speed_limit=speed_limit)
        self.bus = _NoHardwareBus()
        self.state = _OfflineState()
        self.joint_commands = []

    def read(self, settle=0.15):
        self._last = self.state
        return self.state

    def _send_joints(self, joints_deg):
        self.joint_commands.append(list(joints_deg))
        self.state.joints = list(joints_deg)

    def _pump_checked(self, state, dt):
        self._last = state


class _BackendStopStub(object):
    """RealBackend 停止接口的内存驱动，不实现任何 CAN 操作。"""

    def __init__(self):
        self._stopped = False
        self.calls = []

    def estop(self):
        self.calls.append("estop")
        self._stopped = True

    def is_stopped(self):
        return self._stopped

    def _poll_stop(self):
        return self._stopped


class _GuardDriver(object):
    def __init__(self):
        self.accesses = []

    def __getattr__(self, name):
        self.accesses.append(name)
        raise AssertionError("使能守卫失效后试图访问驱动: " + name)


def check_stop():
    # 软停直接复用驱动状态与运动轮询；read/send/pump 已替换成纯内存实现。
    driver = _OfflineDriver()
    driver.request_stop()
    _require(driver.is_stopped() and driver._poll_stop(), "软停后 stopped 状态未置位")
    driver.move_joints([1.0, 0, 0, 0, 0, 0], speed=1.0, hold=0, verify=False)
    _require(not driver.joint_commands, "软停后仍产生关节目标帧")

    # 后端急停会调用 driver.estop()；这里仅注入内存替身，绝不调用真实驱动急停。
    stub = _BackendStopStub()
    bk = backend.RealBackend.__new__(backend.RealBackend)
    bk.driver = stub
    bk._stopped = False
    bk.estop()
    _require(stub.calls == ["estop"] and bk.is_stopped(), "急停后后端未进入停止状态")
    bk.set_gripper(0.05)
    _require(stub.calls == ["estop"], "急停后仍向下游下发夹爪指令")
    return "软停 stopped=True、关节目标=0；急停后端 stopped=True、夹爪被拦截（硬件急停帧未验）"


def check_z_precheck():
    bk = backend.RealBackend.__new__(backend.RealBackend)
    bk.check_ee_on_move = True
    bk.ee_z_lower = 0.020
    ee_z = [0.010]
    bk._ee_z_from_deg = lambda target_deg: ee_z[0]  # 离线 FK 桩，不连接 PyBullet。
    try:
        bk._precheck_ee_z([0.0] * 6, "dry-run")
    except RuntimeError as exc:
        _require("安全门" in str(exc) and "拒绝执行" in str(exc),
                 "Z 预检异常缺少拒绝执行信息: " + str(exc))
    else:
        raise AssertionError("末端 Z=0.010m 低于 0.020m 时未被预检拦截")
    ee_z[0] = 0.100
    bk._precheck_ee_z([0.0] * 6, "dry-run")
    return "复用 RealBackend._precheck_ee_z：0.010m<0.020m 拦截，0.100m 放行（FK 为离线桩）"


def _dryrun_workspace_check(point):
    """独立 Cartesian 校验器；阈值仅为测试样例，不是真机已配置工作区。"""
    axis_limits = ((-0.40, 0.40), (-0.40, 0.40), (0.02, 0.60))
    for axis, value, (lower, upper) in zip("XYZ", point, axis_limits):
        if not lower <= value <= upper:
            return False, "%s轴 %.3fm 超出 [%.2f, %.2f]m" % (axis, value, lower, upper)
    if math.hypot(point[0], point[1]) > 0.30:
        return False, "XY半径 %.3fm 超出 0.30m" % math.hypot(point[0], point[1])
    return True, ""


def check_workspace():
    # 现有驱动的真实实现：逐轴物理关节限位。
    for index, (_, upper) in enumerate(PHYS_LIMITS):
        goal = [0.0] * 6
        goal[index] = upper + LIMIT_TOL_DEG + 1.0
        try:
            PiperDriver._check_limits(goal)
        except PiperError:
            pass
        else:
            raise AssertionError("J%d 关节越界未被 PiperDriver 拦截" % (index + 1))

    # 仓库没有固定 XY 半径/XYZ 边界的 Cartesian 门控，以下只验收本脚本独立校验器。
    ok, reason = _dryrun_workspace_check((0.10, -0.10, 0.20))
    _require(ok, "工作区内点被误拦截: " + reason)
    bad_points = {
        "XY半径": (0.25, 0.25, 0.20),
        "X轴": (0.41, 0.0, 0.20),
        "Y轴": (0.0, 0.41, 0.20),
        "Z轴": (0.0, 0.0, 0.61),
    }
    for label, point in bad_points.items():
        ok, reason = _dryrun_workspace_check(point)
        _require(not ok and label in reason, "%s 越界未被独立校验器正确拦截" % label)
    return "复用驱动拦截6轴关节越界；XY半径+X/Y/Z为DRY-RUN独立校验（样例阈值，非现有真机门控）"


def check_speed():
    driver = _OfflineDriver(speed_limit=1000.0)
    _require(driver.speed_limit == MAX_SPEED_DEG_S, "驱动构造未钳制速度硬上限")
    driver.move_joints([1.0, 0, 0, 0, 0, 0], speed=1000.0, hold=0, verify=False)
    _require(driver.joint_commands, "离线插值未产生关节轨迹")
    peak = max(
        (max(abs(b[i] - a[i]) for i in range(6)) * CMD_HZ
         for a, b in zip(driver.joint_commands, driver.joint_commands[1:])),
        default=0.0,
    )
    _require(0.0 < peak <= MAX_SPEED_DEG_S + 1e-6,
             "插值峰值 %.6f°/s 超过 %.3f°/s" % (peak, MAX_SPEED_DEG_S))

    limits = safety.SafetyLimits()
    limits.enabled = True
    limits.max_joint_speed = 0.10
    monitor = safety.SafetyMonitor(limits)
    ok, reason = monitor.check({"joint_speeds": [0.0, 0.20]})
    _require(not ok and "关节速度" in reason, "SafetyMonitor 未拦截超速关节")
    _require(monitor.check({"joint_speeds": [0.0, 0.05]})[0], "SafetyMonitor 误拦截正常速度")
    return ("复用驱动限速+SafetyMonitor：1000°/s请求钳至%.1f°/s，轨迹峰值%.3f°/s；"
            "0.20rad/s被拦截（上限0.10）" % (driver.speed_limit, peak))


def check_enable_gate():
    key = "REAL_GRASP_ENABLE"
    old_present = key in os.environ
    old_value = os.environ.get(key)
    driver = _GuardDriver()
    try:
        for value in (None, "", "0", "true"):
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
            try:
                backend.RealBackend(driver, None)
            except RuntimeError as exc:
                _require(key in str(exc), "使能守卫异常未说明 %s: %s" % (key, exc))
            else:
                raise AssertionError("%s=%r 时真机后端未被拒绝" % (key, value))
    finally:
        if old_present:
            os.environ[key] = old_value
        else:
            os.environ.pop(key, None)
    _require(not driver.accesses, "使能守卫拒绝前访问了驱动: %s" % driver.accesses)
    return "复用 RealBackend 构造守卫：未设/空/0/true均拒绝，驱动访问=0；运动与夹爪入口不可达"


def main():
    print("PiPER 真机安全 dry-run（全程离线，禁止 CAN/相机/使能/硬件运动）")
    print("说明：内存替身只验证软件状态与拦截逻辑，不证明硬件急停帧或真实制动有效。")
    checks = (
        ("1. 软停/急停", check_stop),
        ("2. 末端 Z 预检", check_z_precheck),
        ("3. 工作区限位", check_workspace),
        ("4. 速度限制", check_speed),
        ("5. 使能门控", check_enable_gate),
    )
    passed = 0
    for name, check in checks:
        try:
            detail = check()
        except Exception as exc:
            print("[FAIL] %s | %s: %s" % (name, type(exc).__name__, exc))
        else:
            passed += 1
            print("[PASS] %s | %s" % (name, detail))
    print("补充：现有代码未见独立末端速度限幅；本脚本第4项验收的是关节速度拦截/限速。")
    print("总计：%d/%d PASS，%d FAIL" % (passed, len(checks), len(checks) - passed))
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
