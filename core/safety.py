# -*- coding: utf-8 -*-
"""安全约束层：夹持力 / 异常接触力 / 关节速度 / 末端高度限幅。

为真机部署做准备：默认全部关闭（SAFETY_ENABLE=0），所有检查直接放行、
不产生任何日志，保证仿真默认行为与时序完全不变；设 SAFETY_ENABLE=1 才生效。

阈值全部在实例化时读环境变量，便于测试覆盖：
  SAFETY_ENABLE            总开关（1=启用，默认 0）
  SAFETY_MAX_GRIP_FORCE    夹持法向力上限（N，默认 40）
  SAFETY_MAX_CONTACT_FORCE 非目标接触力上限（N，默认 80）
  SAFETY_MAX_JOINT_SPEED   关节角速度上限（rad/s，默认 6.0）
  SAFETY_Z_MIN             末端允许最低高度（m，默认 0.02）
  SAFETY_MAX_FT_FORCE      F/T 合力上限（N，默认 60）
  SAFETY_MAX_FT_TORQUE     F/T 合力矩上限（N·m，默认 10）
"""
import os


def _env_float(name, default):
    """读浮点环境变量；缺失或非法时回退默认值。"""
    try:
        return float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return float(default)


def _env_flag(name, default=False):
    """读布尔环境变量：仅 "1" 视为开启。"""
    return os.environ.get(name, "1" if default else "0") == "1"


class SafetyLimits:
    """一整套安全阈值；实例化时从环境变量读取。"""

    def __init__(self):
        self.enabled = _env_flag("SAFETY_ENABLE", False)
        self.max_grip_force = _env_float("SAFETY_MAX_GRIP_FORCE", 40.0)
        self.max_contact_force = _env_float("SAFETY_MAX_CONTACT_FORCE", 80.0)
        self.max_joint_speed = _env_float("SAFETY_MAX_JOINT_SPEED", 6.0)
        self.z_min = _env_float("SAFETY_Z_MIN", 0.02)
        self.max_ft_force = _env_float("SAFETY_MAX_FT_FORCE", 60.0)
        self.max_ft_torque = _env_float("SAFETY_MAX_FT_TORQUE", 10.0)


class SafetyMonitor:
    """安全监控：逐帧/逐阶段检查，超限返回可读中文原因。

    关闭（SAFETY_ENABLE=0）时所有检查直接放行，且不打印任何日志。
    """

    def __init__(self, limits=None):
        self.limits = limits or SafetyLimits()

    @property
    def enabled(self):
        return self.limits.enabled

    def check_grip(self, force):
        """闭合阶段逐帧检查夹持力（N）。

        调用方传的是单侧最大法向力：左右两侧互为作用力/反作用力，相加会把
        同一夹持力重复计一次（见 Gripper.grip_normal_force）。
        """
        if not self.enabled:
            return True, ""
        force = float(force)
        if force > self.limits.max_grip_force:
            return False, (f"夹持力 {force:.1f}N 超过上限 "
                           f"{self.limits.max_grip_force:g}N")
        return True, ""

    def check_wrench(self, wrench):
        """F/T 合力/合力矩过载检查。

        wrench 需提供 force_mag / torque_mag（见 core.force_sensor.Wrench）。
        关闭时直接放行；wrench 为 None 时也放行（传感器不可用）。
        """
        if not self.enabled or wrench is None:
            return True, ""
        if wrench.force_mag > self.limits.max_ft_force:
            return False, (f"F/T 合力 {wrench.force_mag:.1f}N 超过上限 "
                           f"{self.limits.max_ft_force:g}N")
        if wrench.torque_mag > self.limits.max_ft_torque:
            return False, (f"F/T 合力矩 {wrench.torque_mag:.1f}N·m 超过上限 "
                           f"{self.limits.max_ft_torque:g}N·m")
        return True, ""

    def check(self, state):
        """整步检查。

        state 字段按需提供：
          joint_speeds    关节角速度列表（rad/s）
          ee_z            末端高度（m）
          contact_forces  非目标接触法向力列表（N）
          target_forces   目标器械上的接触法向力列表（N）
        """
        if not self.enabled:
            return True, ""
        lim = self.limits

        speeds = state.get("joint_speeds") or ()
        vmax = max((abs(float(v)) for v in speeds), default=0.0)
        # 位置控制的 maxVelocity 本身即等于上限，实测存在微小数值抖动，留 1% 容差
        if vmax > lim.max_joint_speed * 1.01:
            return False, (f"关节速度 {vmax:.2f}rad/s 超过上限 "
                           f"{lim.max_joint_speed:g}rad/s")

        ee_z = state.get("ee_z")
        if ee_z is not None and float(ee_z) < lim.z_min:
            return False, (f"末端高度 {float(ee_z):.3f}m 低于下限 "
                           f"{lim.z_min:g}m")

        contact = sum(abs(float(f)) for f in (state.get("contact_forces") or ()))
        if contact > lim.max_contact_force:
            return False, (f"异常接触力 {contact:.1f}N 超过上限 "
                           f"{lim.max_contact_force:g}N")

        target = sum(abs(float(f)) for f in (state.get("target_forces") or ()))
        if target > lim.max_grip_force:
            return False, (f"目标接触力 {target:.1f}N 超过上限 "
                           f"{lim.max_grip_force:g}N")

        return True, ""
