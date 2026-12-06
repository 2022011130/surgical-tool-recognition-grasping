#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""执行层后端抽象：仿真 / 真机两套实现，供 demo 共用同一套抓取流程。

约定：
    * 关节角一律用弧度（与 PyBullet 一致）
    * 夹爪命令一律用 Gripper.command_to_opening() 能解释的 open_length
    * 动作接口语义与 demo 原 step_to_joints / move_to_joints 完全一致，
      所以换后端不改变上层流程

SimBackend   : PyBullet 直接 reset + step，接触力可用
RealBackend  : 通过 PiperDriver 走 CAN；同时维护一台 PyBullet "数字孪生"
               镜像（只同步关节、不推进物理），这样 FK/IK 与仿真同一套惯
               例，无需另外推导末端坐标系。真机没有接触力，返回 None。
"""

import math
import os
import time

import pybullet as p

from core.grasp_api import PiperGripper


class ArmBackend(object):
    """执行层接口。子类至少要覆盖运动与夹爪。"""

    is_real = False
    supports_contact = False
    name = "abstract"

    def __init__(self, robot=None, gripper=None, on_safety=None):
        self.robot = robot
        self.gripper = gripper
        self.on_safety = on_safety
        self._stop_check = None    # 可选回调：返回 True 表示用户请求停止
        self._stopped = False
        self._next_stop_poll = 0.0

    # ---- 停止 ----
    def set_stop_check(self, fn):
        """注册停止检测回调；运动循环内按 20Hz 轮询，返回 True 即停止。"""
        self._stop_check = fn

    def request_stop(self):
        """请求停止当前动作（软停：不再下发新目标，保持最后位置）。"""
        self._stopped = True

    def clear_stop(self):
        """开始新动作前清除停止状态。"""
        self._stopped = False
        self._next_stop_poll = 0.0

    def is_stopped(self):
        return self._stopped

    def estop(self):
        """默认按软停处理；真机后端覆盖为硬件急停。"""
        self.request_stop()

    def _poll_stop(self):
        if self._stopped:
            return True
        if self._stop_check is None:
            return False
        now = time.time()
        if now < self._next_stop_poll:
            return False
        self._next_stop_poll = now + 0.05
        try:
            if self._stop_check():
                self._stopped = True
        except Exception as exc:
            print(f"[停止检测] 回调异常，忽略本次: {exc}")
        return self._stopped

    # ---- 状态 ----
    def joint_states(self):
        raise NotImplementedError

    def ee_pose(self):
        """返回 (位置[m], 四元数)。"""
        raise NotImplementedError

    # ---- 运动 ----
    def snap_joints(self, target_joints, gripper_cmd):
        """直接到位（不经插值），用于张爪/换点等无碰撞风险的快速定位。"""
        raise NotImplementedError

    def move_joints(self, target_joints, gripper_cmd, interp_steps=80,
                    settle_steps=40, on_step=None):
        """插值运动到目标关节角。on_step(cur, gripper_cmd) 供示教录制逐步采样。"""
        raise NotImplementedError

    # ---- 夹爪 ----
    def set_gripper(self, gripper_cmd, reset=True):
        raise NotImplementedError

    def grip_feedback(self):
        """夹爪反馈 dict（扭矩 N·m / 实际开度 mm）；不支持时 None。"""
        return None

    def hold_step(self, target_joints, gripper_cmd, force=3000, max_velocity=1.0):
        """关节保持在 target_joints，同时更新夹爪命令并推进一拍。"""
        raise NotImplementedError

    # ---- 接触 ----
    def contact_sides(self, tool_id):
        """返回 (左接触数, 右接触数, 左法向合力, 右法向合力)；不支持时 None。"""
        return None

    def contact_detail(self, tool_id):
        """接触明细（每行一条，供日志打印）；无明细返回空列表。"""
        return []


class SimBackend(ArmBackend):
    """PyBullet 仿真后端：行为与重构前的 demo 完全一致。"""

    name = "sim"
    # 仿真用 resetJointState 直接摆位，没有真实速度反馈；用位移/时间差推算时，
    # 收臂这类大范围安装动作会被放大成 12rad/s 的假高速，误触发安全停机。
    # 这里按电机指令上限封顶：物理上不可能超过它，估算值只用于发现异常。
    MAX_REPORTED_SPEED = 6.0

    def __init__(self, robot, gripper, on_safety=None):
        super().__init__(robot, gripper, on_safety)
        self.supports_contact = True

    def joint_states(self):
        return [p.getJointState(self.robot.id, j)[0]
                for j in self.robot.arm_controllable_joints]

    def ee_pose(self):
        pos, orn = p.getLinkState(self.robot.id, self.robot.eef_id,
                                  computeForwardKinematics=1)[:2]
        return list(pos), list(orn)

    def set_gripper(self, gripper_cmd, reset=True):
        if self._poll_stop():
            return
        if reset:
            self.gripper.reset_joints(self.robot.id, gripper_cmd)
        else:
            self.gripper.hold(self.robot.id, gripper_cmd)

    def hold_step(self, target_joints, gripper_cmd, force=3000, max_velocity=1.0):
        """闭合/保持阶段的一拍：夹爪走到命令值，手臂锁定，推进 1/240s。"""
        if self._poll_stop():
            return
        self.set_gripper(gripper_cmd, reset=False)
        for j, jid in enumerate(self.robot.arm_controllable_joints):
            p.setJointMotorControl2(self.robot.id, jid, p.POSITION_CONTROL,
                                    target_joints[j], force=force,
                                    maxVelocity=max_velocity)
        p.stepSimulation()
        time.sleep(1 / 240.)

    def snap_joints(self, target_joints, gripper_cmd):
        if self._poll_stop():
            return
        previous = self.joint_states()
        # 仅安全验收修正重置后的旧电机目标，避免下一物理步反向冲击；
        # 默认仿真保持历史轨迹，不让安全专项修复改变规则/BC对照分布。
        sync_motors = os.environ.get("SAFETY_ENABLE") == "1"
        for j, jid in enumerate(self.robot.arm_controllable_joints):
            p.resetJointState(self.robot.id, jid, target_joints[j], targetVelocity=0)
            if sync_motors:
                p.setJointMotorControl2(self.robot.id, jid, p.POSITION_CONTROL,
                                        target_joints[j], force=2000, maxVelocity=6.0)
        self.set_gripper(gripper_cmd, reset=True)
        p.stepSimulation()
        dt = p.getPhysicsEngineParameters().get("fixedTimeStep", 1 / 240.) or 1 / 240.
        speeds = [min(abs(cur - prev) / dt, self.MAX_REPORTED_SPEED)
                  for cur, prev in zip(target_joints, previous)]
        if self.on_safety:
            self.on_safety(speeds)
        time.sleep(1 / 240.)

    def move_joints(self, target_joints, gripper_cmd, interp_steps=80,
                    settle_steps=40, on_step=None):
        if self._poll_stop():
            return
        start = self.joint_states()
        total = interp_steps + settle_steps
        for i in range(total):
            if self._poll_stop():
                return
            if i < interp_steps:
                t = i / interp_steps
                s = t * t * (3 - 2 * t)
                cur = [start[j] + (target_joints[j] - start[j]) * s for j in range(6)]
            else:
                cur = target_joints
            if on_step is not None:
                on_step(cur, gripper_cmd)
            previous = self.joint_states()
            for j, jid in enumerate(self.robot.arm_controllable_joints):
                p.resetJointState(self.robot.id, jid, cur[j], targetVelocity=0)
                p.setJointMotorControl2(self.robot.id, jid, p.POSITION_CONTROL, cur[j],
                                        force=2000, maxVelocity=6.0)
            self.set_gripper(gripper_cmd, reset=True)
            p.stepSimulation()
            dt = (p.getPhysicsEngineParameters().get("fixedTimeStep", 1 / 240.)
                  or 1 / 240.)
            speeds = [min(abs(cur[j] - previous[j]) / dt, self.MAX_REPORTED_SPEED)
                      for j in range(6)]
            if self.on_safety:
                self.on_safety(speeds)
            time.sleep(1 / 240.)

    def contact_sides(self, tool_id):
        contacts = p.getContactPoints(self.robot.id, tool_id) or []
        l_cnt = r_cnt = 0
        l_force = r_force = 0.0
        for c in contacts:
            side = self.gripper.side_of(c[3])
            if side == "left":
                l_cnt += 1
                l_force += c[9]
            elif side == "right":
                r_cnt += 1
                r_force += c[9]
        return l_cnt, r_cnt, l_force, r_force

    def contact_detail(self, tool_id):
        rows = []
        for c in p.getContactPoints(self.robot.id, tool_id) or []:
            link, normal, lat1, lat2, dist, cpos = c[3], c[9], c[10], c[12], c[8], c[5]
            side = {"left": "左", "right": "右"}.get(self.gripper.side_of(link),
                                                    "其他")
            rows.append(f"      {side} link={link} 法向力={normal:.3f}N "
                        f"切向=({lat1:.3f},{lat2:.3f})N "
                        f"穿透={-dist * 1000:.2f}mm z={cpos[2]:.4f}")
        return rows


class RealBackend(ArmBackend):
    """PiPER 真机后端：CAN 执行 + PyBullet 数字孪生镜像。

    mirror_robot 必须是一个已加载 piper.urdf 的 RobotBase（DIRECT 模式），
    只用于 FK/IK 与关节读数回填，不推进物理。
    """

    name = "real"
    is_real = True
    supports_contact = False

    # 夹爪标定值（scripts/real/piper_gripper_calib.py 实测，PiPER 平行夹爪）
    #   空载自由闭合 100Hz 扭矩 |N·m|：p50 0.09 / p99 0.19 / max 0.22
    #   夹住 9mm 杆：effort 0.3 峰值 0.32，effort 0.5 峰值 0.53，停位 8.0~8.2mm
    #   空载可合到 0.2mm（机械零位偏置）
    # 说明：扭矩只在"运动瞬间"出现 0.15~0.22 的尖峰；夹住后静态保压时扭矩回落到
    #       约 0.001~0.008（目标已达成就不再出力），所以阈值 0.30 只用于识别
    #       "正在被顶住"的状态，判定是否夹住还必须同时看开度没有合到底。
    GRIP_TOUCH_TORQUE_NM = float(os.environ.get("PIPER_TOUCH_TORQUE_NM", "0.30"))
    GRIP_TORQUE_LIMIT_NM = float(os.environ.get("PIPER_TORQUE_LIMIT_NM", "0.65"))
    GRASP_EFFORT_NM = float(os.environ.get("PIPER_GRASP_EFFORT_NM", "0.50"))

    def __init__(self, driver, mirror_robot, gripper=None, speed=5.0,
                 on_safety=None):
        # 真机运动必须显式开启守卫：不依赖建场景阶段的检查，
        # 任何直接构造 RealBackend 的代码在这里就会失败。
        if os.environ.get("REAL_GRASP_ENABLE") != "1":
            raise RuntimeError(
                "真机后端需要 REAL_GRASP_ENABLE=1 才能启用（防止误驱动真实机械臂）")
        super().__init__(mirror_robot, gripper or PiperGripper(), on_safety)
        self.driver = driver
        self.speed = speed
        self._last = driver.read(0.3)

        # ---- 末端 Z 高度安全门 ----
        # 真机在运动前预检"目标关节角对应的末端高度"是否低于下限，
        # 防止 send 命令到桌面下、撞桌底等危险动作。
        # 默认开启；上层特殊情况下（如标定、急停后复位）可通过
        # backend.check_ee_on_move = False 临时关闭。
        self.check_ee_on_move = True
        self.ee_z_lower = float(os.environ.get("SAFETY_Z_MIN", "0.02"))
        # hold_step 目标关节角在闭合/保持阶段全程不变，只预检一次即可
        self._hold_step_prechecked = False

    # ---- 停止（真机：回调挂到驱动层，让驱动插值循环也能感知） ----
    def set_stop_check(self, fn):
        self._stop_check = fn
        self.driver.stop_check = fn

    def request_stop(self):
        self._stopped = True
        self.driver.request_stop()

    def clear_stop(self):
        self._stopped = False
        self.driver.clear_stop()
        self._next_stop_poll = 0.0

    def is_stopped(self):
        return self._stopped or self.driver.is_stopped()

    def _poll_stop(self):
        if self.driver._poll_stop():
            self._stopped = True
        return self._stopped

    def estop(self):
        """硬件急停：立即发送 0x150，六轴失能。

        与软停不同，急停后机械臂会卸力；只在真正危险时使用。
        """
        self._stopped = True
        self.driver.estop()

    # ---- 状态 ----
    def _to_urdf(self, phys_rad):
        """真机物理关节角(rad) -> URDF 关节角（PiPER 有 DH offset）。"""
        if hasattr(self.robot, "physical_q_to_urdf"):
            return self.robot.physical_q_to_urdf(phys_rad)
        return list(phys_rad)

    def _to_phys(self, q_rad):
        """URDF 关节角 -> 真机物理关节角(rad)。"""
        if hasattr(self.robot, "urdf_q_to_physical"):
            return self.robot.urdf_q_to_physical(q_rad)
        return list(q_rad)

    def _sync_mirror(self, state):
        # 反馈可能不完整（个别关节 None）：此时保持孪生原状，避免 radians(None) 崩溃
        if any(v is None for v in state.joints):
            return
        q = self._to_urdf([math.radians(v) for v in state.joints])
        for i, jid in enumerate(self.robot.arm_controllable_joints):
            p.resetJointState(self.robot.id, jid, q[i], targetVelocity=0)
        # 夹爪同步：否则孪生夹爪永远停在初始开度，界面/垫间距读数不可信
        mm = getattr(state, "gripper_mm", None)
        if mm is not None and hasattr(self.gripper, "reset_joints"):
            cmd = max(0.0, min(self.gripper.max_opening, mm / 1000.0))
            self.gripper.reset_joints(self.robot.id, cmd)

    def joint_states(self):
        self._last = self.driver.read(0.05)
        self._sync_mirror(self._last)
        return self._to_urdf([math.radians(v) for v in self._last.joints])

    def ee_pose(self):
        pos, orn = p.getLinkState(self.robot.id, self.robot.eef_id,
                                  computeForwardKinematics=1)[:2]
        return list(pos), list(orn)

    def _urdf_now(self):
        return self._to_urdf([math.radians(v) for v in self._last.joints])

    def _notify_safety(self, prev, cur, elapsed):
        """把实测关节速度交给安全门。

        真机没有逐帧速度反馈，只能用"位移/耗时"近似；安全门的速度项因此
        偏保守（整段平均速度），但至少不会像之前那样完全不执行。
        """
        if self.on_safety is None or elapsed <= 1e-6:
            return
        self.on_safety([(b - a) / elapsed for a, b in zip(prev, cur)])

    # ---- 末端 Z 预检 ----
    def _ee_z_from_deg(self, joints_deg):
        """把一组真机物理关节角(°)同步到孪生，返回末端 Z 高度(m)。"""
        urdf = self._to_urdf([math.radians(v) for v in joints_deg])
        for i, jid in enumerate(self.robot.arm_controllable_joints):
            p.resetJointState(self.robot.id, jid, urdf[i], targetVelocity=0)
        return float(p.getLinkState(self.robot.id, self.robot.eef_id,
                                    computeForwardKinematics=1)[0][2])

    def _precheck_ee_z(self, target_deg, label="运动"):
        """预检目标关节角对应的末端 Z 高度，低于 ee_z_lower 直接抛 RuntimeError。"""
        if not self.check_ee_on_move:
            return
        ee_z = self._ee_z_from_deg(target_deg)
        if ee_z < self.ee_z_lower:
            raise RuntimeError(
                f"[安全门] 真机 {label} 预检：末端 Z={ee_z:.3f}m 低于下限 "
                f"{self.ee_z_lower:.3f}m，拒绝执行。"
                f" 目标关节角(°)={[round(v, 1) for v in target_deg]}")

    # ---- 运动 ----
    def _exec(self, target_joints, gripper_cmd, speed=None, hold=0.35):
        prev = self._urdf_now()
        t0 = time.time()
        phys = self._to_phys(target_joints)
        deg = [math.degrees(v) for v in phys]
        self._precheck_ee_z(deg, "_exec")
        self._hold_step_prechecked = False  # 新运动序列开始，重置 hold_step 预检标记
        self._last = self.driver.move_joints(deg, speed=speed or self.speed,
                                             hold=hold)
        self._sync_mirror(self._last)
        self._notify_safety(prev, self._urdf_now(), time.time() - t0)
        self.set_gripper(gripper_cmd, reset=True)

    def snap_joints(self, target_joints, gripper_cmd):
        """上层逐点步进：不阻塞重读、不做长保压。

        仿真里 snap_joints 只是 resetJointState 一拍；真机若照搬 move_joints
        （0.25s 读 + 0.35s hold），下降段 150 步就要 90s 且每步一顿。
        这里复用驱动层插值，只把状态刷新改为短保压 + 周期复检。
        """
        prev = self._urdf_now()
        t0 = time.time()
        deg = [math.degrees(v) for v in self._to_phys(target_joints)]
        self._precheck_ee_z(deg, "snap_joints")
        self._hold_step_prechecked = False
        # verify=False：逐点步进时不在每小步原地等待到位。若在桌面受阻，
        # verify=True 会每步反复下发目标~10s（持续顶桌）；改为由上层
        # grasp_pipeline 的真机下降守卫判定"关节不再变化"后立即中止。
        self._last = self.driver.move_joints(deg, speed=self.speed,
                                             hold=0.02, refresh=False,
                                             verify=False)
        self._sync_mirror(self._last)
        self._notify_safety(prev, self._urdf_now(), time.time() - t0)
        self.set_gripper(gripper_cmd, reset=True)

    def move_joints(self, target_joints, gripper_cmd, interp_steps=80,
                    settle_steps=40, on_step=None):
        # 真机由驱动层自己按速度做插值，忽略 interp_steps；录制只记一次目标
        if on_step is not None:
            on_step(target_joints, gripper_cmd)
        self._exec(target_joints, gripper_cmd)

    # ---- 夹爪 ----
    def set_gripper(self, gripper_cmd, reset=True):
        if self._poll_stop():
            return
        target_mm = self.gripper.command_to_opening(gripper_cmd) * 1000.0
        actual = self._last.gripper_mm
        if not reset or (actual is not None and abs(target_mm - actual) < 0.5):
            # 闭合/保持阶段：只下发目标，不阻塞，由调用方循环节奏推进
            self.driver.command_gripper(target_mm, self.GRASP_EFFORT_NM)
            return
        self._last = self.driver.set_gripper(target_mm, effort_nm=self.GRASP_EFFORT_NM,
                                             hold=0.05)

    def stop_gripper(self):
        """夹爪软停：保持当前开度但归零 effort（真机后端独有）。"""
        self._last = self.driver.stop_gripper()
        self._sync_mirror(self._last)

    def grip_feedback(self):
        # _last 由 hold_step/read 持续刷新，这里不再额外读一次 CAN
        return {"torque_nm": self._last.gripper_torque,
                "opening_mm": self._last.gripper_mm}

    def hold_step(self, target_joints, gripper_cmd, force=3000, max_velocity=1.0):
        if self._poll_stop():
            return
        opening_mm = self.gripper.command_to_opening(gripper_cmd) * 1000.0
        deg = [math.degrees(v) for v in self._to_phys(target_joints)]
        # hold_step 的 target_joints 在闭合/保持阶段全程不变，只预检一次
        if not self._hold_step_prechecked:
            self._precheck_ee_z(deg, "hold_step")
            self._hold_step_prechecked = True
        self.driver.tick(deg, opening_mm, self._last, dt=1 / 240.,
                         effort_nm=self.GRASP_EFFORT_NM)
        self._sync_mirror(self._last)

    def contact_sides(self, tool_id):
        """真机无接触力传感器，无法分辨左右两侧是否都接触。

        返回 None 表示"不可用"，由上层改用夹爪扭矩 + 开度判定力闭合。
        不能用扭矩伪造 (1, 1)：单侧夹住、夹到桌面、手指顶到机械限位时
        扭矩同样会过阈值，会把失败判成成功。
        """
        return None

    def contact_detail(self, tool_id):
        fb = self.grip_feedback() or {}
        torque = fb.get("torque_nm")
        opening = fb.get("opening_mm")
        return ["      真机无接触力传感器：扭矩=%sN·m 开度=%smm"
                % ("?" if torque is None else "%.3f" % torque,
                   "?" if opening is None else "%.2f" % opening)]


def make_backend(kind="sim", **kw):
    kind = (kind or "sim").lower()
    if kind in ("sim", "simulation"):
        return SimBackend(**kw)
    if kind in ("real", "piper", "can"):
        return RealBackend(**kw)
    raise ValueError(f"未知后端: {kind}，可选 sim / real")
