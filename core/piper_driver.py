#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PiPER 真机驱动层（CAN 总线，依赖 python-can + candleLight）。

对外单位约定：
    关节    度   —— 物理关节角，与上位机显示一致（零位 = 全 0）
    末端    mm / 度
    夹爪    mm   —— 0 全闭，100 全开

安全边界统一在本层负责：
    * 速度硬上限 MAX_SPEED_DEG_S
    * 手册物理限位校验，越界直接拒绝
    * 跟随误差超限 / 硬超时 / Ctrl+C -> 立即急停
    * 所有运动都是 100 Hz 插值下发，不做跳变

典型用法::

    with PiperDriver() as arm:
        arm.enable()
        arm.move_joints([0, 0, 0, 0, 0, 0], speed=3.0)
        arm.gripper_open(50)
        state = arm.read()
"""

import math
import os
import struct
import time

import can

from core import piper_can

# ---- CAN ID ----
CAN_MOTION_CTRL_1 = 0x150      # 急停 / 恢复
CAN_MOTION_CTRL_2 = 0x151      # 控制模式 / 运动模式 / 速度百分比
CAN_JOINT_12 = 0x155
CAN_JOINT_34 = 0x156
CAN_JOINT_56 = 0x157
CAN_GRIPPER_CTRL = 0x159
CAN_ENABLE = 0x471

# 手册物理限位（度）
PHYS_LIMITS = [(-154.0, 154.0), (0.0, 195.0), (-175.0, 0.0),
               (-100.0, 112.0), (-75.0, 75.0), (-170.0, 170.0)]

# 零点标定容差（度）：J2/J3 的标定零点正好压在手册边界上，实测零位
# 会读到 J2≈-2°、J3≈+2°，严格按边界校验会让"回零"永远被拒。
LIMIT_TOL_DEG = 3.0

# 速度硬上限（原先固定 5.0 会把上层 6°/s 静默钳回 5°/s）
MAX_SPEED_DEG_S = float(os.environ.get("PIPER_MAX_SPEED_DEG_S", "8.0"))
CMD_HZ = 100
FOLLOW_ERR_DEG = float(os.environ.get("PIPER_FOLLOW_ERR_DEG", "3.0"))  # 运动跟随误差上限（超限急停）；提速时需相应放宽
SETTLE_TOL_DEG = float(os.environ.get("PIPER_SETTLE_TOL_DEG", "1.0"))  # 收尾到位容差
SETTLE_STABLE = int(os.environ.get("PIPER_SETTLE_STABLE", "3"))  # 连续稳定计数（防单次抖动误判）
MOVE_TIMEOUT_MAX_S = float(os.environ.get("PIPER_MOVE_TIMEOUT_MAX_S", "0") or "0")  # >0 时封顶整段运动超时，防止卡死位空等
LOST_FRAMES_MAX = 10      # 连续无反馈帧上限（100Hz 下约 0.1s）
READY_TTL = 1.0           # 使能/控制模式复检周期（秒）
STEP_HOLD = 0.02          # 上层逐点步进时的末端保压时间
STOP_POLL_S = 0.05        # 运动过程中轮询停止请求的最小间隔
HOME = [0.0] * 6

# 反馈一致性阈值：同一反馈 CAN ID 的相邻两帧，真实运动时单帧变化远小于
# 这些值（100Hz 下 5°/s 只有 0.05°）。若总线上还挂着第二台臂，两台的
# 状态帧会用相同 ID 交替到达，表现为读数逐帧大跳 —— 这里直接报错，
# 避免"拿另一台臂的反馈做跟随误差校验"导致乱动。
FEEDBACK_JUMP_DEG = float(os.environ.get("PIPER_FEEDBACK_JUMP_DEG", "5.0"))  # 关节逐帧跳变上限；同臂重复反馈节点会产生~5°小差，真双机冲突为~99°
FEEDBACK_JUMP_MM = float(os.environ.get("PIPER_FEEDBACK_JUMP_MM", "30.0"))


class PiperError(RuntimeError):
    """驱动层异常（参数非法、状态异常、超时、跟随误差超限等）。"""


class PiperDriver(object):

    def __init__(self, channel=0, bitrate=piper_can.BITRATE,
                 speed_limit=MAX_SPEED_DEG_S, spd_rate=20):
        self.channel = channel
        self.bitrate = bitrate
        self.speed_limit = min(abs(speed_limit), MAX_SPEED_DEG_S)
        self.spd_rate = spd_rate
        self.bus = None
        self._cmd_count = 0
        self._last = None       # 最近一次状态，避免逐点步进时每步阻塞读 0.25s
        self._lost = 0          # 连续收不到反馈帧的计数
        self._ready_ts = 0.0    # 上次 _check_ready 的时刻
        self.stop_check = None  # 可选回调：返回 True 表示用户请求停止
        self._stopped = False
        self._next_stop_poll = 0.0

    # ---------- 生命周期 ----------
    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def open(self, settle=0.4):
        try:
            self.bus = piper_can.open_bus(self.channel, self.bitrate)
        except Exception as exc:
            raise PiperError(f"打开 USB-CAN 失败: {exc}") from exc
        state = piper_can.read_state(self.bus, settle)
        if state.ctrl_mode is None:
            self.close()
            raise PiperError("收不到机械臂反馈帧（检查上电与 CAN 接线）")
        return state

    def close(self):
        """关闭 CAN。

        故意不发失能帧：失能会让六轴卸力、机械臂在重力下下坠，比"保持使能
        停在原位"更危险。要保持位置就保持使能；要断电请直接关 24V。
        """
        if self.bus is not None:
            try:
                self.bus.shutdown()
            finally:
                self.bus = None

    # ---------- 状态 ----------
    def read(self, settle=0.15):
        self._require_open()
        self._last = piper_can.read_state(self.bus, settle)
        self._check_feedback(self._last)
        return self._last

    def _check_feedback(self, state):
        """反馈一致性校验：总线上有两台臂时会交替覆盖同 ID 状态帧。

        单臂正常运动时，相邻反馈帧的关节变化远小于 FEEDBACK_JUMP_DEG；
        超过阈值说明读到的是"另一台臂"的姿态，继续运动既会误判跟随误差，
        也会把指令同时发给两台臂。这里直接报错，要求先做总线隔离。
        """
        if state.joint_jump > FEEDBACK_JUMP_DEG:
            raise PiperError(
                f"关节反馈逐帧跳变 {state.joint_jump:.1f}°"
                f"（J{(state.joint_jump_id or 0) + 1}），"
                f"超过 {FEEDBACK_JUMP_DEG:g}° 上限：疑似同一 CAN 总线上有第二台"
                "机械臂，反馈 ID 冲突（两台臂的关节指令也会被同时执行）。"
                "请为每台臂分配独立总线或独立 CAN ID 后重试")
        if state.gripper_jump > FEEDBACK_JUMP_MM:
            raise PiperError(
                f"夹爪开度逐帧跳变 {state.gripper_jump:.1f}mm，"
                f"超过 {FEEDBACK_JUMP_MM:g}mm 上限：疑似同一 CAN 总线上有第二台"
                "机械臂，反馈 ID 冲突。请先做总线隔离")

    def _pump_checked(self, state, dt):
        """收 dt 秒反馈；连续收不到"状态帧"视为通信中断。

        注意只统计反馈 ID：总线上还有相机/其他设备的帧，若按所有帧计数，
        关节反馈断了也会被别的流量掩盖。
        """
        before = state.feedback_frames
        piper_can.pump(self.bus, state, dt)
        self._check_feedback(state)
        if state.feedback_frames > before:
            self._lost = 0
            self._last = state
            return
        self._lost += 1
        if self._lost >= LOST_FRAMES_MAX:
            raise PiperError(
                f"CAN 反馈中断（连续 {self._lost} 拍收不到状态帧），停止下发")

    def _require_open(self):
        if self.bus is None:
            raise PiperError("CAN 未打开")

    # ---------- 停止 ----------
    def request_stop(self):
        """请求停止当前运动：不再下发新目标，固件保持最后一个目标位置。"""
        self._stopped = True

    def clear_stop(self):
        self._stopped = False
        self._next_stop_poll = 0.0

    def is_stopped(self):
        return self._stopped

    def _poll_stop(self):
        """运动循环内调用；返回 True 表示应停止本次运动。

        软停：停止继续下发目标，固件保持最后一次目标位置。不发送 0x150
        急停帧，避免六轴失能后在重力下下坠。UI 回调按 STOP_POLL_S 节流，
        防止在 250Hz 保持循环里反复刷新界面。
        """
        if self._stopped:
            return True
        if self.stop_check is None:
            return False
        now = time.time()
        if now < self._next_stop_poll:
            return False
        self._next_stop_poll = now + STOP_POLL_S
        try:
            if self.stop_check():
                self._stopped = True
        except Exception as exc:
            print(f"[停止检测] 回调异常，忽略本次: {exc}")
        return self._stopped

    def _check_ready(self, state):
        if state.ctrl_mode != 1:
            raise PiperError(
                f"不在 CAN 控制模式（当前 {piper_can.CTRL_MODE.get(state.ctrl_mode)}）")
        if state.arm_status != 0:
            raise PiperError(
                f"机械臂状态异常: "
                f"{piper_can.ARM_STATUS.get(state.arm_status, state.arm_status)}")
        if not all(f == 1 for f in state.enable_flags()):
            raise PiperError(f"关节未全部使能: {state.enable_flags()}")

    # ---------- 底层发送 ----------
    def _send(self, can_id, data):
        try:
            self.bus.send(can.Message(arbitration_id=can_id, data=data,
                                      is_extended_id=False))
        except (can.CanError, OSError) as exc:
            # USB-CAN 偶发掉线（集线器抖动、主机休眠）：只重开一次总线再重发，
            # 仍失败就抛错让上层急停，不在这里无限重试。
            print(f"[CAN] 发送失败 {type(exc).__name__}: {exc}，尝试重连 ...")
            if not self.reconnect():
                raise PiperError(f"CAN 发送失败且重连失败: {exc}")
            self.bus.send(can.Message(arbitration_id=can_id, data=data,
                                      is_extended_id=False))
        self._cmd_count += 1

    def reconnect(self, attempts=2):
        """重开 CAN 总线。返回是否成功。"""
        for i in range(attempts):
            try:
                if self.bus is not None:
                    try:
                        self.bus.shutdown()
                    except Exception:
                        pass
                    self.bus = None
                self.bus = piper_can.open_bus(self.channel, self.bitrate)
                print(f"[CAN] 重连成功（第 {i + 1} 次尝试，通道 {self.channel}）")
                return True
            except Exception as exc:
                print(f"[CAN] 重连失败（第 {i + 1} 次）: {type(exc).__name__}: {exc}")
                time.sleep(0.5)
        self.bus = None
        return False

    def _send_joints(self, joints_deg):
        vals = [int(round(v * 1000)) for v in joints_deg]
        self._send(CAN_MOTION_CTRL_2,
                   bytes([0x01, 0x01, self.spd_rate, 0x00, 0, 0, 0, 0]))
        self._send(CAN_JOINT_12, struct.pack(">ii", vals[0], vals[1]))
        self._send(CAN_JOINT_34, struct.pack(">ii", vals[2], vals[3]))
        self._send(CAN_JOINT_56, struct.pack(">ii", vals[4], vals[5]))

    def _send_gripper(self, angle_mm, effort_nm=1.0, enable=True, set_zero=False):
        self._send(CAN_GRIPPER_CTRL,
                   struct.pack(">iHBB",
                               int(round(angle_mm * 1000)),
                               int(round(effort_nm * 1000)),
                               0x01 if enable else 0x00,
                               0xAE if set_zero else 0x00))

    # ---------- 无阻塞单帧下发 ----------
    def command_joints(self, joints_deg):
        """下发一次关节目标，不等待（保持类循环使用）。"""
        self._require_open()
        if len(joints_deg) != 6:
            raise PiperError("joints_deg 必须是 6 个关节角")
        self._send_joints([float(v) for v in joints_deg])

    def command_gripper(self, angle_mm, effort_nm=1.0):
        """下发一次夹爪目标，不等待。"""
        self._require_open()
        self._send_gripper(max(0.0, min(100.0, float(angle_mm))), effort_nm)

    def stop_gripper(self):
        """夹爪软停：保持当前开度、effort 归零（电机保持使能，不主动夹紧）。

        使能位必须保持 0x01：PiPER 协议里 gripper_code 0x00 是"失能"，
        夹着器械时发 0x00 会让夹爪松脱，与"保持当前开度"的语义相反。
        effort=0 时外力可以推动手指，无外力时保持开度。
        """
        cur = self._last.gripper_mm if self._last else None
        if cur is None:
            print("[夹爪] 没有开度反馈，跳过软停（固件保持最后一个目标）")
            return self._last
        self._send(CAN_GRIPPER_CTRL, struct.pack(">iHBB",
                    int(round(float(cur) * 1000)), 0, 0x01, 0x00))
        return self.read(0.1)

    def tick(self, joints_deg, angle_mm, state, dt=1 / 240.0, effort_nm=1.0):
        """关节 + 夹爪各下发一帧并收 dt 秒反馈，原地更新 state。

        走 _pump_checked：闭合/保压阶段同样检测反馈中断，不会掉线后继续
        按旧扭矩压夹爪；并按 READY_TTL 周期复检使能/控制模式。
        """
        self._require_open()
        if self._poll_stop():
            return state
        if time.time() - self._ready_ts > READY_TTL:
            self._check_ready(state)
            self._ready_ts = time.time()
        self.command_joints(joints_deg)
        self.command_gripper(angle_mm, effort_nm)
        self._pump_checked(state, dt)

    # ---------- 使能 / 急停 ----------
    def enable(self, times=20):
        """六轴使能；官方 motor_num=7 表示全部电机，enable_flag=0x02。

        逐帧发送并周期性复读，六轴全部使能就提前结束。
        """
        self._require_open()
        state = self.read(0.2)
        for i in range(times):
            if all(f == 1 for f in state.enable_flags()):
                break
            self._send(CAN_ENABLE, bytes([0x07, 0x02, 0, 0, 0, 0, 0, 0]))
            time.sleep(0.02)
            if i % 5 == 4:
                state = self.read(0.12)
        return self.read(0.3)

    def disable(self, times=3):
        self._require_open()
        for _ in range(times):
            self._send(CAN_ENABLE, bytes([0xFF, 0x01, 0, 0, 0, 0, 0, 0]))
            time.sleep(0.05)

    def estop(self):
        """快速急停 (0x150 0x01)。

        官方定义下急停会让六轴失能，机械臂会在重力下掉落；实测恢复急停
        后六轴也需要重新使能。它只用于真正要立即卸力的场合，普通参数
        错误或到位误差不得调用。
        """
        if self.bus is None:
            return
        failed = None
        for _ in range(3):
            try:
                self._send(CAN_MOTION_CTRL_1, bytes([0x01, 0, 0, 0, 0, 0, 0, 0]))
            except Exception as exc:
                failed = exc
            time.sleep(0.02)
        if failed is not None:
            print(f"[急停] 快速停止帧发送失败: {failed} —— 请立即关闭 24V 电源")
        else:
            print("[急停] 已发送快速停止帧 (0x150)")

    def clear_estop(self, times=3):
        self._require_open()
        for _ in range(times):
            self._send(CAN_MOTION_CTRL_1, bytes([0x02, 0, 0, 0, 0, 0, 0, 0]))
            time.sleep(0.05)

    # ---------- 运动 ----------
    @staticmethod
    def _check_limits(goal_deg):
        """校验目标关节角；允许 ±LIMIT_TOL_DEG 的零点标定容差。"""
        for i in range(6):
            lo, hi = PHYS_LIMITS[i]
            if not lo - LIMIT_TOL_DEG <= goal_deg[i] <= hi + LIMIT_TOL_DEG:
                raise PiperError(
                    f"J{i + 1} 目标 {goal_deg[i]:.3f}° 超出物理限位 [{lo}, {hi}]"
                    f"（已含 ±{LIMIT_TOL_DEG:.0f}° 零点容差）")

    @staticmethod
    def _trapezoid_t(k, steps):
        """把线性进度 k/steps 映射成梯形速度曲线的关节插值参数。

        1/3 加速（起始/结束速度为零）+ 1/3 匀速 + 1/3 减速。
        积分保证全程 t ∈ [0, 1]，cmd = start + (goal - start) * t 即梯形。
        """
        t = k / max(1, steps)
        # 归一化峰值速度 1.5、加速度 4.5：三段积分分别为
        # 0.25、0.50、0.25，连接处位置和速度都连续，终点严格为 1。
        if t <= 1.0 / 3.0:
            return 2.25 * t * t
        elif t <= 2.0 / 3.0:
            return 0.25 + 1.5 * (t - 1.0 / 3.0)
        d = t - 2.0 / 3.0
        return 0.75 + 1.5 * d - 2.25 * d * d

    def move_joints(self, target_deg, speed=None, hold=0.6, timeout=None,
                    refresh=True, verify=True):
        """关节空间运动到目标（度）。返回运动结束后的状态。

        speed 是峰值关节速度上限（°/s）；梯形曲线峰值为平均速度的 1.5 倍，
        因此步数按 1.5*speed 计算，保证任意时刻都不超过 speed。

        refresh=False 时复用上一次状态、跳过阻塞读，使能/模式按 READY_TTL 周期复检。
        上层逐点步进用 refresh=False + 小 hold，避免每个插值点都停顿 0.25s。
        """
        self._require_open()
        speed = min(abs(speed if speed is not None else self.speed_limit),
                    self.speed_limit)
        if speed <= 0:
            raise PiperError("speed 必须 > 0")
        if len(target_deg) != 6:
            raise PiperError("target_deg 必须是 6 个关节角")

        if refresh or self._last is None:
            state = self.read(0.25)
        else:
            state = self._last
        if refresh or time.time() - self._ready_ts > READY_TTL:
            self._check_ready(state)
            self._ready_ts = time.time()

        if any(v is None for v in state.joints):
            raise PiperError("关节反馈不完整（存在 None），拒绝下发")
        start = list(state.joints)
        goal = [float(v) for v in target_deg]
        self._check_limits(goal)

        span = max(abs(goal[i] - start[i]) for i in range(6))
        duration = span / speed
        if timeout is None:
            timeout = 3 * duration + 10
            if MOVE_TIMEOUT_MAX_S > 0:
                timeout = min(timeout, MOVE_TIMEOUT_MAX_S)
        deadline = time.time() + timeout
        dt = 1.0 / CMD_HZ
        # 梯形曲线归一化峰值速度为 1.5，步数按峰值反算并向上取整，
        # 确保每条指令的关节速度都不超过 speed（speed 即硬上限）。
        steps = max(1, int(math.ceil(1.5 * span / (speed * dt))))

        try:
            for k in range(steps + 1):
                if time.time() > deadline:
                    raise PiperError("运动超时")
                if self._poll_stop():
                    print("[停止] 收到停止请求，保持最后一个目标位置")
                    return state
                t = self._trapezoid_t(k, steps)
                cmd = [start[i] + (goal[i] - start[i]) * t for i in range(6)]
                self._send_joints(cmd)
                self._pump_checked(state, dt)
                if all(v is not None for v in state.joints):
                    err = max(abs(state.joints[i] - cmd[i]) for i in range(6))
                    if err > FOLLOW_ERR_DEG:
                        raise PiperError(f"跟随误差 {err:.2f}° 超限")
            end = time.time() + hold
            while time.time() < end and time.time() < deadline:
                if self._poll_stop():
                    print("[停止] 收到停止请求，保持最后一个目标位置")
                    return state
                self._send_joints(goal)
                self._pump_checked(state, dt)
            # 收尾阶段：hold 后再读 SETTLE_STABLE 帧，全部误差 < SETTLE_TOL_DEG
            # 才算到位（防单次反馈抖动误判；experience 1 的 stable>=3 策略）
            if verify and not self._stopped:
                stable = 0
                while time.time() < deadline:
                    self._send_joints(goal)
                    self._pump_checked(state, dt)
                    errs = [abs(state.joints[i] - goal[i]) for i in range(6)
                            if state.joints[i] is not None]
                    if errs and max(errs) <= SETTLE_TOL_DEG:
                        stable += 1
                        if stable >= SETTLE_STABLE:
                            break
                    else:
                        stable = 0
                    if self._poll_stop():
                        print("[停止] 收尾稳定阶段收到停止请求")
                        return state
                else:
                    errs = [abs(state.joints[i] - goal[i]) for i in range(6)
                            if state.joints[i] is not None]
                    if errs and max(errs) > SETTLE_TOL_DEG:
                        raise PiperError(
                            f"到位误差 {max(errs):.2f}° 超过 {SETTLE_TOL_DEG}°"
                            f"（稳定计数 {stable}/{SETTLE_STABLE}）")
        except KeyboardInterrupt:
            # 不在这里发 0x150：急停会让六轴失能、机械臂在重力下掉落。
            # 停止下发后固件会保持在最后一个目标点，这才是可预期的安全停止。
            print("[停止] 已停止下发关节目标，机械臂保持最后一个目标位置")
            raise
        except PiperError:
            print("[停止] 运动异常，已停止下发关节目标，机械臂保持最后一个目标位置")
            raise
        return state

    def move_joint(self, index, delta_deg, speed=None, **kw):
        """单关节相对运动（index 从 0 开始，其余关节锁定在当前位置）。"""
        if not 0 <= index < 6:
            raise PiperError(f"关节序号越界: {index}（应为 0~5）")
        state = self.read(0.25)
        if any(v is None for v in state.joints):
            raise PiperError(f"关节反馈不完整 {state.joints}，拒绝相对运动")
        target = list(state.joints)
        target[index] += float(delta_deg)
        return self.move_joints(target, speed=speed, **kw)

    def go_home(self, speed=None, **kw):
        return self.move_joints(list(HOME), speed=speed, **kw)

    # ---------- 夹爪 ----------
    def set_gripper(self, angle_mm, effort_nm=1.0, hold=0.5, timeout=None,
                    speed_mm_s=20.0):
        """夹爪行程控制（mm）。0 全闭，100 全开。"""
        self._require_open()
        angle_mm = max(0.0, min(100.0, float(angle_mm)))
        state = self.read(0.2)
        if state.gripper_mm is None:
            # 反馈缺失时绝不能假定为 0：实际张开时若按 0 起算，第一帧就是全闭命令
            raise PiperError("读不到夹爪开度反馈，拒绝下发")
        start = float(state.gripper_mm)
        span = abs(angle_mm - start)
        duration = span / speed_mm_s
        if timeout is None:
            timeout = duration + 10
        deadline = time.time() + timeout
        dt = 1.0 / CMD_HZ
        steps = max(1, int(duration / dt))
        try:
            for k in range(steps + 1):
                if time.time() > deadline:
                    raise PiperError("夹爪运动超时")
                if self._poll_stop():
                    print("[停止] 收到停止请求，夹爪保持当前开度")
                    self._last = state
                    return state
                self._send_gripper(start + (angle_mm - start) * k / steps, effort_nm)
                self._pump_checked(state, dt)
            end = time.time() + hold
            while time.time() < end:
                if self._poll_stop():
                    print("[停止] 收到停止请求，夹爪保持当前开度")
                    self._last = state
                    return state
                self._send_gripper(angle_mm, effort_nm)
                self._pump_checked(state, dt)
        except KeyboardInterrupt:
            print("[急停] 用户中断夹爪运动")
            raise
        except PiperError:
            print("[急停] 夹爪运动异常，停止下发")
            raise
        self._last = state
        return state

    def gripper_open(self, mm=100.0, **kw):
        return self.set_gripper(mm, **kw)

    def gripper_close(self, **kw):
        return self.set_gripper(0.0, **kw)
