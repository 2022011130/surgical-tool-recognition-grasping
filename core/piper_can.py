#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PiPER CAN 反馈解析（只读，不含任何发送代码）。

协议依据官方 piper_sdk 0.6.2 的 msg_v2：
  0x2A1 状态(6×uint8 + uint16 err)
  0x2A2 X,Y     0x2A3 Z,RX     0x2A4 RY,RZ
  0x2A5 J1,J2   0x2A6 J3,J4   0x2A7 J5,J6
  0x2A8 夹爪: int32 行程(0.001mm), int16 扭矩(0.001N·m), uint8 状态码
全部整数为大端；角度 0.001°，位置 0.001 mm。
"""

import os
import time

import can

BITRATE = 1_000_000

# 离群帧剔除：同一总线上同一台臂存在"重复反馈节点"，会偶发偏移 ~5° 的帧。
# 相邻帧变化超过该值且"连续不足 3 帧"时视为离群帧跳过（保留上一有效值）；
# 连续 ≥3 帧都偏大则视为真实变化（如真实双机冲突会持续偏离，仍会被检出）。
# 设为 0 可关闭该功能。
REJECT_JUMP_DEG = float(os.environ.get("PIPER_REJECT_JUMP_DEG", "8.0"))
# 需连续偏离多少帧才认定"真实变化"。同总线的幽灵节点会成串复读旧位姿，
# 取 8 帧（~80ms@100Hz）可滤掉；真实运动每帧变化远小于 REJECT_JUMP_DEG。
REJECT_FRAMES = max(1, int(os.environ.get("PIPER_REJECT_FRAMES", "8")))
# 夹爪同样做离群帧剔除：正常 100Hz 反馈下每帧变化远小于 15mm，出现 ~20mm
# 单帧跳变多半是反馈丢帧/重复节点；连续 ≥REJECT_FRAMES 帧才接受新值。
REJECT_JUMP_MM = float(os.environ.get("PIPER_REJECT_JUMP_MM", "15.0"))

CAN_STATUS = 0x2A1
CAN_POSE_XY = 0x2A2
CAN_POSE_ZRX = 0x2A3
CAN_POSE_RYRZ = 0x2A4
CAN_JOINT_12 = 0x2A5
CAN_JOINT_34 = 0x2A6
CAN_JOINT_56 = 0x2A7
CAN_GRIPPER = 0x2A8
CAN_MOTOR_LOW_1 = 0x261   # 驱动器低速信息，0x261~0x266 对应关节 1~6
CAN_MOTOR_LOW_6 = 0x266

CTRL_MODE = {0: "待机", 1: "CAN控制", 2: "示教", 3: "以太网",
             4: "WiFi", 5: "遥控", 6: "联动示教输入", 7: "离线轨迹"}
ARM_STATUS = {0: "正常", 1: "急停", 2: "无解", 3: "奇异点", 4: "目标角度超限",
              5: "关节通信异常", 6: "关节抱闸未打开", 7: "发生碰撞",
              8: "拖动示教超速", 9: "关节状态异常", 0x0A: "其他错误",
              0x0E: "主控过温", 0x0F: "泄放电阻过温"}
MOTION_STATUS = {0: "已到目标点", 1: "未到目标点"}
MODE_FEED = {0: "MOVE_P", 1: "MOVE_J", 2: "MOVE_L", 3: "MOVE_C",
             4: "MOVE_M", 5: "MOVE_CPV"}

GRIPPER_BITS = [
    (0, "电压过低"), (1, "电机过温"), (2, "过流"), (3, "驱动过温"),
    (4, "传感器异常"), (5, "驱动错误"), (6, "已使能"), (7, "已回零"),
]


def _i32(data, i):
    return int.from_bytes(data[i:i + 4], "big", signed=True)


def _i16(data, i):
    return int.from_bytes(data[i:i + 2], "big", signed=True)


class PiperState(object):
    """一次快照：关节(度) / 末端(mm,度) / 夹爪(mm) / 状态码。"""

    def __init__(self):
        self.ctrl_mode = None
        self.arm_status = None
        self.mode_feed = None
        self.teach_status = None
        self.motion_status = None
        self.err_code = None
        self.joints = [None] * 6          # 度
        self.pose = [None] * 6            # X,Y,Z (mm), RX,RY,RZ (度)
        self.gripper_mm = None
        self.gripper_torque = None        # N·m
        self.gripper_status = None        # uint8 原始状态码
        self.motor_voltage = [None] * 6   # V
        self.motor_foc_temp = [None] * 6  # ℃
        self.motor_temp = [None] * 6      # ℃
        self.motor_status = [None] * 6    # uint8 状态码
        self.frames = 0                   # 所有收到的帧（含非反馈 ID）
        self.feedback_frames = 0          # 仅机械臂反馈帧，用于判断通信是否中断
        # 同一反馈 ID 相邻两帧的最大变化：同总线上多台臂会交替覆盖状态帧，
        # 表现为关节/夹爪读数逐帧大幅跳变（见 piper_driver._check_feedback）。
        self.joint_jump = 0.0             # 度
        self.joint_jump_id = None         # 发生跳变的关节序号 0~5
        self.gripper_jump = 0.0           # mm
        self._reject_run = [0] * 6        # 每个关节连续离群帧计数（见 _set_joint_pair）
        self._reject_run_g = 0            # 夹爪连续离群帧计数

    def _set_joint_pair(self, i, v0, v1):
        """写入一对关节角，同时记录同 ID 相邻帧的跳变幅度。

        离群帧剔除：同臂重复反馈节点的偶发偏移帧（连续 <3 帧）被跳过，
        不写入 joints、也不计入 joint_jump，避免误判"第二台臂"；
        连续 ≥3 帧偏离则视为真实变化照常写入（真实冲突仍可检出）。
        """
        for k, v in enumerate((v0, v1)):
            idx = i + k
            prev = self.joints[idx]
            if (REJECT_JUMP_DEG > 0 and prev is not None
                    and abs(v - prev) > REJECT_JUMP_DEG):
                self._reject_run[idx] += 1
                if self._reject_run[idx] < REJECT_FRAMES:
                    continue                      # 跳过离群帧，保留上一有效值
            else:
                self._reject_run[idx] = 0
            if prev is not None and abs(v - prev) > self.joint_jump:
                self.joint_jump = abs(v - prev)
                self.joint_jump_id = idx
            self.joints[idx] = v

    def update(self, can_id, data):
        self.frames += 1
        if CAN_STATUS <= can_id <= CAN_GRIPPER:
            self.feedback_frames += 1
        elif CAN_MOTOR_LOW_1 <= can_id <= CAN_MOTOR_LOW_6:
            self.feedback_frames += 1
        elif 0x251 <= can_id <= 0x256:
            self.feedback_frames += 1
        if can_id == CAN_STATUS:
            self.ctrl_mode = data[0]
            self.arm_status = data[1]
            self.mode_feed = data[2]
            self.teach_status = data[3]
            self.motion_status = data[4]
            self.err_code = int.from_bytes(data[6:8], "big", signed=False)
        elif can_id == CAN_POSE_XY:
            self.pose[0] = _i32(data, 0) * 1e-3
            self.pose[1] = _i32(data, 4) * 1e-3
        elif can_id == CAN_POSE_ZRX:
            self.pose[2] = _i32(data, 0) * 1e-3
            self.pose[3] = _i32(data, 4) * 1e-3
        elif can_id == CAN_POSE_RYRZ:
            self.pose[4] = _i32(data, 0) * 1e-3
            self.pose[5] = _i32(data, 4) * 1e-3
        elif can_id == CAN_JOINT_12:
            self._set_joint_pair(0, _i32(data, 0) * 1e-3, _i32(data, 4) * 1e-3)
        elif can_id == CAN_JOINT_34:
            self._set_joint_pair(2, _i32(data, 0) * 1e-3, _i32(data, 4) * 1e-3)
        elif can_id == CAN_JOINT_56:
            self._set_joint_pair(4, _i32(data, 0) * 1e-3, _i32(data, 4) * 1e-3)
        elif can_id == CAN_GRIPPER:
            mm = _i32(data, 0) * 1e-3
            if (REJECT_JUMP_MM > 0 and self.gripper_mm is not None
                    and abs(mm - self.gripper_mm) > REJECT_JUMP_MM):
                self._reject_run_g += 1
                if self._reject_run_g < REJECT_FRAMES:
                    return                        # 跳过离群帧，保留上一有效值
            else:
                self._reject_run_g = 0
            if self.gripper_mm is not None:
                self.gripper_jump = max(self.gripper_jump, abs(mm - self.gripper_mm))
            self.gripper_mm = mm
            self.gripper_torque = _i16(data, 4) * 1e-3
            self.gripper_status = data[6]
        elif CAN_MOTOR_LOW_1 <= can_id <= CAN_MOTOR_LOW_6:
            i = can_id - CAN_MOTOR_LOW_1
            self.motor_voltage[i] = int.from_bytes(data[0:2], "big") * 0.1
            self.motor_foc_temp[i] = _i16(data, 2)
            # motor_temp 是单字节 signed char：0x80-0xFF 表示 -128~-1（过温负报警）
            self.motor_temp[i] = int.from_bytes(data[4:5], "big", signed=True)
            self.motor_status[i] = data[5]

    def complete(self):
        return (all(j is not None for j in self.joints)
                and all(v is not None for v in self.pose)
                and self.ctrl_mode is not None)

    def gripper_flags(self):
        if self.gripper_status is None:
            return "?"
        return ",".join(name for bit, name in GRIPPER_BITS
                        if self.gripper_status >> bit & 1) or "无"

    def enable_flags(self):
        """6 个关节驱动器的使能状态（0x261~0x266 byte5 bit6）。"""
        return [None if s is None else (s >> 6) & 1 for s in self.motor_status]

    def motor_status_text(self):
        parts = []
        for i in range(6):
            st = self.motor_status[i]
            if st is None:
                parts.append("?")
            else:
                errs = [n for bit, n in zip(range(8), ["欠压", "电机过温", "过流",
                                                       "驱动过温", "碰撞保护", "驱动错误",
                                                       "使能", "堵转"])
                        if st >> bit & 1]
                parts.append("/".join(errs) or "正常")
        return " ".join(f"J{i + 1}[{p}]" for i, p in enumerate(parts))

    def __str__(self):
        j = " ".join(f"{v:8.3f}" if v is not None else "    None" for v in self.joints)
        p = " ".join(f"{v:9.3f}" if v is not None else "     None" for v in self.pose)
        mm = "None" if self.gripper_mm is None else f"{self.gripper_mm:.1f}"
        tq = "None" if self.gripper_torque is None else f"{self.gripper_torque:.3f}"
        return (f"模式={CTRL_MODE.get(self.ctrl_mode, self.ctrl_mode)} "
                f"状态={ARM_STATUS.get(self.arm_status, self.arm_status)} "
                f"运动={MOTION_STATUS.get(self.motion_status, self.motion_status)} "
                f"err=0x{(self.err_code or 0):04X}\n"
                f"  关节(度) J1..J6: {j}\n"
                f"  末端  X Y Z (mm) / RX RY RZ (度): {p}\n"
                f"  夹爪 {mm}mm 扭矩 {tq}N·m "
                f"状态0x{(self.gripper_status or 0):02X}[{self.gripper_flags()}]\n"
                f"  驱动器: {self.motor_status_text()}\n"
                f"  母线电压 {self.motor_voltage[0]}V  驱动温度 {self.motor_foc_temp[0]}℃")


def open_bus(channel=0, bitrate=BITRATE):
    """打开 candleLight USB-CAN。打开失败会抛异常，由调用方提示。"""
    return can.Bus(interface="candle", channel=channel, bitrate=bitrate)


def pump(bus, state, duration=0.3):
    """在 duration 秒内持续收帧并更新 state，返回处理帧数。

    注意不能用 "recv 直到超时" 的写法：机械臂约 2400 帧/秒，
    recv 几乎不会超时，while True 会退不出来。
    """
    n = 0
    end = time.time() + duration
    while time.time() < end:
        msg = bus.recv(timeout=0.05)
        if msg is None or msg.is_extended_id:
            continue
        state.update(msg.arbitration_id, bytes(msg.data))
        n += 1
    return n


def read_state(bus, settle=0.3):
    """读一次快照：先丢掉积压帧，再收 settle 秒。"""
    state = PiperState()
    while bus.recv(timeout=0.0) is not None:
        pass
    pump(bus, state, settle)
    return state
