# -*- coding: utf-8 -*-
"""六维力/力矩传感器：仿真虚拟 F/T + 真机可插拔读数。

统一读数约定：
    Wrench(fx, fy, fz, tx, ty, tz, src, stamp)
        fx/fy/fz  世界系合力（N）
        tx/ty/tz  世界系合力矩（N·m），对传感器安装点取矩
        src       "sim" / "real" / "none"
        stamp     采样时间戳（秒）

仿真没有真实 F/T 硬件，用夹爪与器械的接触点合成腕部负载：
    * read()        净外载 wrench（左右两指力方向相反会相互抵消，
                    所以它反映的是器械重力/碰撞等外部负载，不是夹持力）
    * grip_force()  单侧最大法向合力（N），这才是闭合阶段要限的夹持力
真机在驱动接进来之前用 RealForceSensor(reader=...)，reader 返回 Wrench；
没有硬件时是 NullForceSensor，read() 返回 None，调用方按"不可用"处理。
"""
import time
from dataclasses import dataclass

import pybullet as p


@dataclass
class Wrench:
    """六维力/力矩读数（世界系，N / N·m）。"""

    fx: float = 0.0
    fy: float = 0.0
    fz: float = 0.0
    tx: float = 0.0
    ty: float = 0.0
    tz: float = 0.0
    src: str = "sim"
    stamp: float = 0.0

    def force(self):
        return (self.fx, self.fy, self.fz)

    def torque(self):
        return (self.tx, self.ty, self.tz)

    @property
    def force_mag(self):
        return (self.fx ** 2 + self.fy ** 2 + self.fz ** 2) ** 0.5

    @property
    def torque_mag(self):
        return (self.tx ** 2 + self.ty ** 2 + self.tz ** 2) ** 0.5

    def __add__(self, other):
        return Wrench(self.fx + other.fx, self.fy + other.fy, self.fz + other.fz,
                      self.tx + other.tx, self.ty + other.ty, self.tz + other.tz,
                      self.src, max(self.stamp, other.stamp))

    def __sub__(self, other):
        return Wrench(self.fx - other.fx, self.fy - other.fy, self.fz - other.fz,
                      self.tx - other.tx, self.ty - other.ty, self.tz - other.tz,
                      self.src, max(self.stamp, other.stamp))

    def copy(self):
        return Wrench(self.fx, self.fy, self.fz, self.tx, self.ty, self.tz,
                      self.src, self.stamp)


def _contact_force(contact):
    """单条接触点作用在机器人 link 上的力（世界系）。

    pybullet 接触点字段：c[5]=接触点世界坐标(A 侧)，c[7]=B 侧法向，
    c[9]=法向力，c[10]/c[12]=两向摩擦力，c[11]/c[13]=对应方向。
    摩擦方向由求解器给出，本函数直接按"法向 + 切向"叠加；对夹持力与
    过载检测来说切向符号无关紧要。
    """
    normal = contact[7]
    nf = contact[9]
    fx = normal[0] * nf
    fy = normal[1] * nf
    fz = normal[2] * nf
    if len(contact) >= 14:
        for mag, direction in ((contact[10], contact[11]), (contact[12], contact[13])):
            fx += direction[0] * mag
            fy += direction[1] * mag
            fz += direction[2] * mag
    return fx, fy, fz


def wrench_from_contacts(contacts, origin, side_filter=None):
    """把一串接触点合成到 origin（世界坐标）处的净 wrench。

    side_filter: 可选的 link -> ("left"/"right"/"other") 函数，用于只统计
    夹爪手指上的接触；为 None 时统计全部。
    """
    fx = fy = fz = tx = ty = tz = 0.0
    for c in contacts or ():
        if side_filter is not None and side_filter(c[3]) == "other":
            continue
        cfx, cfy, cfz = _contact_force(c)
        rx = c[5][0] - origin[0]
        ry = c[5][1] - origin[1]
        rz = c[5][2] - origin[2]
        fx += cfx
        fy += cfy
        fz += cfz
        tx += ry * cfz - rz * cfy
        ty += rz * cfx - rx * cfz
        tz += rx * cfy - ry * cfx
    return Wrench(fx, fy, fz, tx, ty, tz)


def grip_force_from_contacts(contacts, side_of):
    """单侧最大法向合力（N）。

    左右两侧是作用力/反作用力，相加会把同一夹持力算两遍，因此取较大侧。
    """
    left = right = 0.0
    for c in contacts or ():
        side = side_of(c[3])
        if side == "left":
            left += c[9]
        elif side == "right":
            right += c[9]
    return max(left, right)


class ForceTorqueSensor(object):
    """F/T 传感器接口。read() 不可用时返回 None。"""

    name = "abstract"
    available = False

    def read(self, tool_id=None):
        return None

    def grip_force(self, tool_id=None):
        """夹持力（N）；不是所有传感器都能给，返回 None 表示不支持。"""
        return None

    def tare(self, tool_id=None):
        """去皮/清零。仿真无偏置，真机把当前读数记为偏置。"""
        return None


class NullForceSensor(ForceTorqueSensor):
    """没有 F/T 硬件时的占位实现。"""

    name = "none"


class SimForceSensor(ForceTorqueSensor):
    """PyBullet 虚拟 F/T：由夹爪手指上的接触点合成腕部负载。"""

    name = "sim"
    available = True

    def __init__(self, robot_id, gripper, flange_link=None):
        self.robot_id = robot_id
        self.gripper = gripper
        # 默认取夹爪基座（腕部）作为取矩原点
        self.flange_link = gripper.base_link if flange_link is None else flange_link
        self._bias = Wrench()

    def contacts(self, tool_id):
        return p.getContactPoints(self.robot_id, tool_id) or []

    def _origin(self):
        return p.getLinkState(self.robot_id, self.flange_link,
                              computeForwardKinematics=1)[0]

    def _raw(self, tool_id):
        w = wrench_from_contacts(self.contacts(tool_id), self._origin(),
                                 side_filter=self.gripper.side_of)
        w.stamp = time.time()
        return w

    def read(self, tool_id=None):
        if tool_id is None:
            return None
        return self._raw(tool_id) - self._bias

    def grip_force(self, tool_id=None):
        if tool_id is None:
            return None
        return grip_force_from_contacts(self.contacts(tool_id),
                                        self.gripper.side_of)

    def tare(self, tool_id=None):
        if tool_id is None:
            return None
        self._bias = self._raw(tool_id)
        return self._bias.copy()


class RealForceSensor(ForceTorqueSensor):
    """真机 F/T：硬件驱动接进来前用 reader 注入（返回 Wrench 或 None）。

    reader 是唯一依赖硬件的部分，后续接串口/CAN/EtherCAT 只需提供这个函数，
    上层（安全层、监控台）不用改。
    """

    name = "real"

    def __init__(self, reader=None):
        self.reader = reader
        self._bias = Wrench(src=self.name)

    @property
    def available(self):
        return self.reader is not None

    def _raw(self):
        if self.reader is None:
            return None
        w = self.reader()
        if w is None:
            return None
        if not isinstance(w, Wrench):
            w = Wrench(*w[:6], src=self.name)
        w.src = self.name
        if not w.stamp:
            w.stamp = time.time()
        return w

    def read(self, tool_id=None):
        w = self._raw()
        return None if w is None else w - self._bias

    def tare(self, tool_id=None):
        w = self._raw()
        if w is None:
            return None
        self._bias = w.copy()
        return self._bias.copy()


def make_force_sensor(backend, reader=None):
    """按后端类型选传感器：仿真用虚拟 F/T，真机用 reader（可暂缺）。"""
    if backend is None:
        return NullForceSensor()
    if getattr(backend, "is_real", False):
        return RealForceSensor(reader=reader)
    robot = getattr(backend, "robot", None)
    gripper = getattr(backend, "gripper", None)
    if robot is None or gripper is None:
        return NullForceSensor()
    return SimForceSensor(robot.id, gripper)
