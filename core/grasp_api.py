# -*- coding: utf-8 -*-
"""抓取接口层：GraspParam + Gripper 适配器。

这一层只回答两个问题：
  1) 一次抓取的目标是什么 —— GraspParam（7 维 + 来源）；
  2) 夹爪如何把"两垫内表面目标间距"变成关节命令、接触侧和抓取约束
     —— Gripper 适配器。

视觉、抓取网络、运动规划和验收只依赖这两个接口。将来换 Robotiq 140、
平行夹爪或灵巧手时，新增一个适配器即可，算法主体不用改。
"""
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import pybullet as p


@dataclass
class GraspParam:
    """一次抓取的目标参数（世界坐标，米/弧度）。

    x,y,z    两指垫中心的目标世界坐标
    r,p,y    末端目标欧拉角
    width    两垫内表面目标间距
    source   参数来源：network / perception / geometry-rule
    frame    失败回流用的原始帧（深度、掩码、网络输出），可为 None
    """
    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float
    width: float
    source: str = ""
    frame: object = None
    alts: object = None          # 次优抓取点 [(x,y,yaw,width,score), ...]，失败换点用


class Gripper(ABC):
    """夹爪适配器接口。

    所有 link 编号、开度公式、接触侧定义、抓取约束目标都收在适配器内部；
    上层只使用米制开口（opening/width）和这里的公开方法。
    """

    name = "abstract"
    base_link = -1
    left_contact_links = ()
    right_contact_links = ()
    left_pad_link = -1
    right_pad_link = -1
    finger_links = ()
    max_opening = 0.0

    # ---------------- 开度换算 ----------------
    @abstractmethod
    def opening_to_command(self, opening):
        """两垫内表面目标间距（米）-> 夹爪控制命令（open_length）。"""

    @abstractmethod
    def command_to_opening(self, command):
        """夹爪控制命令 -> 两垫内表面实际目标间距（米）。"""

    @abstractmethod
    def command_to_joint_targets(self, command):
        """夹爪控制命令 -> {joint_id: 目标角}。"""

    # ---------------- 执行 ----------------
    def reset_joints(self, robot_id, command, force=50000, max_velocity=0.5):
        """resetJointState + 位置控制（趋近/下降阶段快速定位，允许瞬移）。"""
        for jid, val in self.command_to_joint_targets(command).items():
            p.resetJointState(robot_id, jid, val, targetVelocity=0)
            p.setJointMotorControl2(robot_id, jid, p.POSITION_CONTROL, val,
                                    force=force, maxVelocity=max_velocity)

    def hold(self, robot_id, command, force=5000, max_velocity=0.15):
        """纯位置控制（不 reset），用于闭合阶段建立真实接触力。"""
        for jid, val in self.command_to_joint_targets(command).items():
            p.setJointMotorControl2(robot_id, jid, p.POSITION_CONTROL, val,
                                    force=force, maxVelocity=max_velocity)

    # ---------------- 几何 / 接触 ----------------
    def side_of(self, link):
        """接触 link -> 'left' / 'right' / 'other'。"""
        if link in self.left_contact_links:
            return "left"
        if link in self.right_contact_links:
            return "right"
        return "other"

    def pad_midpoint(self, robot_id):
        """两指垫中心的世界坐标。"""
        left = p.getLinkState(robot_id, self.left_pad_link, computeForwardKinematics=1)[0]
        right = p.getLinkState(robot_id, self.right_pad_link, computeForwardKinematics=1)[0]
        return [(left[0] + right[0]) / 2.0,
                (left[1] + right[1]) / 2.0,
                (left[2] + right[2]) / 2.0]

    def pad_bottom_z(self, robot_id):
        """两垫 AABB 的最低点（防垫子插进桌面）。"""
        left = p.getAABB(robot_id, self.left_pad_link)
        right = p.getAABB(robot_id, self.right_pad_link)
        return min(left[0][2], right[0][2])

    def gap(self, robot_id):
        """两垫中心间距（米），用于闭合诊断。"""
        left = p.getLinkState(robot_id, self.left_pad_link, computeForwardKinematics=1)[0]
        right = p.getLinkState(robot_id, self.right_pad_link, computeForwardKinematics=1)[0]
        return math.sqrt(sum((right[i] - left[i]) ** 2 for i in range(3)))

    def grip_normal_force(self, robot_id, tool_id):
        """目标器械上的夹持法向力（N）：左右两侧各求合力后取较大值。

        两侧接触力是作用力与反作用力，相加会把同一夹持力重复计一次，
        因此以单侧合力作为夹持力。供闭合阶段安全限力使用。
        """
        left = right = 0.0
        for c in p.getContactPoints(robot_id, tool_id) or []:
            side = self.side_of(c[3])
            if side == "left":
                left += c[9]
            elif side == "right":
                right += c[9]
        return max(left, right)

    # ---------------- 抓取约束 ----------------
    def relative_pose(self, robot_id, tool_id):
        """工具基座相对夹爪基座的位姿，供固定约束使用。"""
        base_pos, base_orn = p.getLinkState(robot_id, self.base_link,
                                           computeForwardKinematics=1)[:2]
        tool_pos, tool_orn = p.getBasePositionAndOrientation(tool_id)
        inv_pos, inv_orn = p.invertTransform(base_pos, base_orn)
        return p.multiplyTransforms(inv_pos, inv_orn, tool_pos, tool_orn)

    def make_grasp_constraint(self, robot_id, tool_id, rel_pos, rel_orn, max_force=1000):
        """建立工具与夹爪基座的固定约束（兜底/验收时由上层决定是否调用）。"""
        cid = p.createConstraint(robot_id, self.base_link, tool_id, -1,
                                 p.JOINT_FIXED, [0, 0, 0],
                                 rel_pos, [0, 0, 0], rel_orn, [0, 0, 0, 1])
        p.changeConstraint(cid, maxForce=max_force)
        return cid


class _RobotiqBase(Gripper):
    """Robotiq 二指夹爪的共同结构层。

    Robotiq 85 / 140 的 URDF link 编号完全相同（0-18），只有 max_opening 和
    开度公式参数不同，因此把 link 编号和 joint 映射提在共同基类里，子类只改
    参数和 name。开度公式参数来自实测标定（data/gripper_calib_*.json 将来可加载）。
    """

    base_link = 8
    left_contact_links = (11, 12, 13)
    right_contact_links = (16, 17, 18)
    left_pad_link = 12
    right_pad_link = 17
    finger_links = (11, 12, 13, 14, 16, 17, 18)

    # 开度公式参数（子类覆盖）
    opening_bias = 0.0
    command_offset = 0.0
    asin_scale = 0.0
    theta0 = 0.0
    angle_min = 0.01
    angle_max = 0.80

    # finger_joint 与各从动关节的符号关系（85/140 的 URDF 轴向相反，子类覆盖）
    joint_signs = {9: 1, 11: -1, 13: 1, 14: 1, 16: -1, 18: 1}

    def opening_to_command(self, opening):
        return max(0.0, opening - self.opening_bias)

    def command_to_opening(self, command):
        return command + self.opening_bias

    def command_to_actuator(self, command):
        """open_length -> finger_joint 目标角。

        asin 定义域是 [-1,1]；命令超过该型号满开度时直接代入会抛
        math domain error（140 的 0.14m 用 85 标定参数就会越界）。
        比值限幅到 [-1,1] 等价于机械行程饱和，随后角度再由
        angle_min/angle_max 限制一次。
        """
        ratio = (command - self.command_offset) / self.asin_scale
        ratio = max(-1.0, min(1.0, ratio))
        return self.theta0 - math.asin(ratio)

    def command_to_joint_targets(self, command):
        fa = max(self.angle_min, min(self.angle_max, self.command_to_actuator(command)))
        return {jid: sign * fa for jid, sign in self.joint_signs.items()}


class Robotiq85Gripper(_RobotiqBase):
    """UR5 + Robotiq 85 二指夹爪（当前仿真型号）。"""

    name = "robotiq_85"
    max_opening = 0.085

    # 实测标定：两垫内表面间距(m) = open_length + 0.00151
    opening_bias = 0.00151
    command_offset = 0.010
    asin_scale = 0.1143
    theta0 = 0.715
    angle_min, angle_max = 0.01, 0.80


class Robotiq140Gripper(_RobotiqBase):
    """UR5 + Robotiq 140 二指夹爪。

    140 的 URDF 关节轴向与 85 相反（finger_joint 上限 0.7，从动关节限位符号
    全反），因此 joint_signs 需要翻转，否则两指会顶到各自限位、开度无法收敛。

    开度公式参数由 ur5_robotiq_140.urdf 几何量测反推（非真机实测）：
    垫中心间距 ≈ 0.191*sin(0.715 - fa) + 0.0047。真机接入前仍建议重新标定。
    """

    name = "robotiq_140"
    max_opening = 0.140

    opening_bias = 0.00151
    command_offset = 0.0
    asin_scale = 0.191
    theta0 = 0.715
    angle_min, angle_max = 0.01, 0.70        # finger_joint 限位 (0, 0.7)
    joint_signs = {9: 1, 11: 1, 13: -1, 14: -1, 16: 1, 18: -1}


class PiperGripper(Gripper):
    """AgileX PiPER 平行夹爪（行程 0~100mm）。

    控制命令与米制开口是 1:1 关系：命令值就是两指垫内表面间距（米）。
    仿真里 piper.urdf 带两指 prismatic 关节（link 8/9），所以这里同时提供
    关节目标；真机上 reset_joints/hold 由 PiperDriver 接管，不使用关节目标。
    """

    name = "piper"
    max_opening = 0.10

    base_link = 7
    left_contact_links = (8,)
    right_contact_links = (9,)
    left_pad_link = 8
    right_pad_link = 9
    finger_links = (8, 9)

    # 两指关节 id 与行程（URDF: 每指 0~0.05，对称开合）
    left_joint = 8
    right_joint = 9
    finger_travel = 0.05

    def opening_to_command(self, opening):
        return max(0.0, min(self.max_opening, float(opening)))

    def command_to_opening(self, command):
        return max(0.0, min(self.max_opening, float(command)))

    def command_to_joint_targets(self, command):
        # 内表面间距 = 2*s，所以每指位移取命令值的一半
        s = min(self.command_to_opening(command) / 2.0, self.finger_travel)
        return {self.left_joint: s, self.right_joint: s}
