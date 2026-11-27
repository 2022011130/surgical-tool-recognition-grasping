import math
import os

import pybullet as p
from collections import namedtuple

from core.grasp_api import Robotiq85Gripper, Robotiq140Gripper, PiperGripper

# URDF 用绝对路径：避免依赖当前工作目录（IDE Run 配置、从别的目录启动）。
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_URDF_DIR = os.path.join(_ROOT, "urdf")


def _urdf(name):
    return os.path.join(_URDF_DIR, name)


def _make_gripper(model=None):
    """根据 GRIPPER_MODEL 环境变量构造 Gripper 适配器。

    用法：_make_gripper() — 读环境变量；ROBOT_MODEL=piper 时默认 piper 夹爪
          _make_gripper('140') — 显式指定
    """
    if model is None:
        model = os.environ.get("GRIPPER_MODEL")
        if not model:
            model = ("piper" if os.environ.get("ROBOT_MODEL", "").lower()
                     .startswith("piper") else "85")
    model = model.lower()
    if model in ("85", "robotiq85", "robotiq_85"):
        return Robotiq85Gripper()
    if model in ("140", "robotiq140", "robotiq_140"):
        return Robotiq140Gripper()
    if model in ("piper", "agilex", "agilex_piper"):
        return PiperGripper()
    raise ValueError(f"未知 GRIPPER_MODEL: {model}，可选 85 / 140 / piper")


class RobotBase(object):
    """
    The base class for robots
    """

    def __init__(self, pos, ori):
        """
        Arguments:
            pos: [x y z]
            ori: [r p y]

        Attributes:
            id: Int, the ID of the robot
            eef_id: Int, the ID of the End-Effector
            arm_num_dofs: Int, the number of DoFs of the arm
                i.e., the IK for the EE will consider the first `arm_num_dofs` controllable (non-Fixed) joints
            joints: List, a list of joint info
            controllable_joints: List of Ints, IDs for all controllable joints
            arm_controllable_joints: List of Ints, IDs for all controllable joints on the arm (that is, the first `arm_num_dofs` of controllable joints)

            ---
            For null-space IK
            ---
            arm_lower_limits: List, the lower limits for all controllable joints on the arm
            arm_upper_limits: List
            arm_joint_ranges: List
            arm_rest_poses: List, the rest position for all controllable joints on the arm

            gripper_range: List[Min, Max]
        """
        self.base_pos = pos
        self.base_ori = p.getQuaternionFromEuler(ori)

    def load(self):
        self.__init_robot__()
        self.__parse_joint_info__()
        self.__post_load__()

    def step_simulation(self):
        raise RuntimeError('`step_simulation` method of RobotBase Class should be hooked by the environment.')

    def __parse_joint_info__(self):
        numJoints = p.getNumJoints(self.id)
        jointInfo = namedtuple('jointInfo', 
            ['id','name','type','damping','friction','lowerLimit','upperLimit','maxForce','maxVelocity','controllable'])
        self.joints = []
        self.controllable_joints = []
        for i in range(numJoints):
            info = p.getJointInfo(self.id, i)
            jointID = info[0]
            jointName = info[1].decode("utf-8")
            jointType = info[2]  # JOINT_REVOLUTE, JOINT_PRISMATIC, JOINT_SPHERICAL, JOINT_PLANAR, JOINT_FIXED
            jointDamping = info[6]
            jointFriction = info[7]
            jointLowerLimit = info[8]
            jointUpperLimit = info[9]
            jointMaxForce = info[10]
            jointMaxVelocity = info[11]
            controllable = (jointType != p.JOINT_FIXED)
            if controllable:
                self.controllable_joints.append(jointID)
                p.setJointMotorControl2(self.id, jointID, p.VELOCITY_CONTROL, targetVelocity=0, force=0)
            info = jointInfo(jointID,jointName,jointType,jointDamping,jointFriction,jointLowerLimit,
                            jointUpperLimit,jointMaxForce,jointMaxVelocity,controllable)
            self.joints.append(info)

        assert len(self.controllable_joints) >= self.arm_num_dofs
        self.arm_controllable_joints = self.controllable_joints[:self.arm_num_dofs]

        self.arm_lower_limits = [info.lowerLimit for info in self.joints if info.controllable][:self.arm_num_dofs]
        self.arm_upper_limits = [info.upperLimit for info in self.joints if info.controllable][:self.arm_num_dofs]
        self.arm_joint_ranges = [info.upperLimit - info.lowerLimit for info in self.joints if info.controllable][:self.arm_num_dofs]

    def __init_robot__(self):
        raise NotImplementedError

    def flip_orn(self, orn):
        """绕工具轴翻转 180°，得到等价抓取姿态（换一只手指朝上）。

        默认按 UR5 约定：工具轴是末端局部 X，所以是 roll + π。
        子类若工具轴不同需覆盖。
        """
        return [orn[0] + math.pi, orn[1], orn[2]]
    
    def __post_load__(self):
        pass


class UR5Robotiq85(RobotBase):
    def __init__(self, pos=(0, 0.5, 0), ori=(0, 0, 0), gripper=None):
        super().__init__(pos, ori)
        adapter = gripper or _make_gripper("85")
        self.gripper_range = [0, adapter.max_opening]
        # 注意：不在这里调 self.load()，由外部显式调用（与 RobotBase 原约定一致）

    def __init_robot__(self):
        self.eef_id = 7
        self.arm_num_dofs = 6
        self.arm_rest_poses = [-1.5690622952052096, -1.5446774605904932, 1.343946009733127, -1.3708613585093699,
                               -1.5707970583733368, 0.0009377758247187636]
        self.id = p.loadURDF(_urdf("ur5_robotiq_85.urdf"), self.base_pos, self.base_ori,
                             useFixedBase=True, flags=p.URDF_ENABLE_CACHED_GRAPHICS_SHAPES)
    
    def __post_load__(self):
        # To control the gripper
        mimic_parent_name = 'finger_joint'
        mimic_children_names = {'right_outer_knuckle_joint': 1,
                                'left_inner_knuckle_joint': 1,
                                'right_inner_knuckle_joint': 1,
                                'left_inner_finger_joint': -1,
                                'right_inner_finger_joint': -1}
        self.__setup_mimic_joints__(mimic_parent_name, mimic_children_names)

    def __setup_mimic_joints__(self, mimic_parent_name, mimic_children_names):
        parent_id = [joint.id for joint in self.joints if joint.name == mimic_parent_name][0]
        child_multiplier = {joint.id: mimic_children_names[joint.name]
                            for joint in self.joints if joint.name in mimic_children_names}

        for joint_id, multiplier in child_multiplier.items():
            c = p.createConstraint(self.id, parent_id,
                                   self.id, joint_id,
                                   jointType=p.JOINT_GEAR,
                                   jointAxis=[0, 1, 0],
                                   parentFramePosition=[0, 0, 0],
                                   childFramePosition=[0, 0, 0])
            p.changeConstraint(c, gearRatio=-multiplier, maxForce=100, erp=1)  # Note: the mysterious `erp` is of EXTREME importance


class UR5Robotiq140(UR5Robotiq85):
    def __init__(self, pos=(0, 0.5, 0), ori=(0, 0, 0), gripper=None):
        adapter = gripper or _make_gripper("140")
        super().__init__(pos, ori, adapter)

    def __init_robot__(self):
        self.eef_id = 7
        self.arm_num_dofs = 6
        self.arm_rest_poses = [-1.5690622952052096, -1.5446774605904932, 1.343946009733127, -1.3708613585093699,
                               -1.5707970583733368, 0.0009377758247187636]
        self.id = p.loadURDF(_urdf("ur5_robotiq_140.urdf"), self.base_pos, self.base_ori,
                             useFixedBase=True, flags=p.URDF_ENABLE_CACHED_GRAPHICS_SHAPES)

    def __post_load__(self):
        # 140 的 mimic multiplier 符号与 85 相反（见 URDF xacro 原始定义）
        mimic_parent_name = 'finger_joint'
        mimic_children_names = {'right_outer_knuckle_joint': -1,
                                'left_inner_knuckle_joint': -1,
                                'right_inner_knuckle_joint': -1,
                                'left_inner_finger_joint': 1,
                                'right_inner_finger_joint': 1}
        self.__setup_mimic_joints__(mimic_parent_name, mimic_children_names)


class Piper6DoF(RobotBase):
    """AgileX PiPER 6-DoF 机械臂（手册 v2.1.0）。

    Modified DH (mm, rad):
      Joint1: d=123,    a=0,      alpha=0,       offset=0°,        phys_lim=±154°
      Joint2: d=0,      a=0,      alpha=-pi/2,   offset=-172.22°,  phys_lim=0~195°
      Joint3: d=0,      a=285.03, alpha=0,       offset=-102.78°,  phys_lim=-175°~0
      Joint4: d=250.75, a=-21.98, alpha=pi/2,    offset=0°,        phys_lim=-100°~112°
      Joint5: d=0,      a=0,      alpha=-pi/2,   offset=0°,        phys_lim=±75°
      Joint6: d=91,     a=0,      alpha=pi/2,    offset=0°,        phys_lim=±170°

    关键约定：
      URDF v2 不含 theta_offset（避免 limit 不连续区间）。
      Modified DH θ_i = offset_i + physical_angle_i，physical_angle 为手册定义的物理关节角。
      因此 URDF joint position = θ_i，物理零位（physical_angle 全 0°）对应 θ_i = offset_i。
      FK 已验证：phys zero → URDF q = offset → FK 末端 (56.128, 0, 213.266) mm 误差 <0.001 mm。

      arm_rest_poses = Modified DH offset（物理零位对应的 θ_i）
      IK 后校验：θ_i 转换为 physical_angle_i = θ_i - offset_i，检查是否在手册物理范围内。
    """

    # Modified DH theta_offset (rad) — θ_i = offset + physical_angle
    DH_OFFSETS = [0.0, -172.22*math.pi/180, -102.78*math.pi/180, 0.0, 0.0, 0.0]

    # 手册物理关节限位 (rad)
    PHYSICAL_LOWER = [-2.687,  0.0,    -3.0543, -1.7453, -1.3090, -2.9671]
    PHYSICAL_UPPER = [ 2.687,  3.4034,  0.0,    1.9548,  1.3090,  2.9671]

    def __init__(self, pos=(0, 0.5, 0), ori=(0, 0, 0), gripper=None):
        super().__init__(pos, ori)
        adapter = gripper or PiperGripper()
        self.gripper_range = [0.0, adapter.max_opening]

    def __init_robot__(self):
        self.eef_id = 6   # link6 (joint6 的 child)，ee_link 与 link6 固定对齐
        self.arm_num_dofs = 6
        # rest poses = Modified DH offset = 物理零位对应的 θ_i
        self.arm_rest_poses = list(self.DH_OFFSETS)
        self.id = p.loadURDF(_urdf("piper.urdf"), self.base_pos, self.base_ori,
                             useFixedBase=True, flags=p.URDF_ENABLE_CACHED_GRAPHICS_SHAPES)

    def __post_load__(self):
        # URDF 层 limit 已在 xacro 里设宽，此处覆写为物理 limit 供 IK 后校验使用。
        # 注意：PyBullet 的 IK/关节状态用的是 URDF 关节角 q = physical + offset，
        # 所以限位也要换算到 q 空间，否则 J2/J3 会落在错误的区间内。
        self.arm_lower_limits = [self.PHYSICAL_LOWER[i] + self.DH_OFFSETS[i]
                                 for i in range(6)]
        self.arm_upper_limits = [self.PHYSICAL_UPPER[i] + self.DH_OFFSETS[i]
                                 for i in range(6)]
        self.arm_joint_ranges = [self.arm_upper_limits[i] - self.arm_lower_limits[i]
                                 for i in range(6)]
        # 初始位姿 = 物理零位（真机零位），既符合实际也给 IK 一个可用的种子
        for jid, q in zip(self.arm_controllable_joints, self.DH_OFFSETS):
            p.resetJointState(self.id, jid, q, targetVelocity=0)

    # 仿真初始收臂位姿（手册物理角，度）：贴近底座上方、避开相机视线
    INIT_PHYS_DEG = [0.0, 60.0, -120.0, 0.0, 30.0, 0.0]

    def init_q(self):
        """初始关节角（URDF q = DH offset + 物理角）。"""
        return [self.DH_OFFSETS[i] + math.radians(self.INIT_PHYS_DEG[i])
                for i in range(6)]

    def grasp_orn(self, roll, pitch, yaw):
        """把 UR5 夹爪朝向约定转成 PiPER 末端朝向。

        上层（网络/几何规则）给的是 UR5 ee 系下的姿态：工具轴 = 局部 X、
        开口轴 = 局部 Y。PiPER 的 ee 系工具轴是局部 Z、开口轴仍是局部 Y，
        因此只保留"工具轴朝下 + 开口轴垂直于器械长轴"这两个物理含义：
        期望世界系 工具轴=(0,0,-1)，开口轴=(sin yaw,-cos yaw,0)，
        反解 RPY 得 (π, 0, yaw)。
        """
        return [math.pi, 0.0, yaw]

    def flip_orn(self, orn):
        """绕工具轴（PiPER 的局部 Z）翻转 180°：yaw + π。

        用途：器械长轴接近世界 Y 轴时开口轴要求 yaw≈0，J6 需转 180° 超出
        ±170° 限位导致 IK 无解；翻转后 J6 落在 0° 附近，抓取几何等价。
        """
        return [orn[0], orn[1], orn[2] + math.pi]

    # ---- 角度换算辅助 ----
    def urdf_q_to_physical(self, q_urdf):
        """URDF joint position (θ_i) → 手册物理关节角"""
        return [q_urdf[i] - self.DH_OFFSETS[i] for i in range(6)]

    def physical_q_to_urdf(self, phys_q):
        """手册物理关节角 → URDF joint position (θ_i)"""
        return [phys_q[i] + self.DH_OFFSETS[i] for i in range(6)]

    def check_physical_limits(self, phys_q, tol=1e-3):
        """检查物理关节角是否在手册限位内，返回 (ok, violated_indices)"""
        violated = []
        for i in range(6):
            if phys_q[i] < self.PHYSICAL_LOWER[i] - tol or phys_q[i] > self.PHYSICAL_UPPER[i] + tol:
                violated.append(i)
        return len(violated) == 0, violated
