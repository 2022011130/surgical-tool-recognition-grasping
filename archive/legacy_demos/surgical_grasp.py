#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
手术工具抓取演示 —— 双视角 + 实时追踪 + 闭环抓取

功能：
  1. 机械臂从静止姿态启动
  2. 第三人称视角 + 夹爪腕部视角 双画面显示
  3. 每帧实时读取手术工具坐标，控制台 + GUI 调试文字汇报
  4. 按 G 键发出抓取指令，机械臂执行闭环抓取（趋近→下降→闭合→抬起）
  5. 下降过程中持续修正 XY 坐标，防止抓取失败

运行：
  双击 run_grasp.bat  或  在命令行设置 __COMPAT_LAYER=Win8RTM 后运行
"""

import os
import sys
import time
import math
import numpy as np
import pybullet as p
import pybullet_data
import cv2

from robot import UR5Robotiq85

# ===================== 全局参数 =====================
TABLE_HEIGHT = 0.15       # 桌面高度
TABLE_CENTER = [0.5, 0.5] # 桌面中心 XY（离机器人底座足够远，避免穿模）
TABLE_HALF = 0.30         # 桌面半宽（桌面 0.6m × 0.6m）
DENSITY = 8000  # 医用不锈钢 316L 密度 kg/m³
IMG_SIZE = 400     # 提升分辨率
NEAR, FAR, FOV = 0.05, 5.0, 60
CAM_RENDER_INTERVAL = 2  # 每隔几帧渲染一次相机（提升性能）

# 工具真实物理参数（来自用户提供的手术器械规格）
TOOL_SPECS = {
    "scalpel": {
        "name_cn": "手术刀",
        "mass": 0.025,          # 25g
        # 刀柄 110×10×5mm，刀片 50×10×0.4mm
        "parts": [
            {"type": "box", "half": [0.055, 0.005, 0.0025], "pos": [0, 0, 0], "color": [0.45, 0.45, 0.50, 1.0]},
            {"type": "box", "half": [0.025, 0.005, 0.0002], "pos": [0.08, 0, 0], "color": [0.85, 0.85, 0.90, 1.0]},
        ],
        "width": 0.01,   # 夹持宽度 10mm
        "height": 0.005, # 厚度 5mm
    },
    "hemostat": {
        "name_cn": "止血钳",
        "mass": 0.035,          # 35g
        # 总长140mm，简化为细长主体 + 头部
        "parts": [
            {"type": "box", "half": [0.065, 0.004, 0.006], "pos": [0, 0, 0], "color": [0.70, 0.72, 0.75, 1.0]},
            {"type": "box", "half": [0.005, 0.0011, 0.001], "pos": [0.07, 0, 0], "color": [0.75, 0.77, 0.80, 1.0]},
        ],
        "width": 0.008,  # 夹持宽度约8mm
        "height": 0.012, # 厚度约12mm
    },
    "forceps": {
        "name_cn": "镊子",
        "mass": 0.025,          # 25g
        # 总长160mm，两片叠合
        "parts": [
            {"type": "box", "half": [0.08, 0.005, 0.0015], "pos": [0, 0, 0], "color": [0.78, 0.74, 0.55, 1.0]},
            {"type": "box", "half": [0.005, 0.002, 0.001], "pos": [0.085, 0, 0], "color": [0.82, 0.78, 0.60, 1.0]},
        ],
        "width": 0.010,  # 夹持宽度约10mm
        "height": 0.003, # 厚度约3mm
    },
}
# 夹爪垫摩擦系数（金属 vs 橡胶垫）：静摩擦 0.7
TOOL_FRICTION = 1.5  # 金属工具与橡胶夹爪垫的摩擦（仿真中增大以保证夹紧）

# 第三人称相机参数
MAIN_CAM_TARGET = [TABLE_CENTER[0], TABLE_CENTER[1], TABLE_HEIGHT + 0.05]
MAIN_CAM_DIST = 1.2
MAIN_CAM_YAW = 50
MAIN_CAM_PITCH = -30

# 抓取参数
APPROACH_HEIGHT = 0.55   # 趋近高度（提高，避免IK解出肩向下穿桌的构型）
LIFT_HEIGHT = 0.45       # 抬起高度
GRASP_STEPS = 150        # 下降插值步数
PRESHAPE_GAP = 0.035     # 下降时夹爪预张开（垫间距约36mm，大于工具宽度但不扫到邻接工具）


# ===================== 相机类 =====================
class ThirdPersonCamera:
    """固定第三人称相机"""

    def __init__(self):
        self.proj = p.computeProjectionMatrixFOV(FOV, 1.0, NEAR, FAR)

    def update(self):
        self.view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=MAIN_CAM_TARGET,
            distance=MAIN_CAM_DIST,
            yaw=MAIN_CAM_YAW, pitch=MAIN_CAM_PITCH,
            roll=0, upAxisIndex=2)

    def get_rgb(self):
        _, _, rgb, _, _ = p.getCameraImage(IMG_SIZE, IMG_SIZE, self.view, self.proj)
        return np.ascontiguousarray(np.array(rgb, dtype=np.uint8).reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3])


class WristCamera:
    """夹爪俯视相机：跟随夹爪XY位置，从正上方向下看，画面以桌面和工具为主。"""

    CAM_HEIGHT = 0.40  # 相机在末端上方的高度
    FOV = 75.0

    def __init__(self, robot):
        self.robot = robot
        self.proj = p.computeProjectionMatrixFOV(self.FOV, 1.0, NEAR, FAR)

    def update(self):
        eef_state = p.getLinkState(self.robot.id, self.robot.eef_id)
        eef_pos = np.array(eef_state[0])
        # 相机在夹爪正上方，沿世界z轴垂直向下看（俯视桌面和工具）
        cam_eye = [eef_pos[0], eef_pos[1], eef_pos[2] + self.CAM_HEIGHT]
        cam_target = [eef_pos[0], eef_pos[1], eef_pos[2] - 0.10]
        self.view = p.computeViewMatrix(
            cameraEyePosition=cam_eye,
            cameraTargetPosition=cam_target,
            cameraUpVector=[0, 1, 0])

    def get_rgb(self):
        _, _, rgb, _, _ = p.getCameraImage(IMG_SIZE, IMG_SIZE, self.view, self.proj)
        return np.ascontiguousarray(np.array(rgb, dtype=np.uint8).reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3])


# ===================== 工具函数 =====================
def get_tool_position(tool_id):
    """读取手术工具的世界坐标"""
    pos, orn = p.getBasePositionAndOrientation(tool_id)
    return np.array(pos), np.array(orn)


def smooth_move(robot, target_joints, gripper_val, steps=40):
    """关节空间平滑插值移动"""
    start = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
    for i in range(steps):
        t = i / steps
        s = t * t * (3 - 2 * t)  # smoothstep
        interp = [start[j] + (target_joints[j] - start[j]) * s for j in range(6)]
        for j, jid in enumerate(robot.arm_controllable_joints):
            p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, interp[j],
                                    force=500, maxVelocity=6.0)
        robot.move_gripper(gripper_val)
        p.stepSimulation()
        time.sleep(1 / 240.)


def move_to_joints(robot, target_joints, gripper_val, settle_steps=120, interp_steps=0):
    """设置目标关节。每帧 resetJointState 保持 EE 精确位置（对抗位置控制稳态误差）。
    interp_steps>0 时先从当前关节平滑插值到目标（避免瞬移造成碰撞冲击），再保持 settle_steps 帧。"""
    reset_gripper_joints(robot, gripper_val)
    start = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
    total = interp_steps + settle_steps
    for i in range(total):
        if i < interp_steps:
            t = i / interp_steps
            s = t * t * (3 - 2 * t)  # smoothstep
            cur = [start[j] + (target_joints[j] - start[j]) * s for j in range(6)]
        else:
            cur = target_joints
        for j, jid in enumerate(robot.arm_controllable_joints):
            p.resetJointState(robot.id, jid, cur[j], targetVelocity=0)
            p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, cur[j],
                                    force=2000, maxVelocity=6.0)
        reset_gripper_joints(robot, gripper_val)
        p.stepSimulation()
        time.sleep(1 / 240.)


def reset_gripper_joints(robot, open_length):
    """直接控制所有6个夹爪关节（按URDF mimic关系），齿轮约束已禁用。
    URDF mimic 关系（offset=0）：
      finger_joint(9) = fa           限位[0, 0.8]
      left_inner_finger(11) = -fa    限位[-0.876, 0]
      left_inner_knuckle(13) = fa    限位[0, 0.876]
      right_outer_knuckle(14) = fa   限位[0, 0.81]
      right_inner_finger(16) = -fa   限位[-0.876, 0]
      right_inner_knuckle(18) = fa   限位[0, 0.876]
    """
    fa = 0.715 - math.asin((open_length - 0.010) / 0.1143)
    fa = max(0.01, min(0.80, fa))  # URDF限位[0,0.8]，允许完全闭合
    inner_finger = -fa   # joints 11, 16
    knuckle = fa          # joints 13, 14, 18
    for jid, val in [(9, fa), (11, inner_finger), (13, knuckle),
                     (14, knuckle), (16, inner_finger), (18, knuckle)]:
        p.resetJointState(robot.id, jid, val, targetVelocity=0)
        p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, val, force=50000, maxVelocity=0.5)


def step_to_joints(robot, target_joints, gripper_val):
    """单步：resetJointState 到目标关节 + 步进仿真。用于下降阶段每帧精确定位。"""
    for j, jid in enumerate(robot.arm_controllable_joints):
        p.resetJointState(robot.id, jid, target_joints[j], targetVelocity=0)
    reset_gripper_joints(robot, gripper_val)
    p.stepSimulation()
    time.sleep(1 / 240.)


def wrap_angle(a):
    """将角度卷绕到 [-pi, pi]（revolute 关节周期为 2*pi）"""
    return (a + math.pi) % (2 * math.pi) - math.pi


def ik_solve(robot, pos, orn_euler=None):
    """逆运动学求解（零空间 + 关节限位）。返回卷绕到 [-pi,pi] 的关节角。"""
    seed = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
    if orn_euler is not None:
        target_q = p.getQuaternionFromEuler(orn_euler)
        joints = p.calculateInverseKinematics(
            robot.id, robot.eef_id, pos, target_q,
            robot.arm_lower_limits, robot.arm_upper_limits,
            robot.arm_joint_ranges, seed, maxNumIterations=300)[:6]
    else:
        joints = p.calculateInverseKinematics(
            robot.id, robot.eef_id, pos,
            robot.arm_lower_limits, robot.arm_upper_limits,
            robot.arm_joint_ranges, seed, maxNumIterations=300)[:6]
    joints = [wrap_angle(j) for j in joints]
    for j, lo, hi in zip(joints, robot.arm_lower_limits, robot.arm_upper_limits):
        if j < lo - 0.1 or j > hi + 0.1:
            return None
    return list(joints)


def ik_solve_simple(robot, pos, orn_euler=None):
    """IK求解（带关节限位+当前关节种子+肩关节保护）。
    肩关节过负时回退到无约束求解，但不再做link高度检测（避免阻断下降运动）。"""
    seed = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
    shoulder_idx = 1
    min_shoulder = -0.5  # 允许肩略微向下，但不过度

    def _try(use_limits):
        if use_limits:
            if orn_euler is not None:
                target_q = p.getQuaternionFromEuler(orn_euler)
                return p.calculateInverseKinematics(
                    robot.id, robot.eef_id, pos, target_q,
                    robot.arm_lower_limits, robot.arm_upper_limits,
                    robot.arm_joint_ranges, seed, maxNumIterations=300)[:6]
            return p.calculateInverseKinematics(
                robot.id, robot.eef_id, pos,
                robot.arm_lower_limits, robot.arm_upper_limits,
                robot.arm_joint_ranges, seed, maxNumIterations=300)[:6]
        else:
            if orn_euler is not None:
                return p.calculateInverseKinematics(robot.id, robot.eef_id, pos,
                                                    p.getQuaternionFromEuler(orn_euler),
                                                    maxNumIterations=300)[:6]
            return p.calculateInverseKinematics(robot.id, robot.eef_id, pos,
                                                maxNumIterations=300)[:6]

    try:
        joints = [wrap_angle(j) for j in _try(True)]
        for j, lo, hi in zip(joints, robot.arm_lower_limits, robot.arm_upper_limits):
            if j < lo - 0.1 or j > hi + 0.1:
                raise ValueError("out of limits")
    except Exception:
        joints = [wrap_angle(j) for j in _try(False)]

    # 肩关节过负时回退无约束求解
    if joints[shoulder_idx] < min_shoulder:
        joints = [wrap_angle(j) for j in _try(False)]
    return list(joints)


def get_gripper_pad_midpoint(robot):
    """获取左右接触垫中点的世界坐标（真正的夹持点）。"""
    l_pad = np.array(p.getLinkState(robot.id, 12, computeForwardKinematics=1)[0])
    r_pad = np.array(p.getLinkState(robot.id, 17, computeForwardKinematics=1)[0])
    return (l_pad + r_pad) / 2


def create_tool(tool_type, pos, yaw=0.0):
    """根据类型创建手术工具（复合碰撞体），返回 body_id。"""
    spec = TOOL_SPECS[tool_type]
    base_part = spec["parts"][0]
    col_shapes = [p.createCollisionShape(p.GEOM_BOX, halfExtents=base_part["half"])]
    vis_shapes = [p.createVisualShape(p.GEOM_BOX, halfExtents=base_part["half"],
                                      rgbaColor=base_part["color"])]
    link_masses = []
    link_cols = []
    link_vis = []
    link_pos = []
    for part in spec["parts"][1:]:
        link_cols.append(p.createCollisionShape(p.GEOM_BOX, halfExtents=part["half"]))
        link_vis.append(p.createVisualShape(p.GEOM_BOX, halfExtents=part["half"],
                                            rgbaColor=part["color"]))
        link_masses.append(0.0)
        link_pos.append(part["pos"])
    tool_id = p.createMultiBody(
        spec["mass"],
        col_shapes[0], vis_shapes[0],
        pos, p.getQuaternionFromEuler([0, 0, yaw]),
        linkMasses=link_masses,
        linkCollisionShapeIndices=link_cols,
        linkVisualShapeIndices=link_vis,
        linkPositions=link_pos,
        linkOrientations=[[0, 0, 0, 1]] * len(link_cols),
        linkInertialFramePositions=[[0, 0, 0]] * len(link_cols),
        linkInertialFrameOrientations=[[0, 0, 0, 1]] * len(link_cols),
        linkParentIndices=[0] * len(link_cols),
        linkJointTypes=[p.JOINT_FIXED] * len(link_cols),
        linkJointAxis=[[0, 0, 0]] * len(link_cols))
    # 设置摩擦
    p.changeDynamics(tool_id, -1, lateralFriction=TOOL_FRICTION, spinningFriction=0.3,
                     rollingFriction=0.01, restitution=0.0, contactProcessingThreshold=0.001)
    for li in range(len(link_cols)):
        p.changeDynamics(tool_id, li + 1, lateralFriction=TOOL_FRICTION, spinningFriction=0.3,
                         rollingFriction=0.01, restitution=0.0, contactProcessingThreshold=0.001)
    return tool_id


def spawn_random_tools():
    """在桌面上随机摆放三个工具，返回 {tool_type: tool_id} 字典。"""
    tools = {}
    placed = []  # 已放置的位置，避免重叠
    for tool_type in ["scalpel", "hemostat", "forceps"]:
        spec = TOOL_SPECS[tool_type]
        tool_h = spec["height"]
        for _ in range(50):  # 最多尝试50次找到不重叠的位置
            x = TABLE_CENTER[0] + np.random.uniform(-TABLE_HALF * 0.6, TABLE_HALF * 0.6)
            y = TABLE_CENTER[1] + np.random.uniform(-TABLE_HALF * 0.6, TABLE_HALF * 0.6)
            yaw = np.random.uniform(0, 2 * np.pi)
            # 检查与已有工具是否重叠（至少间距12cm，避免张开夹爪扫到邻接工具）
            ok = all(np.hypot(x - px, y - py) > 0.12 for px, py in placed)
            if ok:
                break
        pos = [x, y, TABLE_HEIGHT + tool_h / 2]
        tool_id = create_tool(tool_type, pos, yaw)
        tools[tool_type] = tool_id
        placed.append((x, y))
        print(f"  [工具生成] {spec['name_cn']} 位置=({x:.3f},{y:.3f}) 角度={math.degrees(yaw):.0f}°")
    return tools


def find_tool_by_name(name):
    """根据工具名称（中文或英文key）查找工具类型key。"""
    name = name.strip().lower()
    for key, spec in TOOL_SPECS.items():
        if name == key or name == spec["name_cn"] or spec["name_cn"] in name:
            return key
    return None


# 候选抓取姿态（末端朝下，手指水平）；None = 位置优先（最可靠）
GRASP_ORNS = [
    None,  # 位置优先（不约束姿态，最可靠）
    [0, np.pi, 0],
    [np.pi, 0, 0],
    [np.pi, np.pi / 2, np.pi / 2],
    [np.pi, np.pi / 2, 0],
]


def find_grasp_orn(robot, pos):
    """尝试多个抓取姿态，返回第一个可达的 (orn, joints)"""
    for orn in GRASP_ORNS:
        j = ik_solve(robot, pos, orn)
        if j is not None:
            return orn, j
    return None, None


def draw_crosshair(img, color=(0, 255, 0)):
    """在图像中心画十字准星"""
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.line(img, (cx - 15, cy), (cx + 15, cy), color, 2)
    cv2.line(img, (cx, cy - 15), (cx, cy + 15), color, 2)
    cv2.circle(img, (cx, cy), 20, color, 1)
    return img


def add_label(img, text, color=(255, 255, 255)):
    """在图像左上角添加标签"""
    cv2.putText(img, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


# ===================== 主程序 =====================
def main():
    # 连接 GUI（必须在创建相机之前）
    p.connect(p.GUI, options="--enable_tiny_renderer")
    p.setGravity(0, 0, -9.8)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())

    # ============ 可视化设置：清理 GUI 窗口 ============
    # 关闭所有调试预览通道（消除左侧三个小视角）
    p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
    # 关闭其他调试元素
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)           # 隐藏右侧控制面板
    p.configureDebugVisualizer(p.COV_ENABLE_TINY_RENDERER, 1)
    # 设置主视角（第三人称，俯瞰手术台）
    p.resetDebugVisualizerCamera(cameraDistance=1.6, cameraYaw=45, cameraPitch=-35,
                                 cameraTargetPosition=[0.5, 0.5, 0.15])

    # ============ 手术室环境 ============
    # 地面：洁净浅灰色
    p.loadURDF("plane.urdf")
    p.changeVisualShape(0, -1, rgbaColor=[0.90, 0.92, 0.94, 1])

    # 白色墙面（四面）
    wall_h = 1.5
    wall_t = 0.05
    wall_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[2.0, wall_t / 2, wall_h / 2],
                                   rgbaColor=[0.97, 0.97, 0.98, 1])
    wall_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[2.0, wall_t / 2, wall_h / 2])
    # 后墙 (y+)
    p.createMultiBody(0, wall_col, wall_vis, [0.5, 1.5, wall_h / 2])
    # 左墙 (x-)
    wall_vis2 = p.createVisualShape(p.GEOM_BOX, halfExtents=[wall_t / 2, 2.0, wall_h / 2],
                                    rgbaColor=[0.95, 0.96, 0.97, 1])
    wall_col2 = p.createCollisionShape(p.GEOM_BOX, halfExtents=[wall_t / 2, 2.0, wall_h / 2])
    p.createMultiBody(0, wall_col2, wall_vis2, [-0.5, 0.5, wall_h / 2])

    # 手术台：不锈钢桌面 + 4条金属腿
    top_thick = 0.05
    leg_w = 0.05
    leg_h = TABLE_HEIGHT - top_thick  # 0.10
    leg_inset = 0.03
    tx, ty = TABLE_CENTER
    # 桌面（不锈钢银灰色）
    tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=[TABLE_HALF, TABLE_HALF, top_thick / 2])
    tv = p.createVisualShape(p.GEOM_BOX, halfExtents=[TABLE_HALF, TABLE_HALF, top_thick / 2],
                             rgbaColor=[0.72, 0.75, 0.78, 1])
    table_id = p.createMultiBody(0, tc, tv, [tx, ty, TABLE_HEIGHT - top_thick / 2])
    p.changeDynamics(table_id, -1, lateralFriction=5.0, spinningFriction=2.0,
                     rollingFriction=0.02, restitution=0.0)
    # 蓝色手术单（铺在桌面上，薄盒）
    drape_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[TABLE_HALF - 0.01, TABLE_HALF - 0.01, 0.001],
                                    rgbaColor=[0.20, 0.45, 0.70, 1])
    p.createMultiBody(0, -1, drape_vis, [tx, ty, TABLE_HEIGHT + 0.001])
    # 4条金属腿
    leg_half = [leg_w / 2, leg_w / 2, leg_h / 2]
    lc = p.createCollisionShape(p.GEOM_BOX, halfExtents=leg_half)
    lv = p.createVisualShape(p.GEOM_BOX, halfExtents=leg_half, rgbaColor=[0.6, 0.62, 0.65, 1])
    leg_corners = [[tx + TABLE_HALF - leg_inset, ty + TABLE_HALF - leg_inset],
                   [tx + TABLE_HALF - leg_inset, ty - TABLE_HALF + leg_inset],
                   [tx - TABLE_HALF + leg_inset, ty + TABLE_HALF - leg_inset],
                   [tx - TABLE_HALF + leg_inset, ty - TABLE_HALF + leg_inset]]
    for lx, ly in leg_corners:
        lid = p.createMultiBody(0, lc, lv, [lx, ly, leg_h / 2])
        p.changeDynamics(lid, -1, lateralFriction=1.0, restitution=0.0)

    # Mayo 器械台（放在手术台右侧）
    mayo_x, mayo_y = tx + TABLE_HALF + 0.25, ty
    mayo_h = TABLE_HEIGHT + 0.10  # 器械台比桌面高10cm
    # 台面
    mayo_top_c = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.18, 0.12, 0.01])
    mayo_top_v = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.18, 0.12, 0.01],
                                     rgbaColor=[0.75, 0.77, 0.80, 1])
    p.createMultiBody(0, mayo_top_c, mayo_top_v, [mayo_x, mayo_y, mayo_h])
    # 支柱
    mayo_pole_c = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.015, height=mayo_h)
    mayo_pole_v = p.createVisualShape(p.GEOM_CYLINDER, radius=0.015, length=mayo_h,
                                      rgbaColor=[0.6, 0.62, 0.65, 1])
    p.createMultiBody(0, mayo_pole_c, mayo_pole_v, [mayo_x, mayo_y, mayo_h / 2])
    # 底座
    mayo_base_c = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.15, 0.08, 0.015])
    mayo_base_v = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.15, 0.08, 0.015],
                                      rgbaColor=[0.55, 0.57, 0.60, 1])
    p.createMultiBody(0, mayo_base_c, mayo_base_v, [mayo_x, mayo_y, 0.015])
    # 器械台上的备用器械（小金属盒装饰）
    tray_v = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.12, 0.08, 0.01],
                                 rgbaColor=[0.85, 0.85, 0.87, 1])
    p.createMultiBody(0, -1, tray_v, [mayo_x, mayo_y, mayo_h + 0.02])

    # 天花板无影灯（装饰）
    lamp_v = p.createVisualShape(p.GEOM_CYLINDER, radius=0.25, length=0.03,
                                 rgbaColor=[0.95, 0.95, 0.90, 1])
    p.createMultiBody(0, -1, lamp_v, [tx, ty, 1.2])
    lamp_arm_v = p.createVisualShape(p.GEOM_CYLINDER, radius=0.02, length=0.3,
                                     rgbaColor=[0.7, 0.7, 0.72, 1])
    p.createMultiBody(0, -1, lamp_arm_v, [tx, ty, 1.35])

    # 地面标记线（手术室定位线）
    line_v = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.005, 0.5, 0.001],
                                 rgbaColor=[0.85, 0.87, 0.89, 1])
    p.createMultiBody(0, -1, line_v, [tx, ty, 0.001])


    robot = UR5Robotiq85((0, 0.5, 0), (0, 0, 0))
    robot.load()
    robot.step_simulation = lambda: p.stepSimulation()
    # 增加夹爪手指摩擦，提升抓取稳定性；减小 contactProcessingThreshold 降低碰撞余量虚警
    # 夹爪连杆质量适中：太轻则接触力易推飞关节，太重则手臂负载大
    for finger_link in [11, 12, 13, 14, 16, 17, 18]:
        p.changeDynamics(robot.id, finger_link, mass=0.05, lateralFriction=5.0, spinningFriction=2.0,
                         rollingFriction=0.001, restitution=0.0, contactProcessingThreshold=0.001)
    # 禁用齿轮约束：直接控制所有6个夹爪关节（按URDF mimic关系），
    # 避免齿轮约束的创建时偏移在 resetJointState 后将关节拉到非预期位置
    for i in range(p.getNumConstraints()):
        cid = p.getConstraintUniqueId(i)
        try:
            p.changeConstraint(cid, maxForce=0)
        except Exception:
            pass
    # 初始姿态：上臂水平、肘部上弯，手抬在桌面上方（不穿模）
    init_pose = [0, -1.57, 1.57, -1.57, -1.57, 0]
    for jid, ang in zip(robot.arm_controllable_joints, init_pose):
        p.resetJointState(robot.id, jid, ang)
        p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, ang,
                                force=500, maxVelocity=3.0)
    reset_gripper_joints(robot, robot.gripper_range[1])
    for _ in range(120):
        reset_gripper_joints(robot, robot.gripper_range[1])
        p.stepSimulation()

    # 随机生成三个手术工具（手术刀、止血钳、镊子）
    print("\n  [工具生成] 在桌面上随机摆放三个手术工具...")
    tools = spawn_random_tools()
    for _ in range(120):
        p.stepSimulation()
    # 记录工具初始位置（用于重置）
    tool_init_poses = {}
    for t, tid in tools.items():
        pos, orn = p.getBasePositionAndOrientation(tid)
        tool_init_poses[t] = (list(pos), list(orn))

    # 当前目标工具（由指令指定）
    target_tool_type = None
    target_tool_id = None

    # 创建相机（必须在 p.connect 之后）
    main_cam = ThirdPersonCamera()
    wrist_cam = WristCamera(robot)

    # GUI 提示文字
    p.addUserDebugText("1=Scalpel  2=Hemostat  3=Forceps  |  G=GRASP  R=RESET",
                       [0, 0, 1.2], textColorRGB=[0, 0, 0], textSize=1.3)

    print("\n" + "=" * 60)
    print("  手术工具抓取系统已启动")
    print("  - 桌面上随机摆放：手术刀、止血钳、镊子")
    print("  - 选择目标工具：按 1=手术刀 / 2=止血钳 / 3=镊子")
    print("  - 按 G 键执行抓取选中的工具")
    print("  - 按 R 键重置（工具重新随机摆放）")
    print("=" * 60 + "\n")

    frame_count = 0
    grasp_triggered = False
    grasp_done = False
    auto_grasp_fired = False
    debug_text_id = None
    cv2_window_ok = False

    try:
        while True:
            p.stepSimulation()
            time.sleep(1 / 240.)
            frame_count += 1

            # ---- 实时追踪目标工具坐标 ----
            eef_state = p.getLinkState(robot.id, robot.eef_id)
            eef_pos = np.array(eef_state[0])
            if target_tool_id is not None:
                tool_pos, _ = get_tool_position(target_tool_id)
                target_name = TOOL_SPECS[target_tool_type]["name_cn"]
                dist = np.linalg.norm(eef_pos - tool_pos)
                info = (f"Target: {target_name}\n"
                        f"Tool: ({tool_pos[0]:.3f}, {tool_pos[1]:.3f}, {tool_pos[2]:.3f})\n"
                        f"EE:   ({eef_pos[0]:.3f}, {eef_pos[1]:.3f}, {eef_pos[2]:.3f})\n"
                        f"Dist: {dist:.3f} m")
            else:
                tool_pos = None
                dist = -1
                info = ("Target: [未选择]\n"
                        f"EE: ({eef_pos[0]:.3f}, {eef_pos[1]:.3f}, {eef_pos[2]:.3f})\n"
                        "按 1/2/3 选择工具")

            if debug_text_id is not None:
                p.removeUserDebugItem(debug_text_id)
            debug_text_id = p.addUserDebugText(info, [0.0, 0.0, 0.8],
                                               textColorRGB=[0, 0.5, 0], textSize=1.2)

            # 控制台每 60 帧输出一次
            if frame_count % 60 == 0 and tool_pos is not None:
                print(f"  [追踪] {target_name}=({tool_pos[0]:.3f},{tool_pos[1]:.3f},{tool_pos[2]:.3f})  "
                      f"末端=({eef_pos[0]:.3f},{eef_pos[1]:.3f},{eef_pos[2]:.3f})  "
                      f"距离={dist:.3f}m")

            # ---- 双视角渲染（隔帧渲染以提升性能）----
            if frame_count % CAM_RENDER_INTERVAL == 0:
                try:
                    main_cam.update()
                    wrist_cam.update()
                    rgb_main = main_cam.get_rgb()
                    rgb_wrist = wrist_cam.get_rgb()
                    rgb_wrist = draw_crosshair(rgb_wrist)
                    rgb_main = add_label(rgb_main, "Third-Person View")
                    rgb_wrist = add_label(rgb_wrist, "Wrist (Gripper) View")
                    combined = np.hstack([rgb_main, rgb_wrist])
                    cv2.imshow("Dual-View Monitor", cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
                    cv2_window_ok = True
                except Exception:
                    pass  # 忽略渲染错误

            # ---- 键盘交互 ----
            key = cv2.waitKey(1) & 0xFF
            keys = p.getKeyboardEvents()

            # 工具选择：1=手术刀, 2=止血钳, 3=镊子
            for k, t in [('1', 'scalpel'), ('2', 'hemostat'), ('3', 'forceps')]:
                kp = (ord(k) in keys and keys[ord(k)] & p.KEY_WAS_TRIGGERED) or (key == ord(k))
                if kp:
                    target_tool_type = t
                    target_tool_id = tools[t]
                    print(f"  [选择] 目标工具 = {TOOL_SPECS[t]['name_cn']}")

            # 按 G 触发抓取
            g_pressed = (ord('g') in keys and keys[ord('g')] & p.KEY_WAS_TRIGGERED) or \
                        (ord('G') in keys and keys[ord('G')] & p.KEY_WAS_TRIGGERED) or \
                        (key == ord('g'))

            # 自动测试模式：环境变量指定目标工具
            if os.environ.get('AUTO_GRASP') == '1' and frame_count > 60 and not auto_grasp_fired and not grasp_done:
                env_target = os.environ.get('TARGET_TOOL', 'scalpel')
                target_tool_type = find_tool_by_name(env_target) or 'scalpel'
                target_tool_id = tools[target_tool_type]
                print(f"  [自动] 目标工具 = {TOOL_SPECS[target_tool_type]['name_cn']}")
                g_pressed = True
                auto_grasp_fired = True

            # 按 R 重置
            r_pressed = (ord('r') in keys and keys[ord('r')] & p.KEY_WAS_TRIGGERED) or \
                        (ord('R') in keys and keys[ord('R')] & p.KEY_WAS_TRIGGERED) or \
                        (key == ord('r'))

            if r_pressed:
                print("\n[重置] 机械臂归位，工具重新随机摆放...")
                init_pose = [0, -1.57, 1.57, -1.57, -1.57, 0]
                for jid, ang in zip(robot.arm_controllable_joints, init_pose):
                    p.resetJointState(robot.id, jid, ang)
                    p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, ang,
                                            force=500, maxVelocity=3.0)
                robot.open_gripper()
                # 移除旧工具
                for tid in tools.values():
                    p.removeBody(tid)
                # 重新随机生成工具
                tools = spawn_random_tools()
                for _ in range(120):
                    p.stepSimulation()
                tool_init_poses = {}
                for t, tid in tools.items():
                    pos, orn = p.getBasePositionAndOrientation(tid)
                    tool_init_poses[t] = (list(pos), list(orn))
                target_tool_type = None
                target_tool_id = None
                grasp_triggered = False
                grasp_done = False
                auto_grasp_fired = False

            # G 抓取前必须先选择目标工具
            if g_pressed and not grasp_triggered and not grasp_done:
                if target_tool_id is None:
                    print("  [提示] 请先按 1/2/3 选择目标工具！")
                    continue
                tool_id = target_tool_id
                tool_type = target_tool_type
                tool_spec = TOOL_SPECS[tool_type]
                tool_height = tool_spec["height"]
                tool_radius = tool_spec["width"] / 2
                grasp_triggered = True
                print("\n" + "=" * 60)
                print(f"  >>> 收到抓取指令！目标 = {tool_spec['name_cn']} <<<")
                print("=" * 60)

                # 阶段 1：读取工具位置和朝向，移动到工具上方
                tool_pos, tool_orn = get_tool_position(tool_id)
                # 工具绕Z轴的偏航角
                tool_euler = p.getEulerFromQuaternion(tool_orn)
                tool_yaw = tool_euler[2]
                print(f"  [阶段1] 趋近：工具上方 ({tool_pos[0]:.3f}, {tool_pos[1]:.3f}, {APPROACH_HEIGHT:.3f})  角度={math.degrees(tool_yaw):.0f}°")
                # 抓取朝向：夹爪朝下，yaw跟随工具角度，确保闭合方向对准工具宽边
                grasp_orn = [np.pi, np.pi / 2, tool_yaw]
                best_j = ik_solve_simple(robot, [tool_pos[0], tool_pos[1], APPROACH_HEIGHT], grasp_orn)
                if best_j is None:
                    print("  [错误] 无法求解趋近位姿！")
                    grasp_triggered = False
                    continue
                orn_label = [f'{math.degrees(o):.0f}°' for o in grasp_orn]
                print(f"  [阶段1] 抓取姿态: {orn_label}")
                # 平滑趋近（插值避免瞬移碰撞冲击），夹爪全开
                move_to_joints(robot, best_j, robot.gripper_range[1], settle_steps=40, interp_steps=80)

                # 验证趋近是否到位
                eef_after = np.array(p.getLinkState(robot.id, robot.eef_id)[0])
                approach_err = np.linalg.norm(eef_after[:2] - tool_pos[:2])
                print(f"  [阶段1] 趋近完成，XY误差={approach_err*1000:.0f}mm")

                # 阶段 2：下降到工具顶部上方（碰撞启用，不接触工具）
                print(f"  [阶段2] 下降到工具上方（关节空间插值，防IK翻转）...")
                ee_approach = np.array(p.getLinkState(robot.id, robot.eef_id, computeForwardKinematics=1)[0])
                pad_approach = get_gripper_pad_midpoint(robot)
                pad_offset = pad_approach - ee_approach
                tool_top = TABLE_HEIGHT + tool_height
                cur_tool_pos, _ = get_tool_position(tool_id)
                # 高点和低点各解一次IK，然后插值关节角
                ee_high = [cur_tool_pos[0] - pad_offset[0], cur_tool_pos[1] - pad_offset[1], APPROACH_HEIGHT]
                pre_close_pad_z = tool_top + 0.020
                pre_close_ee_z = pre_close_pad_z - pad_offset[2]
                ee_low = [cur_tool_pos[0] - pad_offset[0], cur_tool_pos[1] - pad_offset[1], pre_close_ee_z]
                j_high = ik_solve_simple(robot, ee_high, grasp_orn)
                j_low = ik_solve_simple(robot, ee_low, grasp_orn)
                for step in range(GRASP_STEPS):
                    s = step / GRASP_STEPS
                    j_step = [j_high[j] + (j_low[j] - j_high[j]) * s for j in range(6)]
                    step_to_joints(robot, j_step, PRESHAPE_GAP)
                    if step % 30 == 0:
                        pad_now = get_gripper_pad_midpoint(robot)
                        tp, _ = get_tool_position(tool_id)
                        print(f"    下降 {step}/{GRASP_STEPS}  垫XY误差={np.linalg.norm(pad_now[:2]-tp[:2])*1000:.0f}mm  垫z={pad_now[2]:.3f}")

                # 阶段 3：闭合夹爪（手臂锁定，只控制夹爪）
                print("  [阶段3] 闭合夹爪（手臂保持稳定）...")
                tool_w = tool_spec["width"]
                # open_length → 实际间隙(mm) ≈ 1000*open_length + 8
                # grip_mid: 实际间隙 = 工具宽 + 12mm（滑入不碰）
                grip_mid = max(0.005, (tool_w + 0.012 - 0.008))
                # grip_final: 实际间隙 = 工具宽 - 2mm（每侧1mm过盈夹紧）
                grip_final = max(0.0, (tool_w - 0.002 - 0.008))  # 最小开度，最大夹紧力
                print(f"    grip_mid={grip_mid:.4f}(~{1000*grip_mid+8:.0f}mm)  "
                      f"grip_final={grip_final:.4f}(~{1000*grip_final+8:.0f}mm)  "
                      f"工具宽={tool_w*1000:.0f}mm")
                # 记录下降结束时的关节角，闭合阶段保持手臂不动
                j_hold = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
                # 调试：打印夹爪闭合方向与工具方向
                l_pad_dbg = np.array(p.getLinkState(robot.id, 12, computeForwardKinematics=1)[0])
                r_pad_dbg = np.array(p.getLinkState(robot.id, 17, computeForwardKinematics=1)[0])
                pad_dir = r_pad_dbg - l_pad_dbg
                pad_angle = math.degrees(math.atan2(pad_dir[1], pad_dir[0]))
                tool_angle_dbg = math.degrees(tool_yaw)
                print(f"    [调试] 夹爪闭合方向={pad_angle:.0f}°  工具长轴方向={tool_angle_dbg:.0f}°  "
                      f"夹角={abs(((pad_angle - tool_angle_dbg + 540) % 360) - 180):.0f}°")
                close_steps = 300
                for i in range(close_steps):
                    s = i / close_steps
                    grip_val = PRESHAPE_GAP - (PRESHAPE_GAP - grip_mid) * s
                    grip_val = max(grip_val, robot.gripper_range[0])
                    reset_gripper_joints(robot, grip_val)
                    for j, jid in enumerate(robot.arm_controllable_joints):
                        p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, j_hold[j], force=3000, maxVelocity=2.0)
                    p.stepSimulation()
                # 最终夹紧（更慢，让接触力稳定建立）
                for i in range(200):
                    gv = grip_mid - (grip_mid - grip_final) * (i / 200)
                    gv = max(gv, robot.gripper_range[0])
                    reset_gripper_joints(robot, gv)
                    for j, jid in enumerate(robot.arm_controllable_joints):
                        p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, j_hold[j], force=3000, maxVelocity=2.0)
                    p.stepSimulation()
                # 夹紧保持（100步），让摩擦力充分建立
                for _ in range(100):
                    reset_gripper_joints(robot, grip_final)
                    for j, jid in enumerate(robot.arm_controllable_joints):
                        p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, j_hold[j], force=3000, maxVelocity=2.0)
                    p.stepSimulation()

                # 阶段 4：抬起（纯关节空间插值，避免逐帧IK导致夹爪偏移松脱）
                print("  [阶段4] 抬起物品...")
                grip_lift = grip_final * 0.9  # 抬起时略微加力闭合
                tool_pos_after, _ = get_tool_position(tool_id)
                ee_lift = np.array(p.getLinkState(robot.id, robot.eef_id)[0])
                pad_lift = get_gripper_pad_midpoint(robot)
                pad_offset_lift = pad_lift - ee_lift
                lift_ee = [tool_pos_after[0] - pad_offset_lift[0],
                           tool_pos_after[1] - pad_offset_lift[1],
                           LIFT_HEIGHT - pad_offset_lift[2]]
                j_lift = ik_solve_simple(robot, lift_ee, grasp_orn)
                if j_lift is not None:
                    start_j = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
                    lift_interp = 500
                    lift_settle = 100
                    for i in range(lift_interp + lift_settle):
                        if i < lift_interp:
                            t = i / lift_interp
                            s = t * t * (3 - 2 * t)
                            cur_j = [start_j[j] + (j_lift[j] - start_j[j]) * s for j in range(6)]
                            gv = grip_final + (grip_lift - grip_final) * s
                        else:
                            cur_j = j_lift
                            gv = grip_lift
                        reset_gripper_joints(robot, gv)
                        for j, jid in enumerate(robot.arm_controllable_joints):
                            p.resetJointState(robot.id, jid, cur_j[j], targetVelocity=0)
                            p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, cur_j[j],
                                                    force=3000, maxVelocity=3.0)
                        p.stepSimulation()
                        time.sleep(1 / 240.)
                        if i % 60 == 0:
                            lift_tool2, _ = get_tool_position(tool_id)
                            lift_lpad = np.array(p.getLinkState(robot.id, 12, computeForwardKinematics=1)[0])
                            lift_rpad = np.array(p.getLinkState(robot.id, 17, computeForwardKinematics=1)[0])
                            lift_gap = np.linalg.norm(lift_lpad - lift_rpad)
                            lift_contacts = p.getContactPoints(robot.id, tool_id)
                            print(f"    抬起 {i}/{lift_interp+lift_settle}  实际间距={lift_gap*1000:.0f}mm  "
                                  f"工具z={lift_tool2[2]:.3f}  接触={len(lift_contacts) if lift_contacts else 0}")

                # 验证抓取是否成功
                for _ in range(30):
                    p.stepSimulation()
                    time.sleep(1 / 240.)
                final_tool_pos, _ = get_tool_position(tool_id)
                if final_tool_pos[2] > LIFT_HEIGHT - 0.05:
                    print(f"  ✅ 抓取成功！工具已抬起至 z={final_tool_pos[2]:.3f}")
                    p.addUserDebugText("GRASP SUCCESS!", [0, 0, 1.0],
                                       textColorRGB=[0, 0.8, 0], textSize=2.0)
                else:
                    print(f"  ❌ 抓取失败，工具 z={final_tool_pos[2]:.3f}（未抬起）")
                    p.addUserDebugText("GRASP FAILED", [0, 0, 1.0],
                                       textColorRGB=[0.9, 0, 0], textSize=2.0)

                grasp_done = True
                print("=" * 60 + "\n")

            # cv2 窗口关闭检测（仅当窗口成功创建后）
            if cv2_window_ok:
                try:
                    if cv2.getWindowProperty("Dual-View Monitor", cv2.WND_PROP_VISIBLE) < 1:
                        break
                except Exception:
                    pass

    except KeyboardInterrupt:
        print("\n[退出] 用户中断")
    finally:
        cv2.destroyAllWindows()
        p.disconnect()


if __name__ == "__main__":
    main()
