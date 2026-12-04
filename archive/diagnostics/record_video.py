#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
录制抓取流程视频（无GUI窗口，DIRECT模式渲染，保存为MP4）
"""
import os
import math
import time
import numpy as np
import pybullet as p
import pybullet_data
import cv2

from robot import UR5Robotiq85
from surgical_grasp import TOOL_SPECS, create_tool, spawn_random_tools, TABLE_HEIGHT, TABLE_CENTER, TABLE_HALF

APPROACH_HEIGHT = 0.55
LIFT_HEIGHT = 0.45
GRASP_STEPS = 150
PRESHAPE_GAP = 0.035  # 预张开：垫间距约36mm，大于所有工具宽度(10mm)但不会扫到邻接工具
IMG_W, IMG_H = 480, 360  # 视频分辨率
NEAR, FAR, FOV = 0.05, 5.0, 60

MAIN_CAM_TARGET = [TABLE_CENTER[0], TABLE_CENTER[1], TABLE_HEIGHT + 0.05]
MAIN_CAM_DIST = 1.3
MAIN_CAM_YAW = 50
MAIN_CAM_PITCH = -30

TOOL_POS = [TABLE_CENTER[0], TABLE_CENTER[1], TABLE_HEIGHT + 0.0025]
VIDEO_FILE = "grasp_demo.mp4"
FPS = 30


class MainCamera:
    def __init__(self):
        self.proj = p.computeProjectionMatrixFOV(FOV, float(IMG_W)/IMG_H, NEAR, FAR)

    def get_rgb(self):
        view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=MAIN_CAM_TARGET,
            distance=MAIN_CAM_DIST,
            yaw=MAIN_CAM_YAW, pitch=MAIN_CAM_PITCH,
            roll=0, upAxisIndex=2)
        _, _, rgb, _, _ = p.getCameraImage(IMG_W, IMG_H, view, self.proj,
                                           renderer=p.ER_TINY_RENDERER)
        return np.ascontiguousarray(np.array(rgb, dtype=np.uint8).reshape(IMG_H, IMG_W, 4)[:, :, :3])


class WristCamera:
    CAM_HEIGHT = 0.40
    FOV = 75.0

    def __init__(self, robot):
        self.robot = robot
        self.proj = p.computeProjectionMatrixFOV(self.FOV, float(IMG_W)/IMG_H, NEAR, FAR)

    def get_rgb(self):
        eef_state = p.getLinkState(self.robot.id, self.robot.eef_id)
        eef_pos = np.array(eef_state[0])
        cam_eye = [eef_pos[0], eef_pos[1], eef_pos[2] + self.CAM_HEIGHT]
        cam_target = [eef_pos[0], eef_pos[1], eef_pos[2] - 0.10]
        view = p.computeViewMatrix(
            cameraEyePosition=cam_eye,
            cameraTargetPosition=cam_target,
            cameraUpVector=[0, 1, 0])
        _, _, rgb, _, _ = p.getCameraImage(IMG_W, IMG_H, view, self.proj,
                                           renderer=p.ER_TINY_RENDERER)
        return np.ascontiguousarray(np.array(rgb, dtype=np.uint8).reshape(IMG_H, IMG_W, 4)[:, :, :3])


def reset_gripper_joints(robot, open_length):
    fa = 0.715 - math.asin((open_length - 0.010) / 0.1143)
    fa = max(0.01, min(0.80, fa))
    inner_finger = -fa
    knuckle = fa
    for jid, val in [(9, fa), (11, inner_finger), (13, knuckle),
                     (14, knuckle), (16, inner_finger), (18, knuckle)]:
        p.resetJointState(robot.id, jid, val, targetVelocity=0)
        p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, val, force=20000, maxVelocity=0.8)


def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def ik_solve_simple(robot, pos, orn_euler=None):
    """IK求解（带关节限位+当前关节种子+肩关节保护）。"""
    seed = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
    shoulder_idx = 1
    min_shoulder = -0.5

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

    if joints[shoulder_idx] < min_shoulder:
        joints = [wrap_angle(j) for j in _try(False)]
    return list(joints)


def get_gripper_pad_midpoint(robot):
    l_pad = np.array(p.getLinkState(robot.id, 12, computeForwardKinematics=1)[0])
    r_pad = np.array(p.getLinkState(robot.id, 17, computeForwardKinematics=1)[0])
    return (l_pad + r_pad) / 2


def get_pad_gap(robot):
    l_pad = np.array(p.getLinkState(robot.id, 12, computeForwardKinematics=1)[0])
    r_pad = np.array(p.getLinkState(robot.id, 17, computeForwardKinematics=1)[0])
    return np.linalg.norm(l_pad - r_pad)


def draw_crosshair(img, color=(0, 255, 0)):
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.line(img, (cx - 15, cy), (cx + 15, cy), color, 2)
    cv2.line(img, (cx, cy - 15), (cx, cy + 15), color, 2)
    cv2.circle(img, (cx, cy), 20, color, 1)
    return img


def add_label(img, text, color=(255, 255, 255)):
    cv2.putText(img, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


def capture_frame(main_cam, wrist_cam):
    rgb_main = main_cam.get_rgb()
    rgb_wrist = wrist_cam.get_rgb()
    rgb_wrist = draw_crosshair(rgb_wrist)
    rgb_main = add_label(rgb_main, "Third-Person View")
    rgb_wrist = add_label(rgb_wrist, "Wrist View")
    combined = np.ascontiguousarray(np.hstack([rgb_main, rgb_wrist]))
    return cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)


def main():
    p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.8)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setPhysicsEngineParameter(enableFileCaching=0)

    # ============ 手术室环境 ============
    p.loadURDF("plane.urdf")
    p.changeVisualShape(0, -1, rgbaColor=[0.90, 0.92, 0.94, 1])

    wall_h = 1.5
    wall_t = 0.05
    wall_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[2.0, wall_t / 2, wall_h / 2],
                                   rgbaColor=[0.97, 0.97, 0.98, 1])
    wall_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[2.0, wall_t / 2, wall_h / 2])
    p.createMultiBody(0, wall_col, wall_vis, [0.5, 1.5, wall_h / 2])
    wall_vis2 = p.createVisualShape(p.GEOM_BOX, halfExtents=[wall_t / 2, 2.0, wall_h / 2],
                                    rgbaColor=[0.95, 0.96, 0.97, 1])
    wall_col2 = p.createCollisionShape(p.GEOM_BOX, halfExtents=[wall_t / 2, 2.0, wall_h / 2])
    p.createMultiBody(0, wall_col2, wall_vis2, [-0.5, 0.5, wall_h / 2])

    # 手术台：不锈钢桌面 + 蓝色手术单 + 4金属腿
    top_thick = 0.05
    leg_w = 0.05
    leg_h = TABLE_HEIGHT - top_thick
    leg_inset = 0.03
    tx, ty = TABLE_CENTER
    tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=[TABLE_HALF, TABLE_HALF, top_thick / 2])
    tv = p.createVisualShape(p.GEOM_BOX, halfExtents=[TABLE_HALF, TABLE_HALF, top_thick / 2], rgbaColor=[0.72, 0.75, 0.78, 1])
    p.createMultiBody(0, tc, tv, [tx, ty, TABLE_HEIGHT - top_thick / 2])
    drape_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[TABLE_HALF - 0.01, TABLE_HALF - 0.01, 0.001],
                                    rgbaColor=[0.20, 0.45, 0.70, 1])
    p.createMultiBody(0, -1, drape_vis, [tx, ty, TABLE_HEIGHT + 0.001])
    leg_half = [leg_w / 2, leg_w / 2, leg_h / 2]
    lc = p.createCollisionShape(p.GEOM_BOX, halfExtents=leg_half)
    lv = p.createVisualShape(p.GEOM_BOX, halfExtents=leg_half, rgbaColor=[0.6, 0.62, 0.65, 1])
    leg_corners = [[tx + TABLE_HALF - leg_inset, ty + TABLE_HALF - leg_inset],
                   [tx + TABLE_HALF - leg_inset, ty - TABLE_HALF + leg_inset],
                   [tx - TABLE_HALF + leg_inset, ty + TABLE_HALF - leg_inset],
                   [tx - TABLE_HALF + leg_inset, ty - TABLE_HALF + leg_inset]]
    for lx, ly in leg_corners:
        p.createMultiBody(0, lc, lv, [lx, ly, leg_h / 2])

    # Mayo 器械台
    mayo_x, mayo_y = tx + TABLE_HALF + 0.25, ty
    mayo_h = TABLE_HEIGHT + 0.10
    mayo_top_c = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.18, 0.12, 0.01])
    mayo_top_v = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.18, 0.12, 0.01], rgbaColor=[0.75, 0.77, 0.80, 1])
    p.createMultiBody(0, mayo_top_c, mayo_top_v, [mayo_x, mayo_y, mayo_h])
    mayo_pole_c = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.015, height=mayo_h)
    mayo_pole_v = p.createVisualShape(p.GEOM_CYLINDER, radius=0.015, length=mayo_h, rgbaColor=[0.6, 0.62, 0.65, 1])
    p.createMultiBody(0, mayo_pole_c, mayo_pole_v, [mayo_x, mayo_y, mayo_h / 2])
    mayo_base_c = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.15, 0.08, 0.015])
    mayo_base_v = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.15, 0.08, 0.015], rgbaColor=[0.55, 0.57, 0.60, 1])
    p.createMultiBody(0, mayo_base_c, mayo_base_v, [mayo_x, mayo_y, 0.015])
    tray_v = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.12, 0.08, 0.01], rgbaColor=[0.85, 0.85, 0.87, 1])
    p.createMultiBody(0, -1, tray_v, [mayo_x, mayo_y, mayo_h + 0.02])

    # 无影灯
    lamp_v = p.createVisualShape(p.GEOM_CYLINDER, radius=0.25, length=0.03, rgbaColor=[0.95, 0.95, 0.90, 1])
    p.createMultiBody(0, -1, lamp_v, [tx, ty, 1.2])
    lamp_arm_v = p.createVisualShape(p.GEOM_CYLINDER, radius=0.02, length=0.3, rgbaColor=[0.7, 0.7, 0.72, 1])
    p.createMultiBody(0, -1, lamp_arm_v, [tx, ty, 1.35])

    # 地面标记线
    line_v = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.005, 0.5, 0.001], rgbaColor=[0.85, 0.87, 0.89, 1])
    p.createMultiBody(0, -1, line_v, [tx, ty, 0.001])

    # 机器人
    robot = UR5Robotiq85((0, 0.5, 0), (0, 0, 0))
    robot.load()
    robot.step_simulation = lambda: p.stepSimulation()
    for finger_link in [11, 12, 13, 14, 16, 17, 18]:
        p.changeDynamics(robot.id, finger_link, mass=0.05, lateralFriction=3.0, spinningFriction=1.0,
                         rollingFriction=0.001, restitution=0.0, contactProcessingThreshold=0.001)
    for i in range(p.getNumConstraints()):
        cid = p.getConstraintUniqueId(i)
        try:
            p.changeConstraint(cid, maxForce=0)
        except Exception:
            pass
    init_pose = [0, -1.57, 1.57, -1.57, -1.57, 0]
    for jid, ang in zip(robot.arm_controllable_joints, init_pose):
        p.resetJointState(robot.id, jid, ang)
        p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, ang, force=500, maxVelocity=3.0)
    reset_gripper_joints(robot, robot.gripper_range[1])
    for _ in range(120):
        reset_gripper_joints(robot, robot.gripper_range[1])
        p.stepSimulation()

    # 随机生成三个真实手术工具
    np.random.seed(42)  # 视频录制用固定种子，保证可复现
    tools = spawn_random_tools()
    for _ in range(120):
        p.stepSimulation()
    # 选择手术刀作为抓取目标（演示）
    target_type = "scalpel"
    tool_id = tools[target_type]
    tool_spec = TOOL_SPECS[target_type]
    tool_height = tool_spec["height"]
    tool_radius = tool_spec["width"] / 2
    TOOL_POS = list(p.getBasePositionAndOrientation(tool_id)[0])

    main_cam = MainCamera()
    wrist_cam = WristCamera(robot)

    # 视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(VIDEO_FILE, fourcc, FPS, (IMG_W * 2, IMG_H))

    frame_count = 0
    # 每 N 个仿真步写一帧（模拟30fps，仿真240Hz）
    WRITE_INTERVAL = 8

    def write_frame():
        nonlocal frame_count
        frame_count += 1
        if frame_count % WRITE_INTERVAL == 0:
            out.write(capture_frame(main_cam, wrist_cam))

    def step(n=1):
        for _ in range(n):
            p.stepSimulation()
            write_frame()

    print("录制开始...")
    step(60)

    grasp_orn = [np.pi, np.pi / 2, 0]

    # 阶段1：趋近
    print("  阶段1：趋近")
    best_j = ik_solve_simple(robot, [TOOL_POS[0], TOOL_POS[1], APPROACH_HEIGHT], grasp_orn)
    start_j = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
    for i in range(80):
        t = i / 80
        s = t * t * (3 - 2 * t)
        cur = [start_j[j] + (best_j[j] - start_j[j]) * s for j in range(6)]
        for j, jid in enumerate(robot.arm_controllable_joints):
            p.resetJointState(robot.id, jid, cur[j], targetVelocity=0)
            p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, cur[j], force=500, maxVelocity=6.0)
        reset_gripper_joints(robot, robot.gripper_range[1])
        step()
    for _ in range(40):
        for j, jid in enumerate(robot.arm_controllable_joints):
            p.resetJointState(robot.id, jid, best_j[j], targetVelocity=0)
            p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, best_j[j], force=2000, maxVelocity=6.0)
        reset_gripper_joints(robot, robot.gripper_range[1])
        step()

    # 阶段2：下降（关节空间插值，防止IK翻转穿模）
    print("  阶段2：下降")
    cur_tool = np.array(p.getBasePositionAndOrientation(tool_id)[0])
    pad_offset = get_gripper_pad_midpoint(robot) - np.array(p.getLinkState(robot.id, robot.eef_id, computeForwardKinematics=1)[0])
    # 在高点和低点各解一次IK，然后插值关节角（避免逐帧IK翻转）
    ee_high = [cur_tool[0] - pad_offset[0], cur_tool[1] - pad_offset[1], APPROACH_HEIGHT]
    pre_close_ee_z = (TABLE_HEIGHT + 0.025) - pad_offset[2]
    ee_low = [cur_tool[0] - pad_offset[0], cur_tool[1] - pad_offset[1], pre_close_ee_z]
    j_high = ik_solve_simple(robot, ee_high, grasp_orn)
    j_low = ik_solve_simple(robot, ee_low, grasp_orn)
    for step_i in range(GRASP_STEPS):
        s = step_i / GRASP_STEPS
        # 关节空间线性插值
        j_step = [j_high[j] + (j_low[j] - j_high[j]) * s for j in range(6)]
        for j, jid in enumerate(robot.arm_controllable_joints):
            p.resetJointState(robot.id, jid, j_step[j], targetVelocity=0)
            p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, j_step[j], force=3000, maxVelocity=4.0)
        reset_gripper_joints(robot, PRESHAPE_GAP)
        step()

    # 阶段3：闭合（手臂保持稳定，逐步闭合夹爪）
    print("  阶段3：闭合")
    tool_w = tool_spec["width"]
    # open_length → 实际间隙(mm) ≈ 1000*open_length + 8
    grip_mid = max(0.005, (tool_w + 0.012 - 0.008))
    grip_final = max(0.0003, (tool_w - 0.002 - 0.008))
    # 记录下降结束时的关节角，闭合阶段保持手臂不动
    j_hold = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
    for i in range(200):
        s = i / 200
        grip_val = PRESHAPE_GAP - (PRESHAPE_GAP - grip_mid) * s
        reset_gripper_joints(robot, grip_val)
        for j, jid in enumerate(robot.arm_controllable_joints):
            p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, j_hold[j], force=3000, maxVelocity=2.0)
        step()
    for i in range(100):
        gv = grip_mid - (grip_mid - grip_final) * (i / 100)
        reset_gripper_joints(robot, gv)
        for j, jid in enumerate(robot.arm_controllable_joints):
            p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, j_hold[j], force=3000, maxVelocity=2.0)
        step()

    # 阶段4：抬起
    print("  阶段4：抬起")
    grip_lift = grip_final * 0.9
    ee_lift = np.array(p.getLinkState(robot.id, robot.eef_id)[0])
    pad_lift = get_gripper_pad_midpoint(robot)
    pad_offset_lift = pad_lift - ee_lift
    cur_tool = np.array(p.getBasePositionAndOrientation(tool_id)[0])
    lift_ee = [cur_tool[0] - pad_offset_lift[0], cur_tool[1] - pad_offset_lift[1], LIFT_HEIGHT - pad_offset_lift[2]]
    j_lift = ik_solve_simple(robot, lift_ee, grasp_orn)
    if j_lift is not None:
        start_j = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
        for i in range(300):
            t = i / 300
            s = t * t * (3 - 2 * t)
            cur_j = [start_j[j] + (j_lift[j] - start_j[j]) * s for j in range(6)]
            gv = grip_final + (grip_lift - grip_final) * s
            for j, jid in enumerate(robot.arm_controllable_joints):
                p.resetJointState(robot.id, jid, cur_j[j], targetVelocity=0)
                p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, cur_j[j], force=3000, maxVelocity=2.0)
            reset_gripper_joints(robot, gv)
            step()
    step(60)

    out.release()
    p.disconnect()
    print(f"\n视频已保存: {VIDEO_FILE}")
    print(f"分辨率: {IMG_W*2}x{IMG_H}, FPS: {FPS}")


if __name__ == "__main__":
    main()
