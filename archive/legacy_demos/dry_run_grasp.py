#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
抓取流程空跑测试 —— 不抓取任何物体，只执行动作，检查视角和动作流程
- 第三人称视角 + 夹爪腕部视角 双画面
- 工具位置用可视化标记（无物理）
- 完整执行：趋近→下降→闭合→抬起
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

TABLE_HEIGHT = 0.15
APPROACH_HEIGHT = 0.45
LIFT_HEIGHT = 0.40
GRASP_STEPS = 150
PRESHAPE_GAP = 0.085
IMG_SIZE = 200
NEAR, FAR, FOV = 0.05, 5.0, 60
CAM_RENDER_INTERVAL = 2

MAIN_CAM_TARGET = [0.42, 0.5, TABLE_HEIGHT + 0.05]
MAIN_CAM_DIST = 1.1
MAIN_CAM_YAW = 45
MAIN_CAM_PITCH = -35

# 假工具位置（可视化标记）
TOOL_POS = [0.42, 0.50, TABLE_HEIGHT + 0.0025]


class ThirdPersonCamera:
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
    def __init__(self, robot):
        self.robot = robot
        self.proj = p.computeProjectionMatrixFOV(FOV, 1.0, NEAR, FAR)

    def update(self):
        eef_state = p.getLinkState(self.robot.id, self.robot.eef_id)
        eef_pos = np.array(eef_state[0])
        eef_orn = eef_state[1]
        eef_mat = np.array(p.getMatrixFromQuaternion(eef_orn)).reshape(3, 3)
        forward = -eef_mat[:, 2]
        up = eef_mat[:, 1]
        cam_eye = eef_pos + eef_mat[:, 2] * 0.02
        cam_target = eef_pos + forward * 0.15
        self.view = p.computeViewMatrix(
            cameraEyePosition=cam_eye.tolist(),
            cameraTargetPosition=cam_target.tolist(),
            cameraUpVector=up.tolist())

    def get_rgb(self):
        _, _, rgb, _, _ = p.getCameraImage(IMG_SIZE, IMG_SIZE, self.view, self.proj)
        return np.ascontiguousarray(np.array(rgb, dtype=np.uint8).reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3])


def reset_gripper_joints(robot, open_length):
    fa = 0.715 - math.asin((open_length - 0.010) / 0.1143)
    fa = max(0.01, min(0.79, fa))
    inner_finger = -fa
    knuckle = fa
    for jid, val in [(9, fa), (11, inner_finger), (13, knuckle),
                     (14, knuckle), (16, inner_finger), (18, knuckle)]:
        p.resetJointState(robot.id, jid, val, targetVelocity=0)
        p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, val, force=20000, maxVelocity=0.8)


def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def ik_solve_simple(robot, pos, orn_euler=None):
    if orn_euler is not None:
        target_q = p.getQuaternionFromEuler(orn_euler)
        joints = p.calculateInverseKinematics(robot.id, robot.eef_id, pos, target_q, maxNumIterations=300)[:6]
    else:
        joints = p.calculateInverseKinematics(robot.id, robot.eef_id, pos, maxNumIterations=300)[:6]
    return [wrap_angle(j) for j in joints]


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


def render_cameras(main_cam, wrist_cam, frame):
    if frame % CAM_RENDER_INTERVAL != 0:
        return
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
        cv2.waitKey(1)
    except Exception as e:
        print(f"  [渲染错误] {e}")


def step_with_render(robot, main_cam, wrist_cam, frame, gripper_val=None):
    if gripper_val is not None:
        reset_gripper_joints(robot, gripper_val)
    p.stepSimulation()
    time.sleep(1 / 240.)
    render_cameras(main_cam, wrist_cam, frame)
    return frame + 1


def main():
    p.connect(p.GUI, options="--enable_tiny_renderer")
    p.setGravity(0, 0, -9.8)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)  # 隐藏PyBullet自带调试面板（左侧3个小窗）

    p.loadURDF("plane.urdf")

    # 工作台
    tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, TABLE_HEIGHT / 2])
    tv = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, TABLE_HEIGHT / 2], rgbaColor=[0.85, 0.78, 0.65, 1])
    p.createMultiBody(0, tc, tv, [0.42, 0.5, TABLE_HEIGHT / 2])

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
    init_pose = [0, -math.pi/3, math.pi/2, -math.pi/2, -math.pi/2, 0]
    for jid, ang in zip(robot.arm_controllable_joints, init_pose):
        p.resetJointState(robot.id, jid, ang)
        p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, ang, force=500, maxVelocity=3.0)
    reset_gripper_joints(robot, robot.gripper_range[1])
    for _ in range(120):
        reset_gripper_joints(robot, robot.gripper_range[1])
        p.stepSimulation()

    # 可视化工具标记（无碰撞体，仅视觉，红色透明框）
    vis_handle = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.055, 0.005, 0.0025], rgbaColor=[1, 0, 0, 0.6])
    vis_blade = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.025, 0.005, 0.0002], rgbaColor=[0.8, 0.8, 0.2, 0.6])
    marker_id = p.createMultiBody(0, -1, vis_handle, TOOL_POS,
                                   p.getQuaternionFromEuler([0, 0, 0]),
                                   linkMasses=[0.0],
                                   linkCollisionShapeIndices=[-1],
                                   linkVisualShapeIndices=[vis_blade],
                                   linkPositions=[[0.08, 0, 0]],
                                   linkOrientations=[[0, 0, 0, 1]],
                                   linkInertialFramePositions=[[0, 0, 0]],
                                   linkInertialFrameOrientations=[[0, 0, 0, 1]],
                                   linkParentIndices=[0],
                                   linkJointTypes=[p.JOINT_FIXED],
                                   linkJointAxis=[[0, 0, 0]])

    # 相机
    main_cam = ThirdPersonCamera()
    wrist_cam = WristCamera(robot)

    p.addUserDebugText("DRY-RUN: No grasp, just motion", [0, 0, 1.2], textColorRGB=[1, 0, 0], textSize=1.5)
    p.addUserDebugText("Tool position (visual marker)", TOOL_POS, textColorRGB=[1, 0, 0], textSize=1.0)

    print("\n" + "=" * 60)
    print("  空跑测试：仅执行抓取动作，不抓取物体")
    print("  - 红色透明框 = 工具位置标记（无物理）")
    print("  - 左侧3个小窗是PyBullet自带调试相机，已隐藏")
    print("  - OpenCV窗口 'Dual-View Monitor' = 第三人称 + 腕部视角")
    print("  等待2秒后开始...")
    print("=" * 60 + "\n")

    frame = 0
    for _ in range(120):
        frame = step_with_render(robot, main_cam, wrist_cam, frame)

    grasp_orn = [np.pi, np.pi / 2, 0]

    # ========== 阶段1：趋近 ==========
    print("\n>>> [阶段1] 趋近：移动到工具上方")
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
        p.stepSimulation()
        time.sleep(1 / 240.)
        frame = step_with_render(robot, main_cam, wrist_cam, frame)
    for _ in range(40):
        for j, jid in enumerate(robot.arm_controllable_joints):
            p.resetJointState(robot.id, jid, best_j[j], targetVelocity=0)
            p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, best_j[j], force=2000, maxVelocity=6.0)
        reset_gripper_joints(robot, robot.gripper_range[1])
        p.stepSimulation()
        time.sleep(1 / 240.)
        frame = step_with_render(robot, main_cam, wrist_cam, frame)
    eef_after = np.array(p.getLinkState(robot.id, robot.eef_id)[0])
    print(f"    趋近完成，EE=({eef_after[0]:.3f},{eef_after[1]:.3f},{eef_after[2]:.3f})")

    # ========== 阶段2：下降 ==========
    print("\n>>> [阶段2] 下降到工具上方（夹爪全开）")
    ee_approach = np.array(p.getLinkState(robot.id, robot.eef_id, computeForwardKinematics=1)[0])
    pad_approach = get_gripper_pad_midpoint(robot)
    pad_offset = pad_approach - ee_approach
    pre_close_pad_z = TABLE_HEIGHT + 0.005 + 0.020  # 工具顶上方20mm
    pre_close_ee_z = pre_close_pad_z - pad_offset[2]
    for step in range(GRASP_STEPS):
        target_z_cur = APPROACH_HEIGHT + (pre_close_ee_z - APPROACH_HEIGHT) * (step / GRASP_STEPS)
        j_step = ik_solve_simple(robot, [TOOL_POS[0] - pad_offset[0], TOOL_POS[1] - pad_offset[1], target_z_cur], grasp_orn)
        for j, jid in enumerate(robot.arm_controllable_joints):
            p.resetJointState(robot.id, jid, j_step[j])
        ee_mid = np.array(p.getLinkState(robot.id, robot.eef_id, computeForwardKinematics=1)[0])
        pad_mid = get_gripper_pad_midpoint(robot)
        off_mid = pad_mid - ee_mid
        j_step = ik_solve_simple(robot, [TOOL_POS[0]-off_mid[0], TOOL_POS[1]-off_mid[1], target_z_cur], grasp_orn)
        for j, jid in enumerate(robot.arm_controllable_joints):
            p.resetJointState(robot.id, jid, j_step[j], targetVelocity=0)
            p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, j_step[j], force=3000, maxVelocity=4.0)
        reset_gripper_joints(robot, PRESHAPE_GAP)
        p.stepSimulation()
        time.sleep(1 / 240.)
        frame = step_with_render(robot, main_cam, wrist_cam, frame)
        if step % 30 == 0:
            pad_now = get_gripper_pad_midpoint(robot)
            print(f"    下降 {step}/{GRASP_STEPS}  垫z={pad_now[2]:.3f}")

    # ========== 阶段3：闭合（空跑，无工具接触） ==========
    print("\n>>> [阶段3] 闭合夹爪（空跑，无接触）")
    grip_mid = 0.020
    grip_final = 0.007
    target_pad_z = TABLE_HEIGHT + 0.020
    pad_start_z = get_gripper_pad_midpoint(robot)[2]
    close_steps = 200
    for i in range(close_steps):
        s = i / close_steps
        target_z_pad = pad_start_z + (target_pad_z - pad_start_z) * s
        target_z_pad = max(target_z_pad, TABLE_HEIGHT + 0.002)
        grip_val = PRESHAPE_GAP - (PRESHAPE_GAP - grip_mid) * s
        reset_gripper_joints(robot, grip_val)
        ee_now = np.array(p.getLinkState(robot.id, robot.eef_id, computeForwardKinematics=1)[0])
        pad_now = get_gripper_pad_midpoint(robot)
        off_now = pad_now - ee_now
        ee_target = [TOOL_POS[0] - off_now[0], TOOL_POS[1] - off_now[1], target_z_pad - off_now[2]]
        j_step = ik_solve_simple(robot, ee_target, grasp_orn)
        for j, jid in enumerate(robot.arm_controllable_joints):
            p.resetJointState(robot.id, jid, j_step[j], targetVelocity=0)
            p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, j_step[j], force=3000, maxVelocity=4.0)
        p.stepSimulation()
        time.sleep(1 / 240.)
        frame = step_with_render(robot, main_cam, wrist_cam, frame)
        if i % 40 == 0:
            gap = get_pad_gap(robot)
            print(f"    闭合 {i}/{close_steps}  开度={grip_val*1000:.0f}mm  实际间距={gap*1000:.0f}mm  垫z={pad_now[2]:.3f}")
    # 继续闭合到 grip_final
    for i in range(100):
        gv = grip_mid - (grip_mid - grip_final) * (i / 100)
        reset_gripper_joints(robot, gv)
        p.stepSimulation()
        time.sleep(1 / 240.)
        frame = step_with_render(robot, main_cam, wrist_cam, frame)
    gap = get_pad_gap(robot)
    print(f"    闭合完成，开度={grip_final*1000:.0f}mm  实际间距={gap*1000:.0f}mm")

    # ========== 阶段4：抬起 ==========
    print("\n>>> [阶段4] 抬起")
    grip_lift = grip_final * 0.9
    ee_lift = np.array(p.getLinkState(robot.id, robot.eef_id)[0])
    pad_lift = get_gripper_pad_midpoint(robot)
    pad_offset_lift = pad_lift - ee_lift
    lift_ee = [TOOL_POS[0] - pad_offset_lift[0], TOOL_POS[1] - pad_offset_lift[1], LIFT_HEIGHT - pad_offset_lift[2]]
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
            p.stepSimulation()
            time.sleep(1 / 240.)
            frame = step_with_render(robot, main_cam, wrist_cam, frame)
            if i % 60 == 0:
                print(f"    抬起 {i}/300  开度={gv*1000:.0f}mm")
        print("    抬起完成")

    print("\n" + "=" * 60)
    print("  空跑流程完成！按任意键关闭窗口...")
    print("=" * 60)

    # 保持显示，等待用户按键
    while True:
        p.stepSimulation()
        time.sleep(1 / 240.)
        frame = step_with_render(robot, main_cam, wrist_cam, frame)
        key = cv2.waitKey(1) & 0xFF
        if key != 255:
            break
        keys = p.getKeyboardEvents()
        if ord('q') in keys and keys[ord('q')] & p.KEY_WAS_TRIGGERED:
            break

    cv2.destroyAllWindows()
    p.disconnect()


if __name__ == "__main__":
    main()
