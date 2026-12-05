# -*- coding: utf-8 -*-
"""完整 PiPER PyBullet 抓取测试（DIRECT 模式，无真机）"""
import os, math, sys
import numpy as np
import pybullet as p
import pybullet_data

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)

from core.robot import Piper6DoF
import demo_grasp as dg

# === 基础配置 ===
p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.8)
p.setTimeStep(1/240)
p.setPhysicsEngineParameter(numSolverIterations=100)
p.loadURDF("plane.urdf")

# === 台面（与 demo 同一套配置，否则器械会生成在另一个高度） ===
TABLE_H = dg.TABLE_HEIGHT
TABLE_CENTER = dg.TABLE_CENTER
TABLE_HALF = dg.TABLE_HALF
top_h = 0.05
p.createMultiBody(0,
    p.createCollisionShape(p.GEOM_BOX, halfExtents=[TABLE_HALF, TABLE_HALF, top_h/2]),
    p.createVisualShape(p.GEOM_BOX, halfExtents=[TABLE_HALF, TABLE_HALF, top_h/2], rgbaColor=[0.72,0.75,0.78,1.0]),
    [TABLE_CENTER[0], TABLE_CENTER[1], TABLE_H - top_h/2])
p.createMultiBody(0, -1,
    p.createVisualShape(p.GEOM_BOX, halfExtents=[TABLE_HALF-0.01, TABLE_HALF-0.01, 0.0005],
                        rgbaColor=list(dg.CFG.DRAPE_RGB) + [1.0]),
    [TABLE_CENTER[0], TABLE_CENTER[1], TABLE_H - 0.0003])

# === 初始化 PiPER（与 demo 相同安装位姿：装在桌面高度、近桌边） ===
print("Loading PiPER...")
BASE_POS = (0.15, 0.5, dg.TABLE_HEIGHT)
robot = Piper6DoF(BASE_POS, (0, 0, 0))
robot.load()
print(f"PiPER loaded: id={robot.id} eef_id={robot.eef_id} num_dofs={robot.arm_num_dofs}")
print(f"arm_rest_poses (offset) = {[round(math.degrees(q),2) for q in robot.arm_rest_poses]} deg")

# 验证零位 FK
for j in range(6):
    p.resetJointState(robot.id, robot.arm_controllable_joints[j], robot.arm_rest_poses[j])
p.stepSimulation()
ee = p.getLinkState(robot.id, robot.eef_id, computeForwardKinematics=True)[4]
ee_local = [ee[i] - BASE_POS[i] for i in range(3)]
print(f"FK at zero phys: ({ee_local[0]*1000:.3f}, {ee_local[1]*1000:.3f}, {ee_local[2]*1000:.3f}) mm")
print(f"Manual ref:      (56.128, 0, 213.266) mm  "
      f"err={math.hypot(ee_local[0]*1000-56.128, ee_local[2]*1000-213.266):.3f} mm")

# === 摆放器械 ===
tools = dg.spawn_random_tools()
print(f"Tools spawned: {list(tools.keys())}")
for _ in range(300):
    p.stepSimulation()

# === Piper 专用 IK 函数 ===
def ik_piper(pos, orn_euler, use_limit=True):
    """PiPER IK: 用 URDF 侧限位求解，得到 θ_i 后转 physical_angle 校验"""
    seed = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
    target_q = p.getQuaternionFromEuler(orn_euler)
    urdf_low = list(robot.arm_lower_limits)
    urdf_high = list(robot.arm_upper_limits)
    urdf_range = [hi - lo for lo, hi in zip(urdf_low, urdf_high)]

    q_urdf = p.calculateInverseKinematics(
        robot.id, robot.eef_id, pos, target_q,
        lowerLimits=urdf_low, upperLimits=urdf_high,
        jointRanges=urdf_range, restPoses=seed, maxNumIterations=500)[:6]

    # 转物理角度校验
    phys_q = robot.urdf_q_to_physical(q_urdf)
    ok, violated = robot.check_physical_limits(phys_q)
    if use_limit and not ok:
        return None, f"物理关节超限: j{violated} phys={[round(math.degrees(phys_q[i]),1) for i in violated]}"

    # 校验残差
    prev = [p.getJointState(robot.id, j) for j in robot.arm_controllable_joints]
    for jid, ang in zip(robot.arm_controllable_joints, q_urdf):
        p.resetJointState(robot.id, jid, ang, targetVelocity=0)
    ee_pos = np.array(p.getLinkState(robot.id, robot.eef_id, computeForwardKinematics=True)[0])
    for jid, st in zip(robot.arm_controllable_joints, prev):
        p.resetJointState(robot.id, jid, st[0], targetVelocity=st[1])
    err = float(np.linalg.norm(ee_pos - np.asarray(pos)))
    if err > 0.01:   # 10 mm tolerance
        return None, f"残差 {err*1000:.1f} mm > 10 mm"
    return list(q_urdf), err

# === IK 测试 ===
print("\n--- IK Solve Tests ---")
test_targets = [
    ("front",      [0.4, 0.5, 0.35],              (0, math.pi/2, 0)),
    ("front-low",  [0.4, 0.5, TABLE_H + 0.05],   (0, math.pi/2, 0)),
    ("left-low",   [0.3, 0.7, TABLE_H + 0.05],    (0, math.pi/2, 0.2)),
    ("right-low",  [0.7, 0.3, TABLE_H + 0.05],    (0, math.pi/2, -0.2)),
]
for name, pos, orn in test_targets:
    q, info = ik_piper(pos, orn, use_limit=True)
    if q is not None:
        phys_q = robot.urdf_q_to_physical(q)
        print(f"  {name}: OK  残差={info*1000:.2f}mm  物理角={[round(math.degrees(x),1) for x in phys_q]}°")
    else:
        print(f"  {name}: FAIL  {info}")

# === 真实器械抓取趋近 ===
print("\n--- Approach & Descend Test ---")
for tool_type, tool_id in list(tools.items())[:2]:
    tc = dg.get_tool_center(tool_id, tool_type)
    approach = [tc[0], tc[1], tc[2] + 0.10]
    grasp_pt = [tc[0], tc[1], tc[2] + 0.02]
    orn = (0, math.pi/2, 0)

    print(f"\n  Tool {tool_type}: center={[round(x*1000,1) for x in tc]} mm")
    # 回零
    for j in range(6):
        p.setJointMotorControl2(robot.id, robot.arm_controllable_joints[j],
                                p.POSITION_CONTROL, robot.arm_rest_poses[j], force=300, maxVelocity=1.5)
    for _ in range(120): p.stepSimulation()

    # 趋近
    q_app, err_app = ik_piper(approach, orn, use_limit=True)
    if q_app is not None:
        print(f"    Approach IK: OK  残差={err_app*1000:.2f}mm")
        for j in range(6):
            p.setJointMotorControl2(robot.id, robot.arm_controllable_joints[j],
                                    p.POSITION_CONTROL, q_app[j], force=300, maxVelocity=1.5)
        for _ in range(120): p.stepSimulation()
        ee_now = p.getLinkState(robot.id, robot.eef_id, computeForwardKinematics=True)[4]
        print(f"    After approach: EE={[round(x*1000,1) for x in ee_now]} mm")
    else:
        print(f"    Approach IK FAIL: {err_app}")
        continue

    # 下降
    q_grasp, err_grasp = ik_piper(grasp_pt, orn, use_limit=True)
    if q_grasp is not None:
        print(f"    Grasp IK: OK  残差={err_grasp*1000:.2f}mm")
        for j in range(6):
            p.setJointMotorControl2(robot.id, robot.arm_controllable_joints[j],
                                    p.POSITION_CONTROL, q_grasp[j], force=300, maxVelocity=1.5)
        for _ in range(120): p.stepSimulation()
        ee_now = p.getLinkState(robot.id, robot.eef_id, computeForwardKinematics=True)[4]
        print(f"    After descend:  EE={[round(x*1000,1) for x in ee_now]} mm")
    else:
        print(f"    Grasp IK FAIL: {err_grasp}")

p.disconnect()
print("\nDone.")
