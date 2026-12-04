import sys, numpy as np, pybullet as p, pybullet_data, math
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140

p.connect(p.DIRECT)
p.setGravity(0,0,-9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.loadURDF("plane.urdf")

robot = UR5Robotiq140((0, 0.5, 0), (0, 0, 0))
robot.load()
for i, jid in enumerate(robot.arm_controllable_joints):
    p.resetJointState(robot.id, jid, robot.arm_rest_poses[i])
for _ in range(100): p.stepSimulation()

CHOSEN_ORN = [0, np.pi/2, 0]
target_pos = [0.452, 0.443, 0.38]  # 尝试下降的中间高度（指尖还没到桌面）

print("="*60)
print("【测试1】直接用 calculateInverseKinematics + 电机，试走到目标点")
print("="*60)

# 1. 手动算目标关节角
target_q = p.getQuaternionFromEuler(CHOSEN_ORN)
seed = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
joint_poses = p.calculateInverseKinematics(
    robot.id, robot.eef_id, target_pos, target_q,
    robot.arm_lower_limits, robot.arm_upper_limits,
    robot.arm_joint_ranges, seed,
    maxNumIterations=500)[:6]

print(f"目标: ({target_pos[0]:.3f}, {target_pos[1]:.3f}, {target_pos[2]:.3f})")
print(f"IK 解算的 6 个关节角: {[f'{math.degrees(j):.1f}°' for j in joint_poses]}")

# 2. 强行驱动电机 1000 步，等它到位
for i, jid in enumerate(robot.arm_controllable_joints):
    p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, joint_poses[i],
                            force=500, maxVelocity=1.0)  # 减速，防止动量过大
for _ in range(1000):
    p.stepSimulation()

# 3. 看看实际末端位置
actual_pos = p.getLinkState(robot.id, robot.eef_id)[0]
err = np.linalg.norm(np.array(actual_pos) - np.array(target_pos))
print(f"实际末端位置: ({actual_pos[0]:.3f}, {actual_pos[1]:.3f}, {actual_pos[2]:.3f})")
print(f"位置误差: {err*1000:.1f}mm")
print(f"关节状态:")
for i, jid in enumerate(robot.arm_controllable_joints):
    state = p.getJointState(robot.id, jid)[0]
    print(f"  j{i+1}: {math.degrees(state):.1f}° (目标 {math.degrees(joint_poses[i]):.1f}°)")

p.disconnect()
