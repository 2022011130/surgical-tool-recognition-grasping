import sys, numpy as np, pybullet as p, pybullet_data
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
for _ in range(200): p.stepSimulation()

GRASP_ORN = [np.pi, np.pi/2, np.pi/2]
target_pos = [0.45, 0.5, 0.24]
target_action = target_pos + GRASP_ORN

print("=" * 50)
print("检查 IK 求解情况")
print("=" * 50)

# 1. 用 PyBullet 的 calculateInverseKinematics 单独算一次
joint_poses = p.calculateInverseKinematics(
    robot.id, robot.eef_id, target_pos, 
    p.getQuaternionFromEuler(GRASP_ORN),
    robot.arm_lower_limits, robot.arm_upper_limits,
    robot.arm_joint_ranges, robot.arm_rest_poses,
    maxNumIterations=100)

print(f"IK 算出的前 6 个关节角: {[f'{np.degrees(x):.1f}°' for x in joint_poses[:6]]}")

# 2. 强行把这些角度设给电机，然后步进 500 次
for i, jid in enumerate(robot.arm_controllable_joints):
    p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, joint_poses[i],
                            force=150, maxVelocity=3.15)
for _ in range(500):
    p.stepSimulation()

actual_pos = p.getLinkState(robot.id, robot.eef_id)[0]
print(f"步进后实际末端位置: {[f'{v:.4f}' for v in actual_pos]}")
print(f"目标位置: {target_pos}")
err = np.linalg.norm(np.array(actual_pos) - np.array(target_pos))
print(f"IK 误差: {err*1000:.1f} mm")

p.disconnect()
