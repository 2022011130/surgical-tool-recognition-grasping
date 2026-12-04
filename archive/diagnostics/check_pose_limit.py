import numpy as np, pybullet as p, pybullet_data, math
import sys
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

targets = {
    'scalpel_z0.303': [0.452, 0.443, 0.303],
    'clamp_z0.309':   [0.465, 0.468, 0.309],
}

orns = {
    'orn_1':[np.pi, np.pi/2, np.pi/2],
    'orn_2':[np.pi, np.pi/2, 0],
    'orn_3':[np.pi, 0, 0],
    'orn_4':[0, np.pi, 0],
    'orn_5':[0, -np.pi/2, 0],
    'orn_6':[np.pi, 0, np.pi/2],
    'orn_7':[np.pi, 0, -np.pi/2],
    'orn_8':[np.pi, -np.pi/2, 0],
    'orn_9':[0, np.pi/2, 0],
    'orn_10':[-np.pi/2, np.pi/2, 0],
}

for tname, pos in targets.items():
    print(f"\n===== Target: {tname} pos={pos} =====")
    for oname, orn in orns.items():
        target_q = p.getQuaternionFromEuler(orn)
        seed = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
        joints = p.calculateInverseKinematics(
            robot.id, robot.eef_id, pos, target_q,
            robot.arm_lower_limits, robot.arm_upper_limits,
            robot.arm_joint_ranges, seed, maxNumIterations=200)[:6]
        max_angle = max(abs(math.degrees(j)) for j in joints)
        flag = "✅" if max_angle <= 175 else "❌"
        print(f"  {oname}: joints={[f'{math.degrees(j):.1f}°' for j in joints]} max={max_angle:.1f}° {flag}")

p.disconnect()
