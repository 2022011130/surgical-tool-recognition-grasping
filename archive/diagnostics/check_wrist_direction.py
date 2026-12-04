import sys, numpy as np, pybullet as p, pybullet_data, cv2, os
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140

p.connect(p.DIRECT)
p.setGravity(0,0,-9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.loadURDF("plane.urdf")

# 建一个桌子，上面放个红球作为基准
p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.4,0.4,0.02]),
                  p.createVisualShape(p.GEOM_BOX, halfExtents=[0.4,0.4,0.02], rgbaColor=[0.9,0.9,0.9,1]),
                  [0.42, 0.5, 0.0])

target_xyz = [0.45, 0.5, 0.04]  # 桌面上的红球
vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.02, rgbaColor=[1,0,0,1])
p.createMultiBody(0, -1, vis, target_xyz)

# 加载机械臂
robot = UR5Robotiq140((0, 0.5, 0), (0, 0, 0))
robot.load()
for i, jid in enumerate(robot.arm_controllable_joints):
    p.resetJointState(robot.id, jid, robot.arm_rest_poses[i])
for _ in range(200): p.stepSimulation()

# 移动到目标正上方
GRASP_ORN = [np.pi, np.pi/2, np.pi/2]
end_z = 0.04 + 0.201
for _ in range(200):
    robot.move_ee([0.45, 0.5, end_z] + GRASP_ORN, 'end')
    robot.move_gripper(0.085)
    p.stepSimulation()

# 获取末端位姿矩阵
eef_pos = p.getLinkState(robot.id, robot.eef_id)[0]
eef_orn = p.getLinkState(robot.id, robot.eef_id)[1]
eef_mat = np.array(p.getMatrixFromQuaternion(eef_orn)).reshape(3, 3)

print("\n" + "="*50)
print("末端位姿检查 (用于腕部相机对齐)")
print("="*50)
print(f"末端位置: {[f'{v:.4f}' for v in eef_pos]}")
print(f"目标位置: {target_xyz}")
print(f"方向差(目标-末端): {[f'{target_xyz[i]-eef_pos[i]:.4f}' for i in range(3)]}")
print("\n末端旋转矩阵的各轴向量:")
print(f"  X轴: {[f'{v:.4f}' for v in eef_mat[:, 0]]}")
print(f"  Y轴: {[f'{v:.4f}' for v in eef_mat[:, 1]]}")
print(f"  Z轴: {[f'{v:.4f}' for v in eef_mat[:, 2]]}")
print("提示：朝下抓取时，哪个轴的方向最接近 (0,0,-1)？那就是相机的 forward 轴！")

# 渲染 4 个可能的相机朝向
IMG = 800
proj = p.computeProjectionMatrixFOV(60, 1.0, 0.05, 5.0)
axes = {'-Z': -eef_mat[:, 2], '+Z': eef_mat[:, 2], 
        '-Y': -eef_mat[:, 1], '+Y': eef_mat[:, 1]}

for name, forward in axes.items():
    target_pos = [eef_pos[i] + forward[i] * 0.2 for i in range(3)]
    view = p.computeViewMatrix(eef_pos, target_pos, [0,0,1])
    _, _, rgb, _, _ = p.getCameraImage(IMG, IMG, view, proj)
    img = cv2.cvtColor(np.array(rgb).reshape(IMG,IMG,4)[:,:,:3], cv2.COLOR_RGB2BGR)
    cv2.putText(img, f"Camera Axis: {name}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,255), 3)
    cv2.imwrite(f'/root/autodl-tmp/wrist_dir_{name}.png', img)
    print(f"已渲染: /root/autodl-tmp/wrist_dir_{name}.png")

p.disconnect()
