import sys, numpy as np, pybullet as p, pybullet_data
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140

p.connect(p.DIRECT)
p.setGravity(0,0,-9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.loadURDF("plane.urdf")

# 桌面参数（与 video 中完全一致）
TABLE_CENTER = [0.42, 0.5, 0.0]
TABLE_HALF_EXTENTS = [0.4, 0.4, 0.02]
TOOL_START_XY = [0.45, 0.5]

print("="*60)
print("【基准环境坐标】")
print("="*60)
print(f"桌面中心: {TABLE_CENTER}")
print(f"桌面尺寸: {TABLE_HALF_EXTENTS}")
print(f"工具目标落点: {TOOL_START_XY}")

# 加载机械臂
robot = UR5Robotiq140((0, 0.5, 0), (0, 0, 0))
robot.load()
for i, jid in enumerate(robot.arm_controllable_joints):
    p.resetJointState(robot.id, jid, robot.arm_rest_poses[i])
for _ in range(200): p.stepSimulation()

print("\n" + "="*60)
print("【机械臂原生位姿】")
print("="*60)
ee_pos, ee_orn = p.getLinkState(robot.id, robot.eef_id)[:2]
ee_euler = np.degrees(p.getEulerFromQuaternion(ee_orn))
print(f"机械臂底座: {p.getBasePositionAndOrientation(robot.id)[0]}")
print(f"初始末端位置: {[f'{v:.4f}' for v in ee_pos]}")
print(f"初始末端欧拉角: {[f'{v:.1f}°' for v in ee_euler]}")

# 测试直接给 target_xy 的目标
print("\n" + "="*60)
print("【测试：让末端走到工具正上方 15cm】")
print("="*60)
target = [0.45, 0.5, 0.25]
print(f"目标: {target}")

# 直接调用 robot 的 API，不搞花里胡哨的
for _ in range(300):
    # 姿态用 [π, 0, 0] 或者 [0, π/2, 0] 试一下
    robot.move_ee(target + [np.pi, 0, 0], 'end')
    p.stepSimulation()

actual_pos = p.getLinkState(robot.id, robot.eef_id)[0]
err = np.linalg.norm(np.array(actual_pos) - np.array(target))
print(f"目标位置: {target}")
print(f"实际位置: {[f'{v:.4f}' for v in actual_pos]}")
print(f"误差: {err*1000:.1f} mm")

# 打印各个关节的角度，看看是不是触发了限位
print("\n关节当前角度:")
for i, jid in enumerate(robot.arm_controllable_joints):
    state = p.getJointState(robot.id, jid)[0]
    print(f"  关节 {i+1}: {np.degrees(state):.1f}°")

# 渲染一张图，看看它停在哪
view = p.computeViewMatrixFromYawPitchRoll(
    cameraTargetPosition=[0.42, 0.5, 0.05], distance=1.2,
    yaw=45, pitch=-40, roll=0, upAxisIndex=2)
proj = p.computeProjectionMatrixFOV(60, 1.0, 0.05, 5.0)
_, _, rgb, _, _ = p.getCameraImage(800, 800, view, proj)
import cv2
img = np.array(rgb, dtype=np.uint8).reshape(800, 800, 4)[:, :, :3]
cv2.imwrite('/root/autodl-tmp/check_pose.png', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
print("\n✅ 图片已保存到: /root/autodl-tmp/check_pose.png")
p.disconnect()
