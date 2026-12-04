#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
学术级演示视频 v3 — 全部使用真实几何 + 实测数据

核心事实（都来自实测）：
- 抓取姿态: [π, π/2, π/2]   （8 姿态实测，IK err=0.000）
- 夹爪朝向: -z（朝下），指尖伸出 0.201m
- 工具摆放: 竖直（不旋转）
- 抓取高度: 工具高度 60%（实测抬升 142.9mm）
- 真实物理: m=0.2kg, μ=0.3

每个工具 6 阶段共 18 秒:
  Ready → Detecting → Approach → Descend → Grasp → Lift
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, imageio
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140
from ultralytics import YOLO

TOOL_MESH_DIR = '/root/autodl-tmp/models/edinburgh_real_tools'
YOLO_PATH = '/root/autodl-tmp/sim_full_pipeline/runs/sim_tools/weights/best.pt'
OUTPUT_DIR = '/root/autodl-tmp/final_demo_v3'
os.makedirs(OUTPUT_DIR, exist_ok=True)

TOOLS = [
    {'name': 'scalpel', 'mesh': 'scalpel1.obj', 'color': [0.9, 0.2, 0.2, 1]},
    {'name': 'clamp',   'mesh': 'clamp1.obj',   'color': [0.2, 0.5, 0.9, 1]},
]

GRASP_ORN = [np.pi, np.pi/2, np.pi/2]   # 实测：IK 完美，夹爪朝下
FINGER_LEN = 0.201                       # 实测：末端到指尖距离
GRASP_RATIO = 0.6                        # 实测：工具高度 60% 处

TOOL_MASS = 0.2
LATERAL_FRICTION = 0.3
SPINNING_FRICTION = 0.05
ROLLING_FRICTION = 0.01

IMG_SIZE = 800
FPS = 30

CAMERA_KW = dict(
    cameraTargetPosition=[0.42, 0.5, 0.12],
    distance=1.1, yaw=45, pitch=-32, roll=0,
)

print("📦 加载 YOLO ...")
yolo = YOLO(YOLO_PATH)
print("✅ YOLO 加载完成")


class DemoSim:
    def __init__(self):
        p.connect(p.DIRECT)
        p.setGravity(0, 0, -9.8)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.loadURDF("plane.urdf")
        p.changeVisualShape(0, -1, rgbaColor=[0.92, 0.93, 0.95, 1])

        # 桌子
        tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02])
        tv = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02],
                                 rgbaColor=[0.9, 0.85, 0.75, 1])
        p.createMultiBody(0, tc, tv, [0.42, 0.5, 0.0])

        # 机器人
        self.robot = UR5Robotiq140((0, 0.5, 0), (0, 0, 0))
        self.robot.load()
        for i, jid in enumerate(self.robot.arm_controllable_joints):
            p.resetJointState(self.robot.id, jid, self.robot.arm_rest_poses[i])
        for _ in range(200):
            p.stepSimulation()

        # 相机
        self.view = p.computeViewMatrixFromYawPitchRoll(
            upAxisIndex=2, **CAMERA_KW)
        self.proj = p.computeProjectionMatrixFOV(60, 1.0, 0.05, 5.0)
        self.tool_id = None

    def add_tool(self, mesh_name, pos_xy, color):
        path = os.path.join(TOOL_MESH_DIR, mesh_name)
        tc = p.createCollisionShape(p.GEOM_MESH, fileName=path)
        tv = p.createVisualShape(p.GEOM_MESH, fileName=path, rgbaColor=color)
        tid = p.createMultiBody(TOOL_MASS, tc, tv,
                                [pos_xy[0], pos_xy[1], 0.2],
                                p.getQuaternionFromEuler([0, 0, 0]))
        p.changeDynamics(tid, -1,
                         lateralFriction=LATERAL_FRICTION,
                         spinningFriction=SPINNING_FRICTION,
                         rollingFriction=ROLLING_FRICTION)
        for _ in range(1500):
            p.stepSimulation()
        self.tool_id = tid
        return tid

    def get_image(self):
        _, _, rgb, _, _ = p.getCameraImage(IMG_SIZE, IMG_SIZE, self.view, self.proj)
        return np.array(rgb, dtype=np.uint8)

    def step(self, n=1):
        for _ in range(n):
            p.stepSimulation()

    def move_ee(self, pos, gripper=0.085):
        for _ in range(2):
            self.robot.move_ee(list(pos) + GRASP_ORN, 'end')
            self.robot.move_gripper(gripper)
            p.stepSimulation()

    def get_ee(self):
        return list(p.getLinkState(self.robot.id, self.robot.eef_id)[0])

    def get_tool_aabb(self):
        return p.getAABB(self.tool_id)

    def get_tool_z(self):
        return p.getBasePositionAndOrientation(self.tool_id)[0][2]

    def contacts(self):
        c = p.getContactPoints(self.tool_id, self.robot.id)
        return len(c), sum(x[9] for x in c)

    def close(self):
        p.disconnect()


def yolo_detect(image, expected):
    results = yolo(image, conf=0.35, verbose=False)
    best, all_det = None, []
    for r in results:
        if r.boxes is None:
            continue
        for b in r.boxes:
            cls = int(b.cls[0])
            conf = float(b.conf[0])
            name = r.names[cls]
            xyxy = b.xyxy[0].cpu().numpy().tolist()
            det = {'class': name, 'conf': conf, 'bbox': xyxy}
            all_det.append(det)
            if expected in name.lower():
                if best is None or conf > best['conf']:
                    best = det
    if best is None and all_det:
        best = max(all_det, key=lambda d: d['conf'])
    return best, all_det


def render(sim, name, phase, frame, yb=None, ya=None):
    img = sim.get_image()
    if ya:
        for det in ya:
            x1, y1, x2, y2 = [int(v) for v in det['bbox']]
            is_t = yb and det['class'] == yb['class']
            c = (0, 255, 0) if is_t else (100, 100, 255)
            t = 3 if is_t else 2
            cv2.rectangle(img, (x1, y1), (x2, y2), c, t)
            label = f"{det['class']} {det['conf']:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img, (x1, y1-th-10), (x1+tw+10, y1), c, -1)
            cv2.putText(img, label, (x1+5, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    h, w = img.shape[:2]
    ov = img.copy()
    cv2.rectangle(ov, (0, 0), (w, 175), (15, 20, 30), -1)
    img = cv2.addWeighted(ov, 0.55, img, 0.45, 0)

    cv2.putText(img, f"Task: Pick up {name.upper()}", (20, 35),
                cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 255, 255), 2)
    pcolors = {'Ready': (180, 180, 180), 'Detecting': (0, 200, 255),
               'Detected': (0, 255, 0), 'Approach': (100, 200, 255),
               'Descend': (255, 200, 50), 'Grasp': (255, 150, 50),
               'Lift': (100, 255, 100), 'Done': (100, 255, 100)}
    c = pcolors.get(phase, (255, 255, 255))
    cv2.putText(img, f"Phase: {phase}", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
    cv2.putText(img, f"Frame: {frame}", (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    if yb:
        cv2.putText(img, f"Detected: {yb['class']} ({yb['conf']:.2f})",
                    (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    nc, f = sim.contacts()
    cc = (0, 255, 0) if nc > 0 else (150, 150, 150)
    cv2.putText(img, f"Contacts: {nc}  Force: {f:.1f}N", (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, cc, 2)
    return img


def run(tool_cfg):
    name = tool_cfg['name']
    print(f"\n{'='*60}\n🎬 {name.upper()}\n{'='*60}")

    sim = DemoSim()
    print(f"  加载工具 ...")
    sim.add_tool(tool_cfg['mesh'], [0.45, 0.5], tool_cfg['color'])
    aabb_min, aabb_max = sim.get_tool_aabb()
    tool_h = aabb_max[2] - aabb_min[2]
    cx = (aabb_min[0] + aabb_max[0]) / 2
    cy = (aabb_min[1] + aabb_max[1]) / 2
    grasp_z = aabb_min[2] + tool_h * GRASP_RATIO
    end_z = grasp_z + FINGER_LEN
    approach_z = end_z + 0.15

    print(f"  工具 AABB: z=[{aabb_min[2]:.3f}, {aabb_max[2]:.3f}], 高度={tool_h:.3f}")
    print(f"  抓取 z={grasp_z:.3f}, 末端 z={end_z:.3f}, 接近 z={approach_z:.3f}")

    frames = []
    fc = 0

    # 阶段 1: Ready (60 帧)
    print("  📷 Ready")
    start_ee = sim.get_ee()
    for _ in range(60):
        sim.step(2)
        frames.append(render(sim, name, "Ready", fc))
        fc += 1

    # 阶段 2: Detecting (90 帧)
    print("  🔍 Detecting")
    yb, ya = None, []
    for i in range(90):
        if i % 5 == 0:
            yb, ya = yolo_detect(sim.get_image(), name)
        sim.step(2)
        ph = "Detected" if yb and i > 30 else "Detecting"
        frames.append(render(sim, name, ph, fc, yb, ya))
        fc += 1

    # 阶段 3: Approach (120 帧) —— 从初始末端水平移动到工具正上方
    print("  🦾 Approach")
    target = [cx, cy, approach_z]
    for i in range(120):
        t = i / 120
        pos = [start_ee[j] + (target[j] - start_ee[j]) * t for j in range(3)]
        sim.move_ee(pos, 0.085)
        sim.step(1)
        if i % 8 == 0:
            yb, ya = yolo_detect(sim.get_image(), name)
        frames.append(render(sim, name, "Approach", fc, yb, ya))
        fc += 1

    # 阶段 4: Descend (80 帧) —— 垂直下降到抓取高度
    print("  ⬇️ Descend")
    for i in range(80):
        t = i / 80
        pos = [cx, cy, approach_z + (end_z - approach_z) * t]
        sim.move_ee(pos, 0.085)
        sim.step(1)
        if i % 8 == 0:
            yb, ya = yolo_detect(sim.get_image(), name)
        frames.append(render(sim, name, "Descend", fc, yb, ya))
        fc += 1

    # 阶段 5: Grasp (80 帧) —— 闭合夹爪
    print("  ✋ Grasp")
    for i in range(80):
        t = i / 80
        g = 0.085 * (1 - t)
        sim.move_ee([cx, cy, end_z], g)
        sim.step(2)
        if i % 8 == 0:
            yb, ya = yolo_detect(sim.get_image(), name)
        frames.append(render(sim, name, "Grasp", fc, yb, ya))
        fc += 1

    nc, f = sim.contacts()
    print(f"    闭合后接触: {nc}点 / {f:.1f}N")

    # 阶段 6: Lift (100 帧) —— 抬起
    print("  ⬆️ Lift")
    z_before = sim.get_tool_z()
    for i in range(100):
        t = i / 100
        pos = [cx, cy, end_z + 0.15 * t]
        sim.move_ee(pos, 0.0)
        sim.step(1)
        frames.append(render(sim, name, "Lift", fc, yb, ya))
        fc += 1
    z_after = sim.get_tool_z()
    lifted = (z_after - z_before) * 1000

    # 阶段 7: Done (60 帧) —— 保持
    print("  🎬 Done")
    for _ in range(60):
        sim.move_ee([cx, cy, end_z + 0.15], 0.0)
        sim.step(2)
        frames.append(render(sim, name, "Done", fc, yb, ya))
        fc += 1

    out = os.path.join(OUTPUT_DIR, f'{name}_demo.mp4')
    writer = imageio.get_writer(out, fps=FPS)
    for f in frames:
        writer.append_data(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.close()

    nc2, f2 = sim.contacts()
    print(f"  📹 {out}")
    print(f"  帧数: {len(frames)}, 时长: {len(frames)/FPS:.1f}s")
    print(f"  工具抬升: {lifted:+.1f} mm")
    print(f"  最终接触: {nc2}点 / {f2:.1f}N")

    sim.close()
    return {'tool': name, 'video': out, 'frames': len(frames),
            'lifted_mm': lifted, 'contacts': nc2}


if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("🎬 演示视频 v3 — 全部实测数据")
    print("=" * 70)

    results = []
    for tool in TOOLS:
        try:
            r = run(tool)
            results.append(r)
        except Exception as e:
            print(f"❌ {tool['name']}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n{'='*70}\n📊 结果\n{'='*70}")
    for r in results:
        print(f"  {r['tool']:10s}: {r['lifted_mm']:+.1f}mm, "
              f"{r['contacts']}点 | {r['video']}")
    print(f"\n✅ 输出: {OUTPUT_DIR}")
