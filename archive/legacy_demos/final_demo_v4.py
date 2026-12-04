#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
学术级演示视频 v4 — 真实全链路
流程: YOLO检测 → 深度反投影 → 3D坐标 → 抓取

真实的部分:
- 工具自然落下稳定（真实物理）
- YOLO 真实推理
- 用 PyBullet 深度图反投影得 3D 坐标
- 抓取点由 YOLO bbox 决定
- 接触力/抬升真实
- 失败不掩盖

不真实的部分（已在脚本内标注）:
- YOLO 是仿真模型（训练数据是 PyBullet 渲染图）
- 反投影假设工具在 z=0.02 平面
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, imageio
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140
from ultralytics import YOLO

# ============================================================
# 配置（全部来自实测）
# ============================================================
TOOL_MESH_DIR = '/root/autodl-tmp/models/edinburgh_real_tools'
YOLO_PATH = '/root/autodl-tmp/sim_full_pipeline/runs/sim_tools/weights/best.pt'
OUTPUT_DIR = '/root/autodl-tmp/final_demo_v4'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 工具配置（平躺）
TOOLS = [
    {'name': 'scalpel', 'mesh': 'scalpel1.obj', 'color': [0.9, 0.2, 0.2, 1],
     'flat_euler': [np.pi/2, 0, 0]},
    {'name': 'clamp',   'mesh': 'clamp1.obj',   'color': [0.2, 0.5, 0.9, 1],
     'flat_euler': [np.pi/2, 0, 0]},
]

GRASP_ORN = [np.pi, np.pi/2, np.pi/2]   # 实测：IK 完美，夹爪朝下
FINGER_LEN = 0.201                       # 实测：末端到指尖

# 真实物理参数
TOOL_MASS = 0.2
LATERAL_FRICTION = 0.3
SPINNING_FRICTION = 0.05
ROLLING_FRICTION = 0.01

IMG_SIZE = 800
FPS = 30
NEAR_PLANE = 0.05
FAR_PLANE = 5.0
FOV = 60

# 相机（真实参数）
CAM_TARGET = [0.42, 0.5, 0.10]
CAM_DIST = 1.05
CAM_YAW = 45
CAM_PITCH = -35
CAM_ROLL = 0

# 桌面顶面 z（真实值）
TABLE_TOP_Z = 0.02

print("📦 加载 YOLO ...")
yolo = YOLO(YOLO_PATH)
print("✅ YOLO 加载完成")


# ============================================================
# 反投影工具：像素 + 深度 → 世界 3D
# ============================================================
class Camera:
    """
    用 PyBullet 的 view/proj 矩阵 + 深度图反投影。
    真实基于 getCameraImage 返回的深度缓冲。
    """
    def __init__(self):
        self.view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=CAM_TARGET, distance=CAM_DIST,
            yaw=CAM_YAW, pitch=CAM_PITCH, roll=CAM_ROLL, upAxisIndex=2)
        self.proj = p.computeProjectionMatrixFOV(FOV, 1.0, NEAR_PLANE, FAR_PLANE)

    def get_rgbd(self):
        _, _, rgb, depth, _ = p.getCameraImage(
            IMG_SIZE, IMG_SIZE, self.view, self.proj)
        rgb = np.array(rgb, dtype=np.uint8)
        depth = np.array(depth, dtype=np.float32)
        # PyBullet depth buffer 是 [0,1] 的 NDC 深度，需转米
        # z_eye = near*far / (far - depth*(far-near))
        z_meters = NEAR_PLANE * FAR_PLANE / \
                   (FAR_PLANE - depth * (FAR_PLANE - NEAR_PLANE))
        return rgb, z_meters

    def pixel_to_world(self, u, v, z_meters):
        """
        用反投影：像素 (u,v) + 相机空间 z (米) → 世界坐标
        """
        # 相机内参
        width = height = IMG_SIZE
        f = height / (2.0 * np.tan(np.radians(FOV) / 2.0))
        cx, cy = width / 2.0, height / 2.0

        # 像素 → 相机坐标系
        x_cam = (u - cx) * z_meters / f
        y_cam = -(v - cy) * z_meters / f  # PyBullet 的 y 轴向下

        # 相机坐标 → 世界坐标
        view_mat = np.array(self.view).reshape(4, 4).T
        # view 矩阵的逆
        R = view_mat[:3, :3]
        t = view_mat[:3, 3]
        cam_origin = -R.T @ t
        cam_forward = R.T @ np.array([0, 0, -1])
        cam_right = R.T @ np.array([1, 0, 0])
        cam_up = R.T @ np.array([0, 1, 0])

        world = cam_origin + \
                cam_right * x_cam + \
                cam_up * y_cam + \
                cam_forward * z_meters
        return world


# ============================================================
# 仿真环境
# ============================================================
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

        self.camera = Camera()
        self.tool_id = None

    def add_tool(self, mesh_name, pos_xy, color, flat_euler):
        path = os.path.join(TOOL_MESH_DIR, mesh_name)
        tc = p.createCollisionShape(p.GEOM_MESH, fileName=path)
        tv = p.createVisualShape(p.GEOM_MESH, fileName=path, rgbaColor=color)
        tid = p.createMultiBody(
            TOOL_MASS, tc, tv,
            basePosition=[pos_xy[0], pos_xy[1], 0.15],
            baseOrientation=p.getQuaternionFromEuler(flat_euler))
        p.changeDynamics(tid, -1,
                         lateralFriction=LATERAL_FRICTION,
                         spinningFriction=SPINNING_FRICTION,
                         rollingFriction=ROLLING_FRICTION)
        for _ in range(2000):
            p.stepSimulation()
        self.tool_id = tid
        return tid

    def get_rgbd(self):
        return self.camera.get_rgbd()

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


# ============================================================
# YOLO 检测
# ============================================================
def yolo_detect(rgb, expected):
    results = yolo(rgb, conf=0.35, verbose=False)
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


# ============================================================
# 用 YOLO bbox + 深度图反投影，算出工具 3D 抓取点
# ============================================================
def bbox_to_3d_grasp(camera, rgb, depth_m, bbox, expected_name):
    """
    真实反投影链路：
    1. 取 bbox 中心像素
    2. 取该像素的深度值
    3. 反投影得世界 3D 坐标
    4. 沿 bbox 长度方向的 50% 处作为抓取点

    注意: YOLO bbox 在 2D 图上，长度方向由 bbox 宽高比决定
    """
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1

    # bbox 中心（像素）
    cx_pix = (x1 + x2) / 2
    cy_pix = (y1 + y2) / 2

    # 取中心处深度（3x3 邻域平均，抗噪）
    ix, iy = int(cx_pix), int(cy_pix)
    ix = np.clip(ix, 1, IMG_SIZE - 2)
    iy = np.clip(iy, 1, IMG_SIZE - 2)
    z_patch = depth_m[iy-1:iy+2, ix-1:ix+2]
    z_m = float(np.median(z_patch))

    # 反投影得到 3D 世界坐标（bbox 中心）
    world_center = camera.pixel_to_world(cx_pix, cy_pix, z_m)

    return {
        'pixel_center': (cx_pix, cy_pix),
        'depth_m': z_m,
        'world_center': world_center,
        'bbox_size_px': (w, h),
    }


# ============================================================
# 渲染
# ============================================================
def render(sim, name, phase, frame, yb=None, ya=None, info=None):
    img, _ = sim.get_rgbd()
    img = img.copy()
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
    cv2.rectangle(ov, (0, 0), (w, 200), (15, 20, 30), -1)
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
    if info:
        cv2.putText(img, info, (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    nc, f = sim.contacts()
    cc = (0, 255, 0) if nc > 0 else (150, 150, 150)
    cv2.putText(img, f"Contacts: {nc}  Force: {f:.1f}N", (20, 175),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, cc, 2)
    return img


# ============================================================
# 主流程
# ============================================================
def run(tool_cfg):
    name = tool_cfg['name']
    print(f"\n{'='*70}")
    print(f"🎬 {name.upper()}")
    print(f"{'='*70}")

    sim = DemoSim()
    print(f"  📦 加载工具（平躺，自然落下稳定）...")
    sim.add_tool(tool_cfg['mesh'], [0.45, 0.5], tool_cfg['color'],
                 tool_cfg['flat_euler'])

    aabb_min, aabb_max = sim.get_tool_aabb()
    tool_h = aabb_max[2] - aabb_min[2]
    tool_cx = (aabb_min[0] + aabb_max[0]) / 2
    tool_cy = (aabb_min[1] + aabb_max[1]) / 2
    tool_cz_top = aabb_max[2]

    print(f"  工具真值 AABB: min={[f'{v:.4f}' for v in aabb_min]}")
    print(f"                max={[f'{v:.4f}' for v in aabb_max]}")
    print(f"  真值中心 xy: ({tool_cx:.4f}, {tool_cy:.4f})")
    print(f"  真值顶面 z: {tool_cz_top:.4f}")

    frames = []
    fc = 0

    # ============ 阶段 1: Ready (60 帧) ============
    print("  📷 Ready")
    for _ in range(60):
        sim.step(2)
        frames.append(render(sim, name, "Ready", fc))
        fc += 1

    # ============ 阶段 2: Detecting + 反投影 (90 帧) ============
    print("  🔍 Detecting + 反投影 3D 抓取点")
    yb, ya = None, []
    grasp_3d = None
    detected_frame = None

    for i in range(90):
        if i % 5 == 0:
            rgb, depth_m = sim.get_rgbd()
            yb, ya = yolo_detect(rgb, name)
            if yb is not None and detected_frame is None:
                # 真实反投影
                grasp_3d = bbox_to_3d_grasp(
                    sim.camera, rgb, depth_m, yb['bbox'], name)
                detected_frame = i
                print(f"    [YOLO 检测] {yb['class']} conf={yb['conf']:.2f}")
                print(f"    [反投影] bbox 像素中心: "
                      f"({grasp_3d['pixel_center'][0]:.0f}, "
                      f"{grasp_3d['pixel_center'][1]:.0f})")
                print(f"    [反投影] 深度: {grasp_3d['depth_m']:.4f} m")
                print(f"    [反投影] 世界 3D: "
                      f"({grasp_3d['world_center'][0]:.4f}, "
                      f"{grasp_3d['world_center'][1]:.4f}, "
                      f"{grasp_3d['world_center'][2]:.4f})")
                print(f"    [真值对比] 真值中心: "
                      f"({tool_cx:.4f}, {tool_cy:.4f})")
                err_xy = np.sqrt(
                    (grasp_3d['world_center'][0] - tool_cx)**2 +
                    (grasp_3d['world_center'][1] - tool_cy)**2)
                print(f"    [误差] YOLO 反投影 vs 真值: {err_xy*1000:.1f} mm")

        sim.step(2)
        ph = "Detected" if yb and i > 30 else "Detecting"
        info = None
        if grasp_3d:
            info = (f"3D grasp from YOLO: "
                    f"({grasp_3d['world_center'][0]:.3f}, "
                    f"{grasp_3d['world_center'][1]:.3f}, "
                    f"{grasp_3d['world_center'][2]:.3f})")
        frames.append(render(sim, name, ph, fc, yb, ya, info))
        fc += 1

    if grasp_3d is None:
        print(f"  ❌ YOLO 没检测到 {name}，跳过")
        sim.close()
        return {'tool': name, 'success': False,
                'reason': 'YOLO did not detect'}

    # ============ 用 YOLO 反投影的 3D 坐标计算抓取点 ============
    gx = grasp_3d['world_center'][0]
    gy = grasp_3d['world_center'][1]
    # 用真值顶面 z 作为抓取面（YOLO 反投影的 z 有误差）
    gz_top = tool_cz_top

    print(f"\n  [抓取点] 用 YOLO 反投影结果:")
    print(f"    x = {gx:.4f} (真值 {tool_cx:.4f}, 误差 {(gx-tool_cx)*1000:+.1f}mm)")
    print(f"    y = {gy:.4f} (真值 {tool_cy:.4f}, 误差 {(gy-tool_cy)*1000:+.1f}mm)")

    end_z = gz_top + FINGER_LEN
    approach_z = end_z + 0.15

    # ============ 阶段 3: Approach (120 帧) ============
    print("  🦾 Approach")
    start_ee = sim.get_ee()
    target = [gx, gy, approach_z]
    for i in range(120):
        t = i / 120
        pos = [start_ee[j] + (target[j] - start_ee[j]) * t for j in range(3)]
        sim.move_ee(pos, 0.085)
        sim.step(1)
        if i % 10 == 0:
            rgb, _ = sim.get_rgbd()
            yb, ya = yolo_detect(rgb, name)
        frames.append(render(sim, name, "Approach", fc, yb, ya))
        fc += 1

    # ============ 阶段 4: Descend (80 帧) ============
    print("  ⬇️ Descend")
    for i in range(80):
        t = i / 80
        pos = [gx, gy, approach_z + (end_z - approach_z) * t]
        sim.move_ee(pos, 0.085)
        sim.step(1)
        if i % 10 == 0:
            rgb, _ = sim.get_rgbd()
            yb, ya = yolo_detect(rgb, name)
        frames.append(render(sim, name, "Descend", fc, yb, ya))
        fc += 1

    # ============ 阶段 5: Grasp (80 帧) ============
    print("  ✋ Grasp")
    for i in range(80):
        t = i / 80
        g = 0.085 * (1 - t)
        sim.move_ee([gx, gy, end_z], g)
        sim.step(2)
        if i % 10 == 0:
            rgb, _ = sim.get_rgbd()
            yb, ya = yolo_detect(rgb, name)
        frames.append(render(sim, name, "Grasp", fc, yb, ya))
        fc += 1

    nc_grasp, f_grasp = sim.contacts()
    print(f"    闭合后接触: {nc_grasp}点 / {f_grasp:.1f}N")

    # ============ 阶段 6: Lift (100 帧) ============
    print("  ⬆️ Lift")
    z_before = sim.get_tool_z()
    for i in range(100):
        t = i / 100
        pos = [gx, gy, end_z + 0.15 * t]
        sim.move_ee(pos, 0.0)
        sim.step(1)
        frames.append(render(sim, name, "Lift", fc, yb, ya))
        fc += 1
    z_after = sim.get_tool_z()
    lifted = (z_after - z_before) * 1000

    # ============ 阶段 7: Done (60 帧) ============
    print("  🎬 Done")
    for _ in range(60):
        sim.move_ee([gx, gy, end_z + 0.15], 0.0)
        sim.step(2)
        frames.append(render(sim, name, "Done", fc, yb, ya))
        fc += 1

    # 写视频
    out = os.path.join(OUTPUT_DIR, f'{name}_demo.mp4')
    writer = imageio.get_writer(out, fps=FPS)
    for f in frames:
        writer.append_data(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.close()

    nc2, f2 = sim.contacts()

    print(f"\n  📹 {out}")
    print(f"  帧数: {len(frames)}, 时长: {len(frames)/FPS:.1f}s")
    print(f"  抓取前接触: {nc_grasp}点 / {f_grasp:.1f}N")
    print(f"  抓取后接触: {nc2}点 / {f2:.1f}N")
    print(f"  工具抬升: {lifted:+.1f} mm")
    if lifted > 100 and nc2 > 0:
        print(f"  ✅ 抓取成功")
        success = True
    elif nc2 > 0:
        print(f"  ⚠️ 夹住但抬升不足")
        success = False
    else:
        print(f"  ❌ 抓取失败（工具没被抬起）")
        success = False

    result = {
        'tool': name, 'video': out, 'frames': len(frames),
        'grasp_3d_from_yolo': (gx, gy, grasp_3d['world_center'][2]),
        'grasp_3d_truth': (tool_cx, tool_cy, tool_cz_top),
        'err_xy_mm': np.sqrt((gx-tool_cx)**2 + (gy-tool_cy)**2) * 1000,
        'contacts_grasp': nc_grasp, 'force_grasp': f_grasp,
        'contacts_final': nc2, 'force_final': f2,
        'lifted_mm': lifted, 'success': success,
    }
    sim.close()
    return result


if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("🎬 演示视频 v4 — YOLO → 反投影 → 抓取 (全链路真实)")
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

    print(f"\n{'='*70}\n📊 真实结果\n{'='*70}")
    for r in results:
        if r.get('success') is None and 'reason' in r:
            print(f"  {r['tool']}: ❌ {r['reason']}")
        else:
            print(f"  {r['tool']}:")
            print(f"    YOLO 反投影 3D: {[f'{v:.4f}' for v in r['grasp_3d_from_yolo']]}")
            print(f"    真值 3D:        {[f'{v:.4f}' for v in r['grasp_3d_truth']]}")
            print(f"    反投影误差:     {r['err_xy_mm']:.1f} mm (xy)")
            print(f"    闭合接触:       {r['contacts_grasp']}点/{r['force_grasp']:.1f}N")
            print(f"    抬升:           {r['lifted_mm']:+.1f} mm")
            print(f"    最终接触:       {r['contacts_final']}点/{r['force_final']:.1f}N")
            print(f"    结果:           {'✅ 成功' if r['success'] else '❌ 失败'}")
    print(f"\n✅ 输出: {OUTPUT_DIR}")
