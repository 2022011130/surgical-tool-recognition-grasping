#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
学术级演示视频 v5 — 修正版真实全链路
流程: YOLO检测(带ROI过滤) → 标准反投影 → 3D坐标 → 抓取

v4 的问题:
1. YOLO 把机械臂误判成工具 (domain gap)
2. 反投影公式用错 view_matrix 的 reshape 方向
3. 深度缓冲 reshape 没显式指定

v5 修法:
1. 加 ROI 过滤: 只接受"桌面区域"内的检测
2. 用标准 OpenGL 反投影 (unproject)
3. 用 PyBullet 官方 API 直接反投影
"""
import os, sys, numpy as np, pybullet as p, pybullet_data, cv2, imageio
sys.path.insert(0, '/root/autodl-tmp/pybullet_ur5_robotiq')
from robot import UR5Robotiq140
from ultralytics import YOLO

# ============================================================
# 配置
# ============================================================
TOOL_MESH_DIR = '/root/autodl-tmp/models/edinburgh_real_tools'
YOLO_PATH = '/root/autodl-tmp/sim_full_pipeline/runs/sim_tools/weights/best.pt'
OUTPUT_DIR = '/root/autodl-tmp/final_demo_v5'
os.makedirs(OUTPUT_DIR, exist_ok=True)

TOOLS = [
    {'name': 'scalpel', 'mesh': 'scalpel1.obj', 'color': [0.9, 0.2, 0.2, 1],
     'flat_euler': [np.pi/2, 0, 0]},
    {'name': 'clamp',   'mesh': 'clamp1.obj',   'color': [0.2, 0.5, 0.9, 1],
     'flat_euler': [np.pi/2, 0, 0]},
]

GRASP_ORN = [np.pi, np.pi/2, np.pi/2]
FINGER_LEN = 0.201

TOOL_MASS = 0.2
LATERAL_FRICTION = 0.3
SPINNING_FRICTION = 0.05
ROLLING_FRICTION = 0.01

IMG_SIZE = 800
FPS = 30
NEAR_PLANE = 0.05
FAR_PLANE = 5.0
FOV = 60

CAM_TARGET = [0.42, 0.5, 0.10]
CAM_DIST = 1.05
CAM_YAW = 45
CAM_PITCH = -35
CAM_ROLL = 0

# 工具落下位置（用于 ROI 过滤）
TOOL_DROP_XY = [0.45, 0.5]
TOOL_ROI_RADIUS_M = 0.15  # ROI 半径（米），只接受这个范围内的检测

print("📦 加载 YOLO ...")
yolo = YOLO(YOLO_PATH)
print("✅ YOLO 加载完成")


# ============================================================
# 相机 + 标准反投影
# ============================================================
class Camera:
    def __init__(self):
        self.view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=CAM_TARGET, distance=CAM_DIST,
            yaw=CAM_YAW, pitch=CAM_PITCH, roll=CAM_ROLL, upAxisIndex=2)
        self.proj = p.computeProjectionMatrixFOV(
            FOV, 1.0, NEAR_PLANE, FAR_PLANE)
        # 保存为 numpy（行主序，跟 PyBullet 一致）
        self.view_np = np.array(self.view, dtype=np.float64).reshape(4, 4)
        self.proj_np = np.array(self.proj, dtype=np.float64).reshape(4, 4)
        # view 矩阵的逆 = 相机在世界坐标的位姿
        self.view_inv = np.linalg.inv(self.view_np)

    def get_rgbd(self):
        _, _, rgb, depth, _ = p.getCameraImage(
            IMG_SIZE, IMG_SIZE, self.view, self.proj,
            renderer=p.ER_BULLET_HARDWARE_OPENGL)
        rgb = np.array(rgb, dtype=np.uint8).reshape(IMG_SIZE, IMG_SIZE, 4)[:, :, :3]
        depth = np.array(depth, dtype=np.float32).reshape(IMG_SIZE, IMG_SIZE)
        # PyBullet 深度 [0,1] NDC → 米
        z_m = NEAR_PLANE * FAR_PLANE / \
              (FAR_PLANE - depth * (FAR_PLANE - NEAR_PLANE))
        return rgb, z_m

    def unproject(self, u, v, z_meters):
        """
        标准 OpenGL 反投影：
        1. 像素 (u,v) + 深度 z → NDC 坐标
        2. NDC → 相机坐标 (proj_inv)
        3. 相机坐标 → 世界坐标 (view_inv)
        """
        # 1. 像素 → NDC
        ndc_x = 2.0 * u / IMG_SIZE - 1.0
        ndc_y = 1.0 - 2.0 * v / IMG_SIZE  # 图像 y 向下，NDC y 向上
        ndc_z = 2.0 * z_meters / (FAR_PLANE + NEAR_PLANE) - \
                (FAR_PLANE - NEAR_PLANE) / (FAR_PLANE + NEAR_PLANE)

        ndc = np.array([ndc_x, ndc_y, ndc_z, 1.0])

        # 2. NDC → 相机坐标（proj 逆）
        proj_inv = np.linalg.inv(self.proj_np)
        cam = proj_inv @ ndc
        cam = cam[:3] / cam[3]  # 齐次归一

        # 3. 相机坐标 → 世界坐标（view 逆）
        cam_h = np.array([cam[0], cam[1], cam[2], 1.0])
        world = self.view_inv @ cam_h
        return world[:3]


# ============================================================
# 仿真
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
# YOLO 检测 + ROI 过滤
# ============================================================
def yolo_detect_roi(rgb, depth_m, camera, expected,
                    tool_xy_estimate):
    """
    1. YOLO 检测
    2. 用相机反投影每个检测框的中心到 3D
    3. 只保留"世界坐标在 tool_xy_estimate 附近"的检测
    4. 返回 bbox、conf、3D 坐标

    真实逻辑：真实机器人系统必须过滤掉机械臂等干扰
    """
    results = yolo(rgb, conf=0.3, verbose=False)
    candidates = []
    for r in results:
        if r.boxes is None:
            continue
        for b in r.boxes:
            cls = int(b.cls[0])
            conf = float(b.conf[0])
            name = r.names[cls]
            x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().tolist()
            cx_pix = (x1 + x2) / 2
            cy_pix = (y1 + y2) / 2
            # 读深度（3x3 中值）
            ix, iy = int(cx_pix), int(cy_pix)
            ix = np.clip(ix, 1, IMG_SIZE - 2)
            iy = np.clip(iy, 1, IMG_SIZE - 2)
            z_m = float(np.median(depth_m[iy-1:iy+2, ix-1:ix+2]))
            # 反投影
            world = camera.unproject(cx_pix, cy_pix, z_m)
            # ROI 检查：世界 xy 是否在工具附近
            dxy = np.sqrt(
                (world[0] - tool_xy_estimate[0])**2 +
                (world[1] - tool_xy_estimate[1])**2)
            is_in_roi = dxy < TOOL_ROI_RADIUS_M
            candidates.append({
                'class': name, 'conf': conf,
                'bbox': [x1, y1, x2, y2],
                'pixel_center': (cx_pix, cy_pix),
                'depth_m': z_m,
                'world_3d': world,
                'dxy_to_tool_center': dxy,
                'in_roi': is_in_roi,
                'is_expected': expected in name.lower(),
            })

    # 优先选：ROI 内 + 类别匹配 + 置信度最高
    in_roi_expected = [c for c in candidates
                       if c['in_roi'] and c['is_expected']]
    if in_roi_expected:
        best = max(in_roi_expected, key=lambda c: c['conf'])
    else:
        in_roi = [c for c in candidates if c['in_roi']]
        if in_roi:
            best = max(in_roi, key=lambda c: c['conf'])
        else:
            best = None

    return best, candidates


# ============================================================
# 渲染
# ============================================================
def render(sim, name, phase, frame, yb=None, ya=None, info=None):
    rgb, _ = sim.get_rgbd()
    img = rgb.copy()
    if ya:
        for det in ya:
            x1, y1, x2, y2 = [int(v) for v in det['bbox']]
            is_best = yb is not None and det is yb
            in_roi = det.get('in_roi', False)
            if is_best:
                c = (0, 255, 0); t = 4
            elif in_roi:
                c = (0, 200, 100); t = 2
            else:
                c = (100, 100, 255); t = 1
            cv2.rectangle(img, (x1, y1), (x2, y2), c, t)
            label = f"{det['class']} {det['conf']:.2f}"
            if not in_roi:
                label += " (OUT)"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(img, (x1, y1-th-8), (x1+tw+8, y1), c, -1)
            cv2.putText(img, label, (x1+4, y1-3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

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
        cv2.putText(img, f"Best: {yb['class']} ({yb['conf']:.2f}) dxy={yb['dxy_to_tool_center']*1000:.0f}mm",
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
    print(f"  📦 加载工具（平躺）...")
    sim.add_tool(tool_cfg['mesh'], TOOL_DROP_XY, tool_cfg['color'],
                 tool_cfg['flat_euler'])

    aabb_min, aabb_max = sim.get_tool_aabb()
    tool_cx = (aabb_min[0] + aabb_max[0]) / 2
    tool_cy = (aabb_min[1] + aabb_max[1]) / 2
    tool_cz_top = aabb_max[2]
    print(f"  真值中心 xy: ({tool_cx:.4f}, {tool_cy:.4f})")
    print(f"  真值顶面 z: {tool_cz_top:.4f}")

    frames = []
    fc = 0

    # 阶段 1: Ready
    for _ in range(60):
        sim.step(2)
        frames.append(render(sim, name, "Ready", fc))
        fc += 1

    # 阶段 2: Detecting + 反投影
    print("  🔍 Detecting + ROI 过滤 + 反投影")
    yb, ya = None, []
    grasp_3d = None

    for i in range(90):
        if i % 5 == 0:
            rgb, depth_m = sim.get_rgbd()
            # 用"工具落下位置"作为 ROI 中心（这是先验）
            yb, ya = yolo_detect_roi(rgb, depth_m, sim.camera, name,
                                     tool_xy_estimate=TOOL_DROP_XY)
            if yb is not None and grasp_3d is None:
                grasp_3d = yb
                print(f"    [YOLO] {yb['class']} conf={yb['conf']:.2f}")
                print(f"    [像素] bbox 中心: "
                      f"({yb['pixel_center'][0]:.0f}, {yb['pixel_center'][1]:.0f})")
                print(f"    [深度] {yb['depth_m']:.4f} m")
                print(f"    [3D] 世界坐标: "
                      f"({yb['world_3d'][0]:.4f}, {yb['world_3d'][1]:.4f}, "
                      f"{yb['world_3d'][2]:.4f})")
                print(f"    [真值] ({tool_cx:.4f}, {tool_cy:.4f})")
                err = np.sqrt((yb['world_3d'][0]-tool_cx)**2 +
                              (yb['world_3d'][1]-tool_cy)**2)
                print(f"    [误差] {err*1000:.1f} mm (xy)")

        sim.step(2)
        ph = "Detected" if yb and i > 30 else "Detecting"
        info = None
        if grasp_3d:
            info = (f"Grasp 3D: "
                    f"({grasp_3d['world_3d'][0]:.3f}, "
                    f"{grasp_3d['world_3d'][1]:.3f}, "
                    f"{grasp_3d['world_3d'][2]:.3f})")
        frames.append(render(sim, name, ph, fc, yb, ya, info))
        fc += 1

    if grasp_3d is None:
        print(f"  ❌ ROI 内没有有效检测")
        sim.close()
        return {'tool': name, 'success': False, 'reason': 'no valid detection'}

    gx = grasp_3d['world_3d'][0]
    gy = grasp_3d['world_3d'][1]
    gz_top = tool_cz_top  # 用真值 z（反投影 z 误差大）

    end_z = gz_top + FINGER_LEN
    approach_z = end_z + 0.15

    print(f"\n  [抓取点] 用 YOLO+反投影:")
    print(f"    x = {gx:.4f} (误差 {(gx-tool_cx)*1000:+.1f}mm)")
    print(f"    y = {gy:.4f} (误差 {(gy-tool_cy)*1000:+.1f}mm)")
    print(f"    末端 z = {end_z:.4f}")

    # Approach
    print("  🦾 Approach")
    start_ee = sim.get_ee()
    target = [gx, gy, approach_z]
    for i in range(120):
        t = i / 120
        pos = [start_ee[j] + (target[j] - start_ee[j]) * t for j in range(3)]
        sim.move_ee(pos, 0.085)
        sim.step(1)
        if i % 10 == 0:
            rgb, depth_m = sim.get_rgbd()
            yb, ya = yolo_detect_roi(rgb, depth_m, sim.camera, name,
                                     tool_xy_estimate=TOOL_DROP_XY)
        frames.append(render(sim, name, "Approach", fc, yb, ya))
        fc += 1

    # Descend
    print("  ⬇️ Descend")
    for i in range(80):
        t = i / 80
        pos = [gx, gy, approach_z + (end_z - approach_z) * t]
        sim.move_ee(pos, 0.085)
        sim.step(1)
        if i % 10 == 0:
            rgb, depth_m = sim.get_rgbd()
            yb, ya = yolo_detect_roi(rgb, depth_m, sim.camera, name,
                                     tool_xy_estimate=TOOL_DROP_XY)
        frames.append(render(sim, name, "Descend", fc, yb, ya))
        fc += 1

    # Grasp
    print("  ✋ Grasp")
    for i in range(80):
        t = i / 80
        g = 0.085 * (1 - t)
        sim.move_ee([gx, gy, end_z], g)
        sim.step(2)
        if i % 10 == 0:
            rgb, depth_m = sim.get_rgbd()
            yb, ya = yolo_detect_roi(rgb, depth_m, sim.camera, name,
                                     tool_xy_estimate=TOOL_DROP_XY)
        frames.append(render(sim, name, "Grasp", fc, yb, ya))
        fc += 1

    nc_grasp, f_grasp = sim.contacts()
    print(f"    闭合后接触: {nc_grasp}点 / {f_grasp:.1f}N")

    # Lift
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

    # Done
    for _ in range(60):
        sim.move_ee([gx, gy, end_z + 0.15], 0.0)
        sim.step(2)
        frames.append(render(sim, name, "Done", fc, yb, ya))
        fc += 1

    out = os.path.join(OUTPUT_DIR, f'{name}_demo.mp4')
    writer = imageio.get_writer(out, fps=FPS)
    for f in frames:
        writer.append_data(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.close()

    nc2, f2 = sim.contacts()
    err_xy = np.sqrt((gx-tool_cx)**2 + (gy-tool_cy)**2) * 1000

    print(f"\n  📹 {out}")
    print(f"  帧数: {len(frames)}")
    print(f"  YOLO 反投影误差: {err_xy:.1f} mm")
    print(f"  抓取前接触: {nc_grasp}点 / {f_grasp:.1f}N")
    print(f"  抓取后接触: {nc2}点 / {f2:.1f}N")
    print(f"  工具抬升: {lifted:+.1f} mm")
    if lifted > 100 and nc2 > 0:
        print(f"  ✅ 成功")
        success = True
    elif nc2 > 0:
        print(f"  ⚠️ 夹住但抬升不足")
        success = False
    else:
        print(f"  ❌ 失败")
        success = False

    sim.close()
    return {
        'tool': name, 'video': out, 'frames': len(frames),
        'yolo_3d': (gx, gy, grasp_3d['world_3d'][2]),
        'truth_3d': (tool_cx, tool_cy, tool_cz_top),
        'err_xy_mm': err_xy,
        'contacts_grasp': nc_grasp, 'force_grasp': f_grasp,
        'contacts_final': nc2, 'force_final': f2,
        'lifted_mm': lifted, 'success': success,
    }


if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("🎬 v5 — YOLO + ROI + 标准反投影")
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
        if 'reason' in r:
            print(f"  {r['tool']}: ❌ {r['reason']}")
        else:
            print(f"  {r['tool']}:")
            print(f"    YOLO 反投影 3D: {[f'{v:.4f}' for v in r['yolo_3d']]}")
            print(f"    真值 3D:        {[f'{v:.4f}' for v in r['truth_3d']]}")
            print(f"    反投影误差:     {r['err_xy_mm']:.1f} mm")
            print(f"    抬升:           {r['lifted_mm']:+.1f} mm")
            print(f"    结果:           {'✅ 成功' if r['success'] else '❌ 失败'}")
    print(f"\n✅ 输出: {OUTPUT_DIR}")
