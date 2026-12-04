# -*- coding: utf-8 -*-
"""真实 RGB-D 止血钳精细掩码 + 无运动抓取规划诊断；硬禁用 CAN。"""
import json
import math
import os
import sys
import traceback

import cv2
import numpy as np

ROOT = r"d:\robot_project\pybullet_grasp\pybullet_ur5_robotiq"
sys.path.insert(0, ROOT)
os.environ["OPEN_VOCAB_BACKEND"] = "gdino"
os.environ["OPEN_VOCAB_MIN_SCORE"] = "0.35"
os.environ["PERCEPTION_HEMOSTAT_DOUBLE_SHAFT"] = "1"
os.environ["PERCEPTION_Z_RANGE"] = "-0.20,0.50"
os.environ["PERCEPTION_ROI_X"] = "-0.80,0.80"
os.environ["PERCEPTION_ROI_Y"] = "-0.80,0.80"
os.environ["REAL_GRASP_ENABLE"] = "0"
os.environ["ARM_BACKEND"] = "sim"
os.environ["ROBOT_MODEL"] = "piper"
os.environ["SIM_APPROACH_HEIGHT"] = "0.20"
os.environ["SIM_LIFT_HEIGHT"] = "0.16"
os.environ["SIM_PAD_CLEARANCE"] = "0.003"

from core import piper_can
piper_can.open_bus = lambda *a, **k: (_ for _ in ()).throw(
    RuntimeError("本诊断禁止打开 CAN"))

import pybullet as p
import pyrealsense2 as rs
from core import open_vocab, perception
from core.calibration_chain import CalibrationChain, apply_rigid
import demo_grasp as dg
from core.robot import Piper6DoF

SN = "263322070776"
ROI = (280, 110, 570, 310)
N_FRAMES = int(os.environ.get("PROBE_FRAMES", "5"))
# 最近一次只读反馈，仅作为离线 IK 种子；本脚本不重读、不驱动机械臂。
CURRENT_PHYS_DEG = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

with open(os.path.join(ROOT, "config", "calibration.json"), encoding="utf-8") as f:
    CAL = json.load(f)
chain = CalibrationChain.from_dict(CAL)
R_wc, t_wc = chain.R_wc, chain.t_wc
R_bw, t_bw = chain.R_bw, chain.t_bw
R_bc = R_bw @ R_wc
t_bc = R_bw @ t_wc + t_bw
perception.set_extrinsics(R_bc, t_bc)


def segment_metal(bgr, box):
    """在 GDINO 紧框内提取深色金属 + 与其相连的反光边缘，保留指环孔。"""
    x0, y0, x1, y1 = box
    x0, y0 = max(0, x0 - 3), max(0, y0 - 3)
    x1, y1 = min(bgr.shape[1] - 1, x1 + 3), min(bgr.shape[0] - 1, y1 + 3)
    crop = bgr[y0:y1 + 1, x0:x1 + 1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dark = (gray <= otsu).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    local = cv2.absdiff(gray, cv2.GaussianBlur(gray, (0, 0), 4))
    near_dark = cv2.dilate(dark, np.ones((7, 7), np.uint8))
    mask = (dark | ((local > 9) & (near_dark > 0))).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None, crop, float(otsu), (x0, y0, x1, y1)
    # 止血钳是本框内最大连通域；不把分离噪点拼进掩码。
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = (labels == idx).astype(np.uint8)
    full = np.zeros(bgr.shape[:2], bool)
    full[y0:y1 + 1, x0:x1 + 1] = mask > 0
    return full, crop, float(otsu), (x0, y0, x1, y1)


def metal_shaft_target(pr, depth, spec):
    """真实止血钳双杆段：避开宽指环，取长连续双杆段中点。"""
    pos = np.asarray(pr["pos"], float)
    yaw = float(pr["yaw"])
    ax, ay = math.cos(yaw), math.sin(yaw)
    half_safe = max(0.0, 0.5 * float(pr["length"]) - 0.020)
    scan = []
    nom = float(spec["width"])
    for da in np.arange(-half_safe, half_safe + 1e-9, 0.002):
        cp = (pos[0] + da * ax, pos[1] + da * ay, pos[2])
        w = dg._mask_local_width(depth, pr, cp)
        ok = w is not None and 1.5 * nom <= w <= 3.0 * nom
        scan.append((float(da), ok))
    runs, cur = [], []
    for da, ok in scan:
        if ok:
            cur.append(da)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    runs = [r for r in runs if len(r) >= 8]
    if not runs:
        return None
    best = max(runs, key=len)
    da = 0.5 * (best[0] + best[-1])
    return (pos[0] + da * ax, pos[1] + da * ay, da)


def line_angle_delta(a, b):
    d = abs((a - b + math.pi / 2) % math.pi - math.pi / 2)
    return math.degrees(d)


def table_z_at_base_xy(x, y):
    # 使用标定工作表面平面：由基座 xy 反求世界 xy，再算平面 z，最后转基座 z。
    table = CAL.get("table") or {}
    xy_w = np.linalg.solve(R_bw[:2, :2], np.array([x, y]) - t_bw[:2])
    normal = table.get("normal")
    plane_d = table.get("plane_d")
    if isinstance(normal, (list, tuple)) and len(normal) == 3 and plane_d is not None \
            and abs(float(normal[2])) > 1e-9:
        z_w = ((float(plane_d) - float(normal[0]) * xy_w[0]
                - float(normal[1]) * xy_w[1]) / float(normal[2]))
    else:
        z_w = 0.0
    pw = np.array([xy_w[0], xy_w[1], z_w])
    return float((R_bw @ pw + t_bw)[2])


def project_base_point(pb):
    pw = chain.R_wb @ np.asarray(pb, float) + chain.t_wb
    pc = R_wc.T @ (pw - t_wc)
    fx, fy, cx, cy = chain.intrinsics
    return (float(fx * pc[0] / pc[2] + cx), float(cy - fy * pc[1] / pc[2]))


def main():
    cfg = rs.config()
    cfg.enable_device(SN)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    pipe = rs.pipeline()
    prof = pipe.start(cfg)
    align = rs.align(rs.stream.color)
    scale = prof.get_device().first_depth_sensor().get_depth_scale()
    for _ in range(12):
        align.process(pipe.wait_for_frames(2000))

    frames = []
    saved = None
    try:
        for index in range(N_FRAMES):
            fs = align.process(pipe.wait_for_frames(3000))
            bgr = np.asanyarray(fs.get_color_frame().get_data()).copy()
            depth = np.asanyarray(fs.get_depth_frame().get_data()).astype(np.float32) * scale
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            x0, y0, x1, y1 = ROI
            found = open_vocab.detect(rgb[y0:y1, x0:x1], depth[y0:y1, x0:x1],
                                      "止血钳", mask_source="color")
            if not found:
                raise RuntimeError("第 %d 帧 ROI 内未识别到止血钳" % index)
            best = max(found, key=lambda d: d.get("score", 0.0))
            ys, xs = np.nonzero(best["mask"])
            box = (int(xs.min()) + x0, int(ys.min()) + y0,
                   int(xs.max()) + x0, int(ys.max()) + y0)
            mask, crop, otsu, crop_box = segment_metal(bgr, box)
            if mask is None:
                raise RuntimeError("第 %d 帧金属掩码为空" % index)
            yy, xx = np.nonzero(mask)
            raw_depth = depth[yy, xx]
            raw_ratio = float(np.mean((raw_depth > 0.05) & (raw_depth < 2.5)))
            perception.set_source(lambda rgb=rgb, depth=depth: (rgb, depth))
            perception.capture()
            filled = perception.fill_depth_holes(depth, mask, k=5)
            pose = perception._pose_from_mask(mask, filled, min_px=120)
            if pose is None:
                raise RuntimeError("第 %d 帧位姿估计失败" % index)
            pose["mask"] = mask
            pose["depth_ratio_raw"] = raw_ratio
            pose["score"] = float(best["score"])
            shaft = dg._perception_shaft_target(
                pose, depth, dg.TOOL_SPECS["hemostat"], double_shaft=True)
            if index == 0:
                half_safe = max(0.0, 0.5 * pose["length"] - 0.020)
                ax, ay = math.cos(pose["yaw"]), math.sin(pose["yaw"])
                scan = []
                for da in np.arange(-half_safe, half_safe + 1e-9, 0.005):
                    cp = (pose["pos"][0] + da * ax, pose["pos"][1] + da * ay, pose["pos"][2])
                    width = dg._mask_local_width(depth, pose, cp)
                    scan.append((float(da), width))
                print("WIDTH_SCAN " + " ".join(
                    "%+.0f:%s" % (da * 1000, "-" if w is None else "%.1f" % (w * 1000))
                    for da, w in scan), flush=True)
            gp = dg.predict_grasp_params(None, "hemostat", source="perception",
                                         perceived={"hemostat": pose})
            grasp_uv = project_base_point([gp.x, gp.y, pose["pos"][2]])
            gu, gv = int(round(grasp_uv[0])), int(round(grasp_uv[1]))
            near = mask[max(0, gv - 3):gv + 4, max(0, gu - 3):gu + 4]
            on_mask = bool(near.any()) if near.size else False
            item = {
                "frame": index, "score": pose["score"], "box": box,
                "otsu": otsu, "area": int(mask.sum()),
                "depth_ratio_raw": raw_ratio,
                "pos_base_m": np.asarray(pose["pos"]).tolist(),
                "yaw_base_deg": math.degrees(pose["yaw"]),
                "length_mm": pose["length"] * 1000.0,
                "width_mm": pose["width"] * 1000.0,
                "shaft_shift_mm": None if shaft is None else shaft[2] * 1000.0,
                "grasp_base_m": [gp.x, gp.y, gp.z],
                "grasp_pixel": grasp_uv, "grasp_near_mask": on_mask,
            }
            frames.append(item)
            print("FRAME %d score=%.3f area=%d depth=%.2f len=%.1fmm "
                  "pos_base=(%.3f,%.3f,%.3f) yaw=%.1f shaft=%s uv=(%.1f,%.1f) on=%s" % (
                      index, pose["score"], mask.sum(), raw_ratio, pose["length"] * 1000,
                      *pose["pos"], math.degrees(pose["yaw"]),
                      "None" if shaft is None else "%.1f" % (shaft[2] * 1000),
                      grasp_uv[0], grasp_uv[1], on_mask), flush=True)
            if saved is None:
                saved = (bgr.copy(), depth.copy(), mask.copy(), pose, gp, shaft,
                         box, crop, crop_box, grasp_uv, on_mask)
    finally:
        pipe.stop()

    bgr, depth, mask, pose, gp, shaft, box, crop, crop_box, grasp_uv, on_mask = saved
    report = {"camera_serial": SN, "can_disabled": True, "frames": frames,
              "coordinate_output": "Piper base; +z up",
              "current_joint_seed_deg": CURRENT_PHYS_DEG}
    centers = np.array([f["pos_base_m"] for f in frames])
    yaws = np.array([math.radians(f["yaw_base_deg"]) for f in frames])
    lengths = np.array([f["length_mm"] for f in frames])
    ref_yaw = yaws[0]
    yaw_err = np.array([line_angle_delta(y, ref_yaw) for y in yaws])
    grasps = np.array([f["grasp_base_m"] for f in frames])
    report["stability"] = {
        "center_std_mm": (centers.std(axis=0) * 1000).tolist(),
        "center_range_mm": ((centers.max(axis=0) - centers.min(axis=0)) * 1000).tolist(),
        "grasp_std_mm": (grasps.std(axis=0) * 1000).tolist(),
        "grasp_range_mm": ((grasps.max(axis=0) - grasps.min(axis=0)) * 1000).tolist(),
        "yaw_line_max_delta_deg": float(yaw_err.max()),
        "length_std_mm": float(lengths.std()),
        "all_grasp_near_mask": all(f["grasp_near_mask"] for f in frames),
        "all_shaft_found": all(f["shaft_shift_mm"] is not None for f in frames),
        "min_raw_depth_ratio": min(f["depth_ratio_raw"] for f in frames),
    }

    # 纯 PyBullet DIRECT 运动学，不连接真实硬件。
    p.connect(p.DIRECT)
    robot = Piper6DoF((0, 0, 0), (0, 0, 0))
    robot.load()
    current_q = robot.physical_q_to_urdf([math.radians(v) for v in CURRENT_PHYS_DEG])
    for jid, q in zip(robot.arm_controllable_joints, current_q):
        p.resetJointState(robot.id, jid, q, targetVelocity=0)
    gripper = dg.PiperGripper() if hasattr(dg, "PiperGripper") else None
    if gripper is None:
        from core.grasp_api import PiperGripper
        gripper = PiperGripper()
    descent_opening = gp.width + 0.020
    gripper.reset_joints(robot.id, descent_opening)

    # 桌面顶面为世界 z=0，转换到基座系做离线碰撞检查。
    table_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[1.0, 1.0, 0.005])
    table_center = R_bw @ np.array([0.35, 0.35, 0.005]) + t_bw
    table_rpy = [math.atan2(R_bw[2, 1], R_bw[2, 2]),
                 math.atan2(-R_bw[2, 0], math.hypot(R_bw[0, 0], R_bw[1, 0])),
                 math.atan2(R_bw[1, 0], R_bw[0, 0])]
    table_orn = p.getQuaternionFromEuler(table_rpy)
    table_id = p.createMultiBody(0, table_shape, -1, table_center.tolist(), table_orn)

    def fk(joints, check_collision=True):
        for jid, q in zip(robot.arm_controllable_joints, joints):
            p.resetJointState(robot.id, jid, q, targetVelocity=0)
        gripper.reset_joints(robot.id, descent_opening)
        p.performCollisionDetection()
        ee = np.array(p.getLinkState(robot.id, robot.eef_id, computeForwardKinematics=1)[0])
        orn = p.getLinkState(robot.id, robot.eef_id, computeForwardKinematics=1)[1]
        pad = np.array(gripper.pad_midpoint(robot.id))
        la = p.getAABB(robot.id, gripper.left_pad_link)
        ra = p.getAABB(robot.id, gripper.right_pad_link)
        bottom = min(la[0][2], ra[0][2])
        contacts = p.getContactPoints(robot.id, table_id) if check_collision else []
        distances = [float(c[8]) for c in contacts]
        penetrating = [c for c in contacts if float(c[8]) < -0.0005]
        return {"ee": ee, "orn": orn, "pad": pad, "pad_bottom": bottom,
                "table_contacts": len(contacts),
                "table_penetration": len(penetrating),
                "table_min_distance": min(distances) if distances else None,
                "table_detail": [{"robot_link": int(c[3]), "distance_m": float(c[8]),
                                  "position_robot": list(c[5]), "position_table": list(c[6])}
                                 for c in contacts]}

    initial_state = fk(current_q)
    print("CURRENT_OFFLINE ee=%s pad=%s pad_bottom=%.4f table=%s penetration=%d min_dist=%s" % (
        np.round(initial_state["ee"], 4).tolist(), np.round(initial_state["pad"], 4).tolist(),
        initial_state["pad_bottom"], initial_state["table_contacts"],
        initial_state["table_penetration"], initial_state["table_min_distance"]), flush=True)
    print("CURRENT_CONTACTS " + json.dumps(initial_state["table_detail"]), flush=True)
    table_z = table_z_at_base_xy(gp.x, gp.y)
    candidates = []
    for flip in (False, True):
        yaw = gp.yaw + (math.pi if flip else 0.0)
        orn = robot.grasp_orn(gp.roll, gp.pitch, yaw)
        j0 = dg.ik_solve_simple(robot, [gp.x, gp.y, dg.APPROACH_HEIGHT], orn,
                                pos_tol=0.006, orn_tol=math.radians(3), quiet=True)
        if j0 is None:
            candidates.append({"flip": flip, "ok": False, "reason": "approach_ik"})
            continue
        f0 = fk(j0, check_collision=False)
        offset = f0["pad"] - f0["ee"]
        pad_half_h = f0["pad"][2] - f0["pad_bottom"]
        preclose_pad_z = max(gp.z, table_z + dg.PAD_TABLE_CLEARANCE + pad_half_h)
        targets = {
            "high": np.array([gp.x - offset[0], gp.y - offset[1], dg.APPROACH_HEIGHT]),
            "mid": np.array([gp.x - offset[0], gp.y - offset[1],
                             preclose_pad_z + 0.06 - offset[2]]),
            "low": np.array([gp.x - offset[0], gp.y - offset[1],
                             preclose_pad_z - offset[2]]),
        }
        joints, states, reasons = {}, {}, []
        for name in ("high", "mid", "low"):
            j = dg.ik_solve_simple(robot, targets[name], orn, pos_tol=0.006,
                                   orn_tol=math.radians(3), quiet=True)
            if j is None:
                reasons.append(name + "_ik")
                continue
            joints[name] = j
            st = fk(j)
            states[name] = {"ee_m": st["ee"].tolist(), "pad_m": st["pad"].tolist(),
                            "pad_bottom_m": st["pad_bottom"],
                            "table_contacts": st["table_contacts"],
                            "table_penetration": st["table_penetration"],
                            "table_min_distance_m": st["table_min_distance"],
                            "table_detail": st["table_detail"]}
            if st["table_penetration"]:
                reasons.append(name + "_table_collision")
            if st["ee"][2] < 0.02:
                reasons.append(name + "_ee_z")
            if name == "low" and st["pad_bottom"] < table_z + 0.001:
                reasons.append("low_pad_clearance")
        if reasons:
            candidates.append({"flip": flip, "ok": False, "reason": ",".join(reasons),
                               "states": states})
            continue
        # 当前姿态到 high 的直线路径仅做运动学/桌面碰撞预检，不执行。
        path_bad = []
        path_detail = []
        base_overlap_samples = 0
        for k in range(101):
            s = k / 100.0
            q = [(1 - s) * a + s * b for a, b in zip(current_q, joints["high"])]
            st = fk(q)
            penetrating = [c for c in st["table_detail"] if c["distance_m"] < -0.0005]
            distal = [c for c in penetrating if c["robot_link"] >= 2]
            base_overlap = [c for c in penetrating if c["robot_link"] < 2]
            # link0/1 与简化桌面存在既有安装区模型重叠；仅允许重叠减轻，
            # 不允许加重。link2 及以上、夹爪、末端 Z 仍全部 fail-closed。
            base_worse = bool(base_overlap and initial_state["table_min_distance"] is not None
                              and st["table_min_distance"] < initial_state["table_min_distance"] - 0.0005)
            if base_overlap:
                base_overlap_samples += 1
            if distal or base_worse or st["ee"][2] < 0.02:
                path_bad.append(k)
                path_detail.append({"sample": k, "ee": st["ee"].tolist(),
                                    "pad_bottom": st["pad_bottom"],
                                    "penetration": st["table_penetration"],
                                    "min_distance": st["table_min_distance"],
                                    "contacts": st["table_detail"]})
        low = fk(joints["low"])
        pad_error = float(np.linalg.norm(low["pad"][:2] - np.array([gp.x, gp.y])))
        # 与正式管线一致，先验证 20mm 试抬，再验证完整抬升候选。
        probe_target = [low["ee"][0], low["ee"][1], low["ee"][2] + 0.02]
        j_probe = dg.ik_solve_simple(robot, probe_target, orn,
                                     orn_tol=math.radians(20), quiet=True)
        lift_offset = low["pad"] - low["ee"]
        z_full = dg.LIFT_HEIGHT - lift_offset[2]
        lift_xy = low["ee"][:2]
        toward = -np.asarray(lift_xy)
        dist = float(np.linalg.norm(toward))
        if dist > 1e-6:
            toward = toward / dist * min(0.10, dist)
        lift_targets = [
            ("full", [lift_xy[0], lift_xy[1], z_full]),
            ("lower", [lift_xy[0], lift_xy[1], min(z_full, low["pad"][2] + 0.20)]),
            ("retract", [lift_xy[0] + toward[0], lift_xy[1] + toward[1],
                         min(z_full, low["pad"][2] + 0.28)]),
        ]
        lift_result = None
        for label, target in lift_targets:
            jl = dg.ik_solve_simple(robot, target, orn,
                                    orn_tol=math.radians(20), quiet=True)
            if jl is not None:
                st_lift = fk(jl)
                if not st_lift["table_penetration"]:
                    lift_result = {"label": label, "target_ee_m": list(target),
                                   "physical_deg": [math.degrees(v) for v in
                                                    robot.urdf_q_to_physical(jl)]}
                    break
        phys_deg = [math.degrees(v) for v in robot.urdf_q_to_physical(joints["high"])]
        max_delta = float(max(abs(a - b) for a, b in zip(CURRENT_PHYS_DEG, phys_deg)))
        candidates.append({
            "flip": flip,
            "ok": not path_bad and pad_error <= 0.008 and j_probe is not None and lift_result is not None,
            "probe_lift_ok": j_probe is not None, "lift": lift_result,
            "path_bad_samples": path_bad, "path_detail": path_detail,
            "base_model_overlap_samples": base_overlap_samples,
            "pad_xy_error_mm": pad_error * 1000,
            "targets_ee_base_m": {k: v.tolist() for k, v in targets.items()},
            "states": states, "high_physical_deg": phys_deg,
            "max_joint_delta_deg": max_delta,
            "low_physical_deg": [math.degrees(v) for v in
                                 robot.urdf_q_to_physical(joints["low"])],
            "joints_urdf_rad": joints,
        })
    report["plan"] = {"table_z_at_target_m": table_z, "approach_height_m": dg.APPROACH_HEIGHT,
                      "candidates": candidates}
    valid = [c for c in candidates if c.get("ok")]
    report["ok"] = bool(valid and report["stability"]["all_grasp_near_mask"]
                        and report["stability"]["all_shaft_found"]
                        and report["stability"]["min_raw_depth_ratio"] >= 0.15
                        and all(120 <= f["length_mm"] <= 220 for f in frames))
    if N_FRAMES > 1:
        report["ok"] = bool(report["ok"]
                            and max(report["stability"]["center_std_mm"]) <= 3.0
                            and report["stability"]["yaw_line_max_delta_deg"] <= 4.0
                            and report["stability"]["length_std_mm"] <= 5.0
                            and max(report["stability"]["grasp_std_mm"][:2]) <= 6.0)

    over = bgr.copy()
    over[mask] = (0.35 * over[mask] + 0.65 * np.array([0, 0, 255])).astype(np.uint8)
    cv2.rectangle(over, (box[0], box[1]), (box[2], box[3]), (0, 255, 255), 1)
    gu, gv = int(round(grasp_uv[0])), int(round(grasp_uv[1]))
    cv2.drawMarker(over, (gu, gv), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
    cv2.putText(over, "mask + planned shaft grasp", (280, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    cv2.imwrite(os.path.join(ROOT, "logs", "post_failure_grasp_plan_overlay.png"), over)
    mask_panel = cv2.cvtColor((mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.imwrite(os.path.join(ROOT, "logs", "post_failure_grasp_plan_mask.png"), mask_panel)
    with open(os.path.join(ROOT, "logs", "post_failure_grasp_plan_probe.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("STABILITY " + json.dumps(report["stability"], ensure_ascii=False), flush=True)
    for c in candidates:
        print("PLAN flip=%s ok=%s reason=%s pad_err_mm=%s path_bad=%s" % (
            c.get("flip"), c.get("ok"), c.get("reason", ""),
            c.get("pad_xy_error_mm"), c.get("path_bad_samples")), flush=True)
    print("RESULT " + ("PASS" if report["ok"] else "FAIL") +
          " | logs/post_failure_grasp_plan_probe.json, post_failure_grasp_plan_overlay.png", flush=True)
    p.disconnect()
    return 0 if report["ok"] else 2


code = 1
try:
    code = main()
except Exception:
    traceback.print_exc()
finally:
    sys.stdout.flush()
    sys.stderr.flush()
os._exit(code)
