# -*- coding: utf-8 -*-
"""规则抓取执行管线（从 `demo_grasp.main` 的「执行抓取」阶段拆出）。

阶段：抓取参数预测 → 趋近 → 分段下降/闭环高度对齐 → 闭合 → 抬升/打滑检验 →
五态验收。行为与 stdout 输出格式不变（`eval_policy.py`、`diag_e2e.py` 按
`[验收结果]` 正则解析）。

- `host`：`demo_grasp` 模块，运行期读取模块级配置/helper 与 `PERCEIVED`；
- `st`：跨迭代的交互状态（tools / grasp_triggered / grasped_tools / ...）；
- `ui`：对话框、状态文字与约束清理回调；
- 返回 `"continue"` 表示原 `continue` 语义（跳过本轮剩余逻辑）。
"""
import json
import math
import os
import time

import numpy as np
import pybullet as p

from core import contract
from core import force_control
from core import tool_model

# 真机下降安全参数（抓取中不做微调，只用固定阈值做中止判定）
REAL_PAD_TABLE_CLEARANCE = float(
    os.environ.get("REAL_PAD_TABLE_CLEARANCE", "0.004"))
REAL_DESCENT_STALL_STEPS = max(
    2, int(os.environ.get("REAL_DESCENT_STALL_STEPS", "6")))
REAL_DESCENT_STALL_DEG = float(
    os.environ.get("REAL_DESCENT_STALL_DEG", "0.02"))
REAL_PREGRASP_XY_TOL_M = float(
    os.environ.get("REAL_PREGRASP_XY_TOL_M", "0.010"))
REAL_PREGRASP_PERP_TOL_DEG = float(
    os.environ.get("REAL_PREGRASP_PERP_TOL_DEG", "20"))
# 真机闭合高度 IK 用更小位置容差，避免"目标合规但实际低 10mm"压桌
REAL_LOW_IK_POS_TOL_M = float(
    os.environ.get("REAL_LOW_IK_POS_TOL_M", "0.003"))
# 真机实际可抓取工作面比标定平面高：器械放在绿色本子上，本子比白桌面厚约 22mm。
# 实测（2026-12-04 手动示教 + 同关节角 URDF FK 复核）：示教夹爪垫底在基座系
# 51mm，标定平面在 29mm，差值 22mm，且视觉深度把器械判在标定平面高度。
# 因此真机抓取高度以"标定平面 + 本厚度"为准，不能直接用视觉 z。
REAL_WORK_SURFACE_OFFSET_M = float(
    os.environ.get("REAL_WORK_SURFACE_OFFSET_MM", "22")) / 1000.0


def real_work_surface_z(host, x, y):
    """真机可抓取工作面高度（基座系）：标定平面 + 绿色本子厚度。"""
    return host.real_table_height_at(x, y) + REAL_WORK_SURFACE_OFFSET_M


# ---- 失败根因时序采集（GRASP_TRACE_CSV=路径，默认关闭） ----
# 逐拍记录：垫间距、垫中心、器械中心、相对漂移、左右接触力、器械速度、夹爪指令。
# 用于区分"几何对中问题"（漂移在闭合前就存在/单侧接触）与"摩擦/接触模型问题"
# （闭合时双侧有力，但抬升中漂移随力/速度增长）。
_TRACE = {"fh": None, "rel0": None, "t": 0.0}


def _trace_sample(host, robot, tool_id, tool_type, phase, i, grip_cmd=None):
    path = os.environ.get("GRASP_TRACE_CSV", "").strip()
    if not path or not isinstance(tool_id, int):
        return
    try:
        lp = np.array(p.getLinkState(robot.id, host.L_PAD_LINK,
                                     computeForwardKinematics=1)[0])
        rp = np.array(p.getLinkState(robot.id, host.R_PAD_LINK,
                                     computeForwardKinematics=1)[0])
        mid = (lp + rp) / 2.0
        gap = float(np.linalg.norm(rp - lp))
        tc = np.asarray(host.get_tool_center(tool_id, tool_type), float)
        if _TRACE["rel0"] is None:
            _TRACE["rel0"] = tc - mid
        drift = float(np.linalg.norm((tc - mid) - _TRACE["rel0"]))
        sides = host._backend_for(robot).contact_sides(tool_id)
        if sides is None:
            l_cnt = r_cnt = 0
            l_f = r_f = 0.0
        else:
            l_cnt, r_cnt, l_f, r_f = sides
        lv, av = p.getBaseVelocity(tool_id)
        lin = float(np.linalg.norm(lv))
        ang = float(np.linalg.norm(av))
        if _TRACE["fh"] is None:
            _TRACE["fh"] = open(path, "w", encoding="utf-8", newline="")
            _TRACE["fh"].write(
                "t,phase,i,pad_x,pad_y,pad_z,gap_mm,tool_x,tool_y,tool_z,"
                "drift_mm,left_cnt,right_cnt,left_force,right_force,"
                "lin_mm_s,ang_deg_s,grip_cmd\n")
        _TRACE["t"] += 1.0 / 240.0
        _TRACE["fh"].write(
            f"{_TRACE['t']:.4f},{phase},{i},{mid[0]:.5f},{mid[1]:.5f},{mid[2]:.5f},"
            f"{gap*1000:.3f},{tc[0]:.5f},{tc[1]:.5f},{tc[2]:.5f},{drift*1000:.3f},"
            f"{l_cnt},{r_cnt},{l_f:.3f},{r_f:.3f},"
            f"{lin*1000:.2f},{math.degrees(ang):.2f},"
            f"{'' if grip_cmd is None else round(float(grip_cmd), 5)}\n")
        _TRACE["fh"].flush()
    except Exception as exc:   # 采集失败绝不能影响抓取
        print(f"  [时序采集] 跳过一拍: {exc}", flush=True)


def _has_bilateral_contact(backend, tool_id, min_force):
    """两侧均有超过最小法向力的真实接触。"""
    sides = backend.contact_sides(tool_id)
    if sides is None:
        return False
    l_cnt, r_cnt, l_force, r_force = sides
    return (l_cnt > 0 and r_cnt > 0 and
            l_force > min_force and r_force > min_force)


def _collision_gate(host, robot, st, tool_id, tool_center):
    """下降前/下降中逐 link 检查桌面与非目标器械；默认零开销。"""
    if not host.SAFETY.enabled:
        return
    boxes = []
    links = list(getattr(host.GRIPPER, "finger_links", ()))
    base_link = getattr(host.GRIPPER, "base_link", -1)
    if base_link >= 0:
        links.append(base_link)
    try:
        for link in links:
            boxes.append((link, p.getAABB(robot.id, link)))
        if not boxes:
            raise ValueError("夹爪没有可用于碰撞预检的 link")
        obstacles = {}
        if not host.BACKEND.is_real:
            for key, other_id in st.tools.items():
                if other_id != tool_id and isinstance(other_id, int):
                    obstacles[key] = p.getAABB(other_id)
        table_z = (real_work_surface_z(host, tool_center[0], tool_center[1])
                   if host.BACKEND.is_real else host.TABLE_HEIGHT)
    except (TypeError, ValueError) as exc:
        raise host.SafetyStop(f"碰撞预检输入无效：{exc}") from exc
    # 不把底座与左右指合并成一个大 AABB：那会把手指之间的空区当成实体，
    # 在密集器械场景误报碰撞。逐 link 保守性更低，但仍不依赖仿真接触真值。
    for link, gripper in boxes:
        ok, reason = host.SAFETY.check_collision(gripper, table_z, obstacles)
        if not ok:
            print(f"  [安全] 碰撞预检停机: link={link} {reason}")
            raise host.SafetyStop(reason)


def _wrist_refine_offset(host, tool_type, planned_xy):
    """可选腕部观测修正：无开关零行为；启用后 provider 失败必须中止。"""
    if os.environ.get("WRIST_REFINE_ENABLE", "0") != "1":
        return np.zeros(2)
    provider = getattr(host, "WRIST_TARGET_PROVIDER", None)
    if provider is None:
        raise host.SafetyStop("WRIST_REFINE_ENABLE=1 但未配置 WRIST_TARGET_PROVIDER")
    try:
        observed = provider(tool_type)
        from core.grasp_6d import thresholded_offset
        return thresholded_offset(
            observed, planned_xy,
            threshold_m=float(os.environ.get("WRIST_REFINE_THRESHOLD_M", "0.003")),
            max_correction_m=float(os.environ.get("WRIST_REFINE_MAX_M", "0.015")))
    except Exception as exc:
        raise host.SafetyStop(f"腕部相机微调观测失败：{exc}") from exc


# ---- 仿真放置验收（SIM_PLACE=1，仅仿真；真机放置仍走 REAL_PLACE_POINTS_JSON） ----
# 放置区候选：整张桌面（留 2cm 边距）的 2cm 网格，优先器械初始摆放矩形之外。
# 旧实现只有 4 个固定点，某件器械停在边缘时 4 点会同时被净空判据排除，
# 直接判 NO_ZONE；网格化后可选落点更多，但净空/落点半径判据完全不变。
SIM_PLACE_RADIUS = float(os.environ.get("SIM_PLACE_RADIUS", "0.055"))
SIM_PLACE_TOOL_CLEAR = float(os.environ.get("SIM_PLACE_TOOL_CLEAR", "0.16"))
SIM_PLACE_GRID_STEP = float(os.environ.get("SIM_PLACE_GRID_STEP", "0.02"))
SIM_PLACE_EDGE_MARGIN = float(os.environ.get("SIM_PLACE_EDGE_MARGIN", "0.02"))
SIM_PLACE_DEBUG = os.environ.get("SIM_PLACE_DEBUG", "0") == "1"


def _place_zone_candidates(center, half):
    """桌面候选落点网格（留边距），供净空/器械足印/IK 筛选。"""
    cx, cy = float(center[0]), float(center[1])
    h = float(half)
    m = SIM_PLACE_EDGE_MARGIN
    step = max(1e-3, SIM_PLACE_GRID_STEP)

    def _lin(a, b):
        n = max(1, int(round((b - a) / step)))
        return [a + (b - a) * i / n for i in range(n + 1)]

    return [(x, y) for y in _lin(cy - h + m, cy + h - m)
            for x in _lin(cx - h + m, cx + h - m)]


def _sim_place(host, robot, st, tool_id, tool_type, grip_safe):
    """抓取成功后把器械搬到放置区并松开，判定放置结果。

    仅仿真可用（真机放置走 REAL_PLACE_POINTS_JSON + 视觉跟踪）。只输出
    ``[放置结果] PASS_PLACE/FAIL_PLACE_*``，不改变抓取本身的验收标签。
    """
    spec = host.TOOL_SPECS[tool_type]
    tool_h = float(spec["height"])
    table = host.TABLE_HEIGHT
    others = [(_k, _v) for _k, _v in st.tools.items()
              if isinstance(_v, int) and _v != tool_id]

    def _fail(tag, detail=""):
        print(f"  [放置结果] {tag} tool={tool_type} {detail}".rstrip(), flush=True)
        return False

    def _hits():
        """放置过程中与其它器械的接触（夹爪或已夹器械碰到都算碰撞）。"""
        bad = []
        for _k, _v in others:
            if p.getContactPoints(bodyA=robot.id, bodyB=_v) or \
                    p.getContactPoints(bodyA=tool_id, bodyB=_v):
                bad.append(_k)
        return bad

    # 1) 器械中心相对末端的偏移：先测量，供选点 IK 与实际搬运共用同一目标。
    #    必须沿用抬升结束时的实际 EE 姿态：器械常被夹在偏离几何中心 30–50mm
    #    处，若搬运改用另一个姿态分支（如 flip 后 yaw 差 180°），该偏置会随
    #    姿态旋转，器械中心会偏离落点约 2×夹持偏置（实测 70–90mm）。
    #    搬运前先把夹持收紧约 0.8mm：6N 抓握在偏中心夹持时（止血钳偏 44mm）
    #    横向搬运会滑转 20–90mm，收紧可提高摩擦转矩；释放仍用原安全开度。
    grip_hold = max(0.0015, float(grip_safe) - 0.0008)
    for _ in range(15):
        host.grip_position_control(robot, grip_hold)
        p.stepSimulation()
        host.safety_gate(robot)
    tc0 = host.get_tool_center(tool_id, tool_type)
    ee_state = p.getLinkState(robot.id, robot.eef_id, computeForwardKinematics=1)
    ee0 = np.array(ee_state[0])
    place_orn = p.getEulerFromQuaternion(ee_state[1])
    tool_ee_off = np.asarray(tc0, float) - ee0
    # 器械足印与最低点：按当前姿态算，倾角存在时不能再拿厚度一半当安全高度，
    # 否则长器械一端会在下降段压到桌面被拖偏（e2e forceps seed4 实测 70mm）。
    tb = tool_model.tool_bounds(spec)
    fp_hx = (tb[0][1] - tb[0][0]) / 2.0
    fp_hy = (tb[1][1] - tb[1][0]) / 2.0
    fp_hz = (tb[2][1] - tb[2][0]) / 2.0
    tbase_orn = p.getBasePositionAndOrientation(tool_id)[1]
    rot = np.array(p.getMatrixFromQuaternion(tbase_orn)).reshape(3, 3)
    ext_x = fp_hx * abs(rot[0, 0]) + fp_hy * abs(rot[0, 1])
    ext_y = fp_hx * abs(rot[1, 0]) + fp_hy * abs(rot[1, 1])
    low_off = fp_hx * abs(rot[2, 0]) + fp_hy * abs(rot[2, 1]) + fp_hz * abs(rot[2, 2])
    target_tc_z = table + low_off + 0.004

    def _ee_target(zx0, zy0, z):
        return [zx0 - tool_ee_off[0], zy0 - tool_ee_off[1], z - tool_ee_off[2]]

    def _solve_placed(zx0, zy0, z, seed=None):
        """按器械偏置补偿后的真实 EE 目标求 IK（与搬运执行用同一姿态与目标）。"""
        return host.ik_solve_simple(robot, _ee_target(zx0, zy0, z), place_orn,
                                    seed=seed, quiet=True)

    # 2) 选放置区：全桌网格中净空达标、足印不悬空、且趋近与落位 IK 都可达的点。
    #    优先放在器械初始摆放矩形之外；若桌面边缘会悬空，则退回桌面内部，
    #    避免长器械一端搭在桌沿、释放后翻落（e2e scalpel 实测 DROP/UNSTABLE）。
    center = np.asarray(getattr(host, "TABLE_CENTER", (0.5, 0.5)), float)[:2]
    half = float(getattr(host, "TABLE_HALF", 0.30))
    other_centers = [(_k, np.asarray(host.get_tool_center(_v, _k), float)[:2])
                     for _k, _v in others]
    spawn_x, spawn_y = 0.6 * half, 0.6 * half
    cands = []
    for zx0, zy0 in _place_zone_candidates(center, half):
        clear = min((float(np.hypot(zx0 - ox, zy0 - oy))
                     for _k, (ox, oy) in other_centers), default=9.9)
        if clear < SIM_PLACE_TOOL_CLEAR:
            continue
        fp = min(zx0 - (center[0] - half) - ext_x, (center[0] + half) - zx0 - ext_x,
                 zy0 - (center[1] - half) - ext_y, (center[1] + half) - zy0 - ext_y)
        outside = (abs(zx0 - center[0]) > spawn_x) or (abs(zy0 - center[1]) > spawn_y)
        cands.append((fp >= 0.0, outside, clear, fp, zx0, zy0))
    cands.sort(reverse=True)
    zone = None
    for _fp_ok, _outside, _clear, _fp, zx0, zy0 in cands:
        if (_solve_placed(zx0, zy0, host.APPROACH_HEIGHT) is not None
                and _solve_placed(zx0, zy0, target_tc_z) is not None):
            zone = (zx0, zy0)
            break
    if SIM_PLACE_DEBUG:
        print(f"  [放置选点] 其它器械={len(other_centers)} 净空合格={len(cands)} "
              f"足印外扩=({ext_x*1000:.0f},{ext_y*1000:.0f})mm 选中={zone}",
              flush=True)
    if zone is None:
        return _fail("FAIL_PLACE_NO_ZONE")
    zx, zy = zone

    def _move_holding(j_target, steps=140):
        """保持收紧后的夹持指令搬运：不能用 move_joints（它 reset 夹爪会松脱）。"""
        start = [p.getJointState(robot.id, j)[0]
                 for j in robot.arm_controllable_joints]
        # 按关节最大速度补足步数：否则大角度搬运会在规定步数内走不到位，
        # 末端落后于 IK 目标，表现为“器械偏离落点 70–100mm”。
        dmax = max(abs(a - b) for a, b in zip(start, j_target))
        steps = max(steps, int(math.ceil(dmax / 2.0 * 240.)) + 20)
        interp = max(1, steps - 20)
        for i in range(steps):
            t = min(1.0, i / interp)
            s = t * t * (3 - 2 * t)
            host.grip_position_control(robot, grip_hold)
            for k, jid in enumerate(robot.arm_controllable_joints):
                p.setJointMotorControl2(
                    robot.id, jid, p.POSITION_CONTROL,
                    start[k] + (j_target[k] - start[k]) * s,
                    force=2000, maxVelocity=2.0)
            p.stepSimulation()
            host.safety_gate(robot)
            time.sleep(1 / 240.)

    def _move_open(j_target, gripper_cmd, steps=50):
        """物理驱动移动并保持张开指令：抬离不能用 move_joints，它会每步
        reset 关节/夹爪， fingertips 会在器械附近瞬移扫过并把它打飞。"""
        start = [p.getJointState(robot.id, j)[0]
                 for j in robot.arm_controllable_joints]
        dmax = max(abs(a - b) for a, b in zip(start, j_target))
        steps = max(steps, int(math.ceil(dmax / 2.0 * 240.)) + 10)
        interp = max(1, steps - 10)
        for i in range(steps):
            t = min(1.0, i / interp)
            s = t * t * (3 - 2 * t)
            host.grip_position_control(robot, gripper_cmd)
            for k, jid in enumerate(robot.arm_controllable_joints):
                p.setJointMotorControl2(
                    robot.id, jid, p.POSITION_CONTROL,
                    start[k] + (j_target[k] - start[k]) * s,
                    force=2000, maxVelocity=2.0)
            p.stepSimulation()
            host.safety_gate(robot)
            time.sleep(1 / 240.)

    # 3) 抬到趋近高度，横移到放置区正上方
    tgt_x, tgt_y = zx, zy
    j_ap = _solve_placed(tgt_x, tgt_y, host.APPROACH_HEIGHT)
    if j_ap is None:
        return _fail("FAIL_PLACE_IK", "approach")
    _move_holding(j_ap, steps=220)
    hit = _hits()
    if hit:
        return _fail("FAIL_PLACE_COLLISION", f"transport={hit}")

    # 3b) 横向修正一次：器械常被夹在偏离几何中心 30–50mm 处，搬运中会在
    #     夹爪里转动，导致中心偏离落点（实测 70–90mm）。实测表明第一次按
    #     残差平移能显著减小误差，但第二次横向移动会让器械再次滑转 60–70mm，
    #     所以只修正一次；之后纯垂直下降，避免继续拖动器械。
    tc_now = host.get_tool_center(tool_id, tool_type)
    ex, ey = float(tc_now[0] - zx), float(tc_now[1] - zy)
    if math.hypot(ex, ey) > 0.008:
        ee_now = np.array(p.getLinkState(robot.id, robot.eef_id,
                                         computeForwardKinematics=1)[0])
        ee_goal = [ee_now[0] - ex, ee_now[1] - ey, ee_now[2]]
        j = host.ik_solve_simple(robot, ee_goal, place_orn, seed=j_ap, quiet=True)
        if SIM_PLACE_DEBUG:
            print(f"  [放置对齐] 残差=({ex*1000:.1f},{ey*1000:.1f})mm "
                  f"IK={'OK' if j is not None else 'NONE'}", flush=True)
        if j is not None:
            _move_holding(j, steps=80)
            j_ap = j
            hit = _hits()
            if hit:
                return _fail("FAIL_PLACE_COLLISION", f"align={hit}")

    # 4) 纯垂直分步下降（约 3cm/段，最后两段更慢）：XY 固定为当前实际 EE。
    ee_now = np.array(p.getLinkState(robot.id, robot.eef_id,
                                     computeForwardKinematics=1)[0])
    ee_goal = [ee_now[0], ee_now[1], target_tc_z - tool_ee_off[2]]
    n_desc = max(1, int(round(abs(ee_now[2] - ee_goal[2]) / 0.03)))
    seed = list(j_ap)
    for i in range(1, n_desc + 1):
        z = ee_now[2] + (ee_goal[2] - ee_now[2]) * i / n_desc
        j = host.ik_solve_simple(robot, [ee_goal[0], ee_goal[1], z],
                                 place_orn, seed=seed, quiet=True)
        if j is None:
            return _fail("FAIL_PLACE_IK", f"descend i={i}/{n_desc}")
        _move_holding(j, steps=30 if i > n_desc - 2 else 20)
        seed = list(j)
        hit = _hits()
        if hit:
            return _fail("FAIL_PLACE_COLLISION", f"descend={hit}")
    if SIM_PLACE_DEBUG:
        ee_end = p.getLinkState(robot.id, robot.eef_id,
                                computeForwardKinematics=1)[0]
        print(f"  [放置诊断] EE目标=({ee_goal[0]:.3f},{ee_goal[1]:.3f},{ee_goal[2]:.3f}) "
              f"EE实际=({ee_end[0]:.3f},{ee_end[1]:.3f},{ee_end[2]:.3f})", flush=True)

    # 5) 张开夹爪释放并抬离，留足时间让器械落稳
    pre_tc = host.get_tool_center(tool_id, tool_type)
    ee_pre = np.array(p.getLinkState(robot.id, robot.eef_id,
                                     computeForwardKinematics=1)[0])
    pre_err = float(np.hypot(pre_tc[0] - zx, pre_tc[1] - zy))
    off_pre = pre_tc[:2] - ee_pre[:2]
    open_len = host.opening_to_grip_len(0.05)
    for _ in range(40):
        host.grip_position_control(robot, open_len)
        p.stepSimulation()
        host.safety_gate(robot)
    # 松开后先原地等器械落稳，再抬离：否则指尖仍贴着器械，抬升会把止血钳等
    # 圆环器械拖/带出放置区（e2e hemostat seed3 实测滚出 93.6mm）。
    for _ in range(80):
        host.grip_position_control(robot, open_len)
        p.stepSimulation()
        host.safety_gate(robot)
    settle_tc = host.get_tool_center(tool_id, tool_type)
    settle_err = float(np.hypot(settle_tc[0] - zx, settle_tc[1] - zy))
    off_drift = float(np.hypot(off_pre[0] - tool_ee_off[0], off_pre[1] - tool_ee_off[1]))
    print(f"  [放置诊断] 释放前偏差={pre_err*1000:.1f}mm "
          f"落稳后偏差={settle_err*1000:.1f}mm 释放后位移="
          f"{float(np.hypot(settle_tc[0]-pre_tc[0], settle_tc[1]-pre_tc[1]))*1000:.1f}mm "
          f"夹持偏移漂移={off_drift*1000:.1f}mm", flush=True)
    # 抬离必须沿搬运终点同一 EE 位置垂直上升；直接用 zone 中心会让 EE 水平
    # 平移一个器械偏置，张开的手指会顺势把器械拖出落点。器械刚释放时仍在
    # 指尖附近，快速或带弧线的运动会把器械打飞（e2e scalpel 实测 1.7m/s、
    # z 被抛到 0.38m），所以前 8cm 用 1cm 小步慢速直上，脱离后再抬到趋近高度。
    ee_lift = np.array(p.getLinkState(robot.id, robot.eef_id,
                                      computeForwardKinematics=1)[0])
    # 松爪后夹爪仍可能与器械保持轻接触；快速/大跨度回撤会把器械拖走
    # （e2e scalpel seed0：加速段再拖 40mm，把 5mm 成功放置变成 55mm 失败）。
    # 只做 8cm 慢速直上，一旦拖动超过 8mm 立即停手，不再快速抬到趋近高度。
    ee_lift = np.array(p.getLinkState(robot.id, robot.eef_id,
                                      computeForwardKinematics=1)[0])
    for i in range(1, 9):
        j = host.ik_solve_simple(robot, [ee_lift[0], ee_lift[1],
                                         ee_lift[2] + 0.01 * i],
                                 place_orn, quiet=True)
        if j is None:
            break
        _move_open(j, open_len, steps=60)
        _tc = host.get_tool_center(tool_id, tool_type)
        _drag = float(np.hypot(_tc[0] - settle_tc[0], _tc[1] - settle_tc[1]))
        if SIM_PLACE_DEBUG:
            _ct = p.getContactPoints(bodyA=robot.id, bodyB=tool_id)
            print(f"  [抬离] dz={0.01*i*1000:.0f}mm tc=({_tc[0]:.3f},{_tc[1]:.3f}) "
                  f"拖动={_drag*1000:.1f}mm 接触={len(_ct)} "
                  f"连杆={sorted({c[3] for c in _ct})}", flush=True)
        if _drag > 0.008:
            break

    # 指尖仍与器械接触时（镊子环状结构会挂住指面，e2e forceps seed19 实测
    # 抬 30mm 仍接触），先沿远离器械中心的方向水平退出 1–3cm 把指尖剥离，
    # 再补一段垂直抬离；全程开爪慢速。判据仍是“最终无接触”，没有放宽。
    if p.getContactPoints(bodyA=robot.id, bodyB=tool_id):
        _ee = np.array(p.getLinkState(robot.id, robot.eef_id,
                                      computeForwardKinematics=1)[0])
        _tc = host.get_tool_center(tool_id, tool_type)
        _dx, _dy = float(_ee[0] - _tc[0]), float(_ee[1] - _tc[1])
        _n = math.hypot(_dx, _dy)
        if _n > 1e-6:
            _ux, _uy = _dx / _n, _dy / _n
            for k in range(1, 4):
                _goal = [_ee[0] + _ux * 0.01 * k, _ee[1] + _uy * 0.01 * k, _ee[2]]
                j = host.ik_solve_simple(robot, _goal, place_orn, quiet=True)
                if j is None:
                    break
                _move_open(j, open_len, steps=60)
                if not p.getContactPoints(bodyA=robot.id, bodyB=tool_id):
                    break
        _ee2 = np.array(p.getLinkState(robot.id, robot.eef_id,
                                       computeForwardKinematics=1)[0])
        for i in range(1, 6):
            j = host.ik_solve_simple(robot, [_ee2[0], _ee2[1], _ee2[2] + 0.01 * i],
                                     place_orn, quiet=True)
            if j is None:
                break
            _move_open(j, open_len, steps=60)
            if not p.getContactPoints(bodyA=robot.id, bodyB=tool_id):
                break

    # 释放后器械可能仍带残余旋转/滑动（e2e scalpel seed15 实测 2s 后仍
    # 57.8mm/s），按需延长静置，直到静止或达到上限；速度判据本身不变。
    for _ in range(480):
        p.stepSimulation()
        host.safety_gate(robot)
    for _ in range(4):
        _lv, _av = p.getBaseVelocity(tool_id)
        if float(np.linalg.norm(_lv)) <= 0.03 and float(np.linalg.norm(_av)) <= 0.3:
            break
        for _ in range(240):
            p.stepSimulation()
            host.safety_gate(robot)

    # 6) 判定：落点在放置区、落在桌面高度、已脱离夹爪、静止、无其它器械接触
    final_tc = host.get_tool_center(tool_id, tool_type)
    pos_err = float(np.hypot(final_tc[0] - zx, final_tc[1] - zy))
    lin_v, ang_v = p.getBaseVelocity(tool_id)
    spd = float(np.linalg.norm(lin_v))
    aspd = float(np.linalg.norm(ang_v))
    detail = (f"zone=({zx:.3f},{zy:.3f}) final=({final_tc[0]:.3f},{final_tc[1]:.3f},"
              f"{final_tc[2]:.3f}) xy_err={pos_err*1000:.1f}mm "
              f"v={spd*1000:.1f}mm/s w={math.degrees(aspd):.1f}°/s")
    hit = _hits()
    if hit:
        return _fail("FAIL_PLACE_COLLISION", f"rest={hit} " + detail)
    if not ((table - 0.008) <= final_tc[2] <= (table + tool_h + 0.03)):
        return _fail("FAIL_PLACE_DROP", detail)
    if pos_err > SIM_PLACE_RADIUS:
        return _fail("FAIL_PLACE_OUT_OF_ZONE", detail)
    if p.getContactPoints(bodyA=robot.id, bodyB=tool_id):
        return _fail("FAIL_PLACE_NOT_RELEASED", detail)
    if spd > 0.03 or aspd > 0.3:
        return _fail("FAIL_PLACE_UNSTABLE", detail)
    print(f"  [放置结果] PASS_PLACE tool={tool_type} {detail}", flush=True)
    return True


def run(host, st, ui, robot, init_pose, cmd):
    # ---- 执行抓取 ----
    # 目标工具这一帧没被视觉识别到：给出明确提示，而不是静默忽略
    if (cmd in host.TOOL_SPECS and cmd not in st.tools and not st.grasp_triggered):
        print(f"  [提示] 当前视觉未识别到 {host.TOOL_SPECS[cmd]['name_cn']}，"
              "请把器械放到相机视野内后重试")
        ui.dialog.set_status(f"未识别到 {host.TOOL_SPECS[cmd]['name_cn']}")
        ui.update_status_text(f"未识别: {host.TOOL_SPECS[cmd]['name_cn']}", [0.8, 0.4, 0])
        cmd = None
    if cmd and cmd in st.tools and not st.grasp_triggered:
        if cmd in st.grasped_tools:
            print(f"  [提示] {host.TOOL_SPECS[cmd]['name_cn']} 已被抓走，请先按 R 重置")
            cmd = None
            return "continue"
        st.grasp_triggered = True
        host.BACKEND.clear_stop()
        tool_type = cmd
        host._set_current_grasp_tool(tool_type)
        tool_spec = host.TOOL_SPECS[tool_type]
        # 真机/仿真 tool_id 含义不同：
        #   仿真 = PyBullet body_id（整数）
        #   真机 = 感知信息 dict（{pos, yaw, ...}）——predict_grasp_params 不用它
        # 统一用 TOOL_SPECS 里拿不到的 None 作真机 body_id 占位
        if host.BACKEND.is_real:
            tool_id = None
            host._SAFETY_TOOL_ID = None
        else:
            tool_id = st.tools[tool_type]
            host._SAFETY_TOOL_ID = tool_id
        # 每次抓取前先清理上一次的约束，再重新感知：
        ui.clear_constraint()
        # 拍照前先收臂：仿真模式下上一次抓取后手臂还挡着相机
        if not host.BACKEND.is_real:
            host.move_to_joints(robot, init_pose, robot.gripper_range[1],
                           settle_steps=20, interp_steps=60)
            host.perceive_scene(st.tools)
        else:
            # 真机：重新做一次视觉感知（写入 PERCEIVED，供抓取网络使用）
            st.tools = host.perceive_real_scene()
        for t in st.grasped_tools:
            host.PERCEIVED.pop(t, None)
        # 抓取参数接口（7 维）：来源为视觉识别 / 几何规则，执行层无需改动
        try:
            gp = host.predict_grasp_params(tool_id, tool_type,
                                      source=host.GRASP_SOURCE, perceived=host.PERCEIVED,
                                      conditioning=host._ACTIVE_CONDITION)
        except RuntimeError as err:
            print(f"  ❌ {err}")
            ui.update_status_text(f"未识别到 {tool_spec['name_cn']}", [0.8, 0.2, 0.2])
            ui.dialog.set_status("视觉未识别到该工具，请换一个")
            st.grasp_triggered = False
            cmd = None
            if st.auto_mode:
                # 自动验收模式不重试，直接以失败结束，避免空转死循环
                contract.early_fail("视觉未识别/无抓取点")
                raise KeyboardInterrupt
            return "continue"
        # 记录本次参数来源：perception 源下部分器械跳过仿真真值启发式
        host._set_current_grasp_tool(tool_type, gp.source)
        # 示教录制：从趋近开始记录每一步（观测里带上本次抓取点/朝向/宽度）
        host._record_start(robot, tool_type,
                      target=(gp.x, gp.y, gp.z, gp.yaw, gp.width))
        tool_w = gp.width
        # 开度规划（按“两垫内表面间距”定义，再换算成开度参数）
        #   下降：工具宽 + 20mm（指节比垫面向内突出，26mm 垫距实测仍会蹭飞
        #         止血钳；+12mm 时每侧净空只剩约 6mm，横向误差 3mm 就接触）
        #   中间：工具宽 + 3mm
        #   最终：工具宽的 60%（下限 2mm）。视觉宽度是整条器械的最大宽度，
        #         镊子/锥形件在落点处更窄，按"最大宽度-0.5mm"会合不拢（实测 0 接触）；
        #         器械是刚体，位置控制到更小开度只会被器械挡住并形成夹紧力
        L_preshape = host.opening_to_grip_len(tool_w + 0.020)
        L_mid = host.opening_to_grip_len(tool_w + 0.003)
        # 「回松」最终开度：CLOSE_SCALE<1 会把细杆件夹得过紧、挤偏打滑
        # （实测 scalpel 系数 0.3~0.42 打滑、0.6 通过）。默认甜点系数 1.0
        # 已是受力最均衡值，故下限钳到 1.0，避免过紧；>1 的主动放宽仍保留。
        _cs_eff = max(host.CLOSE_SCALE, 1.0)
        if host.CLOSE_SCALE < 1.0:
            print(f"    [回松] close_scale={host.CLOSE_SCALE:g}<1 会过度夹紧细杆件，"
                  f"已回松至默认甜点系数 1.0")
        L_final = host.opening_to_grip_len(max(0.002, tool_w * 0.6 * _cs_eff))
        print(f"\n  >>> 开始抓取：{tool_spec['name_cn']} <<<")
        ui.dialog.set_status(f"正在抓取 {tool_spec['name_cn']}...")
        ui.update_status_text(f"抓取中: {tool_spec['name_cn']}", [0.8, 0.4, 0])

        # 移除旧约束（已在预测前清理，这里只保留兜底保护）
        ui.clear_constraint()

        # 读取工具基座位姿（仅用于日志显示；真机没有 body id）
        tool_pos = None
        if tool_id is not None:
            tool_pos, _ = p.getBasePositionAndOrientation(tool_id)
        # 从接口取 7 维抓取参数（与上面的 gp 是同一次预测结果）
        tool_center = np.array([gp.x, gp.y, gp.z])
        tool_yaw = gp.yaw
        # 抓取接口给的是 UR5 ee 约定（工具轴=局部X）；换机器人需转换末端朝向
        grasp_orn = (robot.grasp_orn(gp.roll, gp.pitch, gp.yaw)
                     if hasattr(robot, "grasp_orn")
                     else [gp.roll, gp.pitch, gp.yaw])
        print(f"  [参数] 来源={gp.source} "
              f"pos=({gp.x:.3f},{gp.y:.3f},{gp.z:.3f}) "
              f"rpy=({math.degrees(gp.roll):.0f},{math.degrees(gp.pitch):.0f},"
              f"{math.degrees(gp.yaw):.0f})° width={gp.width*1000:.1f}mm")
        if tool_pos is not None:
            print(f"  [信息] 工具基座=({tool_pos[0]:.3f},{tool_pos[1]:.3f},"
                  f"{tool_pos[2]:.3f})  "
                  f"几何中心=({tool_center[0]:.3f},{tool_center[1]:.3f},"
                  f"{tool_center[2]:.3f})")

        # T2 夹持点沿轴守卫：仿真下用真值估计指令抓取点相对器械中心的沿轴偏差，
        # 中等幅度偏差则把目标沿工具长轴拉回器械中线（保留横向对位）；偏差过大
        # 跳过，避免把有效抓取点拽到几何中心反而打滑（forceps seed6/14）。
        if (host.ALONG_AXIS_GUARD_ON and tool_id is not None
                and not host._perception_legacy_target(tool_type, gp.source)):
            _cxy, _guard_along = host._along_axis_correct_xy(
                tool_id, tool_type, tool_center[:2], tool_yaw)
            if abs(_guard_along) > host.ALONG_AXIS_GUARD_MM:
                tool_center = tool_center.copy()
                tool_center[0], tool_center[1] = float(_cxy[0]), float(_cxy[1])
                if abs(_guard_along) > host.ALONG_AXIS_GUARD_MAX:
                    print(f"  [夹持点守卫] 沿轴偏 {_guard_along*1000:+.1f}mm 过大，"
                          f"跳过修正（交由感知补正/抬升重抓兜底）")
                else:
                    print(f"  [夹持点守卫] 抓取点沿轴偏 {_guard_along*1000:+.1f}mm "
                          f"→ 回移到器械中线 ({tool_center[0]:.3f},{tool_center[1]:.3f})")

        # 阶段1：趋近到目标抓取点正上方
        print("  [阶段1] 趋近（对准目标抓取点）...")
        j_approach = host.ik_solve_simple(robot, [tool_center[0], tool_center[1], host.APPROACH_HEIGHT], grasp_orn)
        if hasattr(robot, "flip_orn") and (j_approach is None or host.BACKEND.is_real):
            # 原朝向无解时翻转救回；真机即使两边都有解，也选关节行程更小者，
            # 避免 J6 从 +170° 绕到 -140° 而多转近一整圈。
            orn_flip = robot.flip_orn(grasp_orn)
            j_flip = host.ik_solve_simple(
                robot, [tool_center[0], tool_center[1], host.APPROACH_HEIGHT], orn_flip)
            if j_flip is not None:
                choose_flip = j_approach is None
                if j_approach is not None:
                    seed = [p.getJointState(robot.id, j)[0]
                            for j in robot.arm_controllable_joints]
                    travel = max(abs(a - b) for a, b in zip(seed, j_approach))
                    travel_flip = max(abs(a - b) for a, b in zip(seed, j_flip))
                    choose_flip = travel_flip < travel
                    if choose_flip:
                        print(f"  [趋近] 等价翻转减少最大关节行程："
                              f"{math.degrees(travel):.1f}° -> {math.degrees(travel_flip):.1f}°")
                if choose_flip:
                    j_approach = j_flip
                    grasp_orn = orn_flip
                    if not host.BACKEND.is_real:
                        print("  [提示] 原朝向 IK 无解 → 绕工具轴翻转 180° 重解成功")
        if j_approach is None and hasattr(robot, "arm_rest_poses"):
            # 当前关节种子无解时，改用物理零位种子重试：臂停在任意位姿时
            # PyBullet IK 可能收敛到错误分支而误判"无解"（离线实测零位种子 100% 可解）。
            _orns_seed = [grasp_orn]
            if hasattr(robot, "flip_orn"):
                _orns_seed.append(robot.flip_orn(grasp_orn))
            for _orn_try in _orns_seed:
                j_approach = host.ik_solve_simple(
                    robot, [tool_center[0], tool_center[1], host.APPROACH_HEIGHT],
                    _orn_try, seed=list(robot.arm_rest_poses), quiet=True)
                if j_approach is not None:
                    grasp_orn = _orn_try
                    print("  [趋近] 物理零位种子重解成功")
                    break
        if j_approach is None and host.BACKEND.is_real:
            # 真机趋近兜底：原朝向+翻转在首选高度均无解时，放宽位置容差并遍历多个
            # 趋近高度（趋近只需到工具正上方，下降段会精确对中），选关节行程最小者。
            import os as _os
            _tol = float(_os.environ.get("GRASP_APPROACH_POS_TOL", "0.025"))
            # 0.10~0.13 对真机太低：垫底已接近桌面，交给触底保护会直接放弃
            _hs = [h for h in (0.16, 0.18, 0.20, 0.24)
                   if abs(h - host.APPROACH_HEIGHT) > 1e-6]
            _best = None
            _orns = [grasp_orn]
            if hasattr(robot, "flip_orn"):
                _orns.append(robot.flip_orn(grasp_orn))
            _seed_list = [None]
            if hasattr(robot, "arm_rest_poses"):
                _seed_list.append(list(robot.arm_rest_poses))
            for _h in _hs:
                for _orn in _orns:
                    for _sd in _seed_list:
                        _j = host.ik_solve_simple(robot, [tool_center[0], tool_center[1], _h],
                                                  _orn, pos_tol=_tol, quiet=True, seed=_sd)
                        if _j is not None:
                            _cur = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
                            _tr = max(abs(a - b) for a, b in zip(_cur, _j))
                            if _best is None or _tr < _best[0]:
                                _best = (_tr, _j, _orn, _h)
            if _best is not None:
                j_approach, grasp_orn = _best[1], _best[2]
                print(f"  [趋近] 真机兜底：改用高度 {_best[3]:.2f}m + 位置容差{_tol*1000:.0f}mm 求解成功")
        if j_approach is None:
            print("  [错误] IK求解失败！")
            st.grasp_triggered = False
            if st.auto_mode:
                contract.early_fail("趋近 IK 无解")
                raise KeyboardInterrupt
            return "continue"
        # 趋近开口：不再开到最大（对 10mm 细器械会显得过大且闭合行程长），
        # 用"工具宽+20mm"的预张开量，闭合段再分级收拢。
        host.move_to_joints(robot, j_approach, L_preshape, settle_steps=40, interp_steps=80)
        _collision_gate(host, robot, st, tool_id, tool_center)

        # 诊断模式：只验证"趋近高度 + 垫底离桌余量"，绝不进入下降/闭合。
        # 放在真实抓取前做安全确认，避免再次压桌。用完必须显式关闭该环境变量。
        if os.environ.get("GRASP_APPROACH_ONLY") == "1":
            for _ in range(20):
                host.reset_gripper_joints(robot, L_preshape)
            _pad = host.get_gripper_pad_midpoint(robot)
            _laabb = p.getAABB(robot.id, host.L_PAD_LINK)
            _raabb = p.getAABB(robot.id, host.R_PAD_LINK)
            _half = _pad[2] - min(_laabb[0][2], _raabb[0][2])
            _table = (real_work_surface_z(host, tool_center[0], tool_center[1])
                      if host.BACKEND.is_real else host.TABLE_HEIGHT)
            print(f"  [趋近验证] 目标抓取点 z={tool_center[2]:.4f}m  "
                  f"垫中心 z={_pad[2]:.4f}m  垫高={2*_half*1000:.1f}mm")
            print(f"  [趋近验证] 垫底 z={_pad[2]-_half:.4f}m  桌面 z={_table:.4f}m  "
                  f"余量={1000*(_pad[2]-_half-_table):.1f}mm  "
                  f"（>0 表示未触桌）")
            raise KeyboardInterrupt

        # 阶段2：分段下降，中途用实测残差自动对中到目标抓取点
        print("  [阶段2] 下降（分段自动对中）...")
        # 先切到预张开并稳定，再按当前实际姿态测量垫的真实几何
        for _ in range(20):
            host.reset_gripper_joints(robot, L_preshape)
            if not host._backend_for(robot).is_real:
                p.stepSimulation()
        ee_approach = np.array(p.getLinkState(robot.id, robot.eef_id, computeForwardKinematics=1)[0])
        pad_approach = host.get_gripper_pad_midpoint(robot)
        pad_offset = pad_approach - ee_approach
        # 用 AABB 求垫底相对垫中点的距离（垫片高约37mm，垫中点并不在垫子中部）
        laabb = p.getAABB(robot.id, host.L_PAD_LINK)
        raabb = p.getAABB(robot.id, host.R_PAD_LINK)
        pad_half_h = pad_approach[2] - min(laabb[0][2], raabb[0][2])
        # 抓取点可能偏离几何中心（网络学的是可行抓取区），
        # 所以高度/对中都用接口给出的目标点，不再用仿真真值
        tool_center_z = float(gp.z)
        is_real = host.BACKEND.is_real
        table_height = (real_work_surface_z(host, tool_center[0], tool_center[1])
                        if is_real else host.TABLE_HEIGHT)
        pre_close_pad_z = tool_center_z
        # 安全校验：垫底仍须高于桌面（真机使用标定平面在目标点的高度）。
        # 真机余量比仿真大：镜像垫片尺寸与实物有数 mm 偏差，1.5mm 会压到桌面。
        _clear = REAL_PAD_TABLE_CLEARANCE if is_real else host.PAD_TABLE_CLEARANCE
        _floor_pad_z = table_height + _clear + pad_half_h
        if pre_close_pad_z < _floor_pad_z:
            pre_close_pad_z = _floor_pad_z
            if is_real:
                print(f"    [高度] 真机保守下限：垫底=桌面+{_clear*1000:.0f}mm"
                      f"（目标抓取点偏低 {1000*(tool_center_z-_floor_pad_z):+.1f}mm）")
            else:
                print("    [高度] 托架偏低，退回垫底留余量定位")
        pre_close_ee_z = pre_close_pad_z - pad_offset[2]
        print(f"    [高度] 垫片高={pad_half_h*2*1000:.1f}mm 垫中心目标z={pre_close_pad_z:.4f} "
              f"垫底z={pre_close_pad_z - pad_half_h:.4f} 工具中心z={tool_center_z:.4f} "
              f"托架顶z={table_height + host.REST_HEIGHT:.4f} 桌面z={table_height:.3f}")

        # 第一段：从趋近高度降到闭合高度上方 6cm 的中间点
        mid_pad_z = pre_close_pad_z + 0.06
        # 用 tool_center（已应用沿轴守卫修正）而非直接读 gp，保证修正生效
        tc_now = tool_center.copy()
        # 仅日志对比；真机没有工具 body id，用视觉抓取点代替
        tc_before_descent = (None if host.BACKEND.is_real
                             else host.get_tool_center(tool_id, tool_type).copy())
        ee_high = [tc_now[0] - pad_offset[0], tc_now[1] - pad_offset[1], host.APPROACH_HEIGHT]
        ee_mid = [tc_now[0] - pad_offset[0], tc_now[1] - pad_offset[1], mid_pad_z - pad_offset[2]]
        j_high = host.ik_solve_simple(robot, ee_high, grasp_orn)
        j_mid = host.ik_solve_simple(robot, ee_mid, grasp_orn)
        # IK 在远端工作空间边界可能无解；此处不能直接索引 None（会抛
        # TypeError 逃出 RuntimeError 兜底，导致进程崩溃）。退化为：
        # 高位无解→沿用已成功的趋近关节；中间点无解→跳过中间段。
        if j_high is None:
            j_high = list(j_approach)
            print("  [警告] 高位下降 IK 无解，沿用趋近关节继续")
        if j_mid is None:
            j_mid = list(j_high)
            print("  [警告] 中间点 IK 无解，跳过中间段")
        descent_debug_state = {"seen": set(), "contacted": False}
        _real_stall = {"prev": None, "n": 0}

        def _real_descent_guard(label):
            """真机下降逐段守卫：关节长时间不动（顶桌/卡死）或垫底触底立即中止。

            抓取过程中不做任何位置修正，只做"停"的判定；异常向上抛，
            由 night_campaign 的 home_arm() 统一回正。
            """
            joints = getattr(host.BACKEND._last, "joints", None)
            if joints and not any(v is None for v in joints):
                prev = _real_stall["prev"]
                _real_stall["prev"] = list(joints)
                if prev is not None:
                    moved = max(abs(a - b) for a, b in zip(joints, prev))
                    _real_stall["n"] = (_real_stall["n"] + 1
                                        if moved < REAL_DESCENT_STALL_DEG else 0)
                    if _real_stall["n"] >= REAL_DESCENT_STALL_STEPS:
                        raise RuntimeError(
                            f"下降受阻（{label}）：连续 {_real_stall['n']} 步关节最大变化"
                            f" < {REAL_DESCENT_STALL_DEG:.2f}°，疑似顶桌/卡死，"
                            "已停止并准备回正")
            pad_bottom = host.get_gripper_pad_midpoint(robot)[2] - pad_half_h
            # 工作面已包含"本子厚度"；允许 3mm 下压余量（本子是软的），
            # 超过则视为异常下探（例如 IK 残差 10mm 级），立即中止。
            floor = table_height - 0.003
            if pad_bottom < floor:
                raise RuntimeError(
                    f"下降触底保护（{label}）：垫底 {pad_bottom:.4f}m 低于 "
                    f"工作面 {table_height:.4f}m - 3mm，"
                    "已停止并准备回正")

        half_steps = host.GRASP_STEPS // 2
        for step in range(half_steps + 1):
            s = step / half_steps
            j_step = [j_high[j] + (j_mid[j] - j_high[j]) * s for j in range(6)]
            host.step_to_joints(robot, j_step, L_preshape)
            _collision_gate(host, robot, st, tool_id, tool_center)
            host.descent_contact_debug(robot, tool_id, tool_type, tool_spec, tc_before_descent,
                                  "high-mid", step, descent_debug_state)
            if is_real:
                _real_descent_guard("high-mid")

        # 中途实测：垫中点与目标抓取点的残差，用于第二段修正（不使用仿真真值）
        pad_now = host.get_gripper_pad_midpoint(robot)
        resid = tc_now[:2] - pad_now[:2]
        if is_real:
            # 真机：抓取过程中不微调，残差只记录不修正
            resid = np.zeros(2)
            print(f"    [对中] 中间点残差=({(tc_now[0]-pad_now[0])*1000:.0f},"
                  f"{(tc_now[1]-pad_now[1])*1000:.0f})mm（真机不修正，结束前统一判定）")
        else:
            resid = np.clip(resid, -0.03, 0.03)  # 单次修正限幅 30mm，防跳变
            print(f"    [对中] 中间点 垫=({pad_now[0]:.3f},{pad_now[1]:.3f})  "
                  f"目标抓取点=({tc_now[0]:.3f},{tc_now[1]:.3f})  "
                  f"残差=({resid[0]*1000:.0f},{resid[1]*1000:.0f})mm")

        wrist_delta = _wrist_refine_offset(host, tool_type, tc_now[:2])
        if np.linalg.norm(wrist_delta) > 0:
            resid = resid + wrist_delta
            tc_now = tc_now.copy()
            tc_now[:2] += wrist_delta
            print(f"    [腕部微调] 超过阈值，修正=({wrist_delta[0]*1000:+.1f},"
                  f"{wrist_delta[1]*1000:+.1f})mm")
        elif os.environ.get("WRIST_REFINE_ENABLE", "0") == "1":
            print("    [腕部微调] 偏移未超阈值，保持原轨迹")

        # 第二段：按残差修正后降到闭合高度
        ee_low = [ee_mid[0] + resid[0], ee_mid[1] + resid[1], pre_close_ee_z]
        j_low = host.ik_solve_simple(
            robot, ee_low, grasp_orn,
            pos_tol=(REAL_LOW_IK_POS_TOL_M if is_real else None))
        if j_low is None:
            if is_real:
                raise RuntimeError(
                    f"低位 IK 无满足 {REAL_LOW_IK_POS_TOL_M*1000:.0f}mm 的解，"
                    "放弃本次并回正（避免实际落点低 10mm 压桌）")
            print("  [警告] 低位IK求解失败，沿用中间点")
            j_low = j_mid
        remaining = host.GRASP_STEPS - half_steps
        for step in range(remaining + 1):
            s = step / remaining
            j_step = [j_mid[j] + (j_low[j] - j_mid[j]) * s for j in range(6)]
            host.step_to_joints(robot, j_step, L_preshape)
            _collision_gate(host, robot, st, tool_id, tool_center)
            host.descent_contact_debug(robot, tool_id, tool_type, tool_spec, tc_before_descent,
                                  "mid-low", step, descent_debug_state)
            if is_real:
                _real_descent_guard("mid-low")

        # 闭环高度对齐：低位 IK 的位置残差（默认容差 10mm）会让垫中心比目标高
        # 数 mm。垫片整体偏高时器械落在垫片上缘/指节处，闭合会把轻器械顶走、
        # 退化成单侧接触后打滑（seed201 手术刀）。这里用实测垫中心把 z 残差补回。
        # perception 源 + 宽器械（hemostat）不适用：下压会把器械顶走。
        # 真机不在抓取过程中闭环微调高度：高度已按保守下限规划，偏差交抓前判定
        _height_align = (host.HEIGHT_ALIGN_ON and not is_real
                         and not host._perception_legacy_target(tool_type, gp.source))
        for _ in range(2 if _height_align else 0):
            pad_z_err = pre_close_pad_z - float(host.get_gripper_pad_midpoint(robot)[2])
            if abs(pad_z_err) <= 0.0015:
                break
            j_z = host.ik_solve_simple(robot, [ee_low[0], ee_low[1],
                                          pre_close_ee_z + pad_z_err], grasp_orn)
            if j_z is None:
                print(f"    [高度对齐] 修正 {pad_z_err*1000:+.1f}mm 的 IK 无解，保持原高度")
                break
            for step in range(1, 21):
                s = step / 20.0
                j_step = [j_low[k] + (j_z[k] - j_low[k]) * s for k in range(6)]
                host.step_to_joints(robot, j_step, L_preshape)
            j_low = j_z
            if abs(pad_z_err) > 0.002:
                print(f"    [高度对齐] 垫中心 z 残差 {pad_z_err*1000:+.1f}mm 已闭环补回")

        # 下降结束：打印垫/工具对位诊断
        l_pad_dbg = np.array(p.getLinkState(robot.id, host.L_PAD_LINK, computeForwardKinematics=1)[0])
        r_pad_dbg = np.array(p.getLinkState(robot.id, host.R_PAD_LINK, computeForwardKinematics=1)[0])
        pad_mid_dbg = (l_pad_dbg + r_pad_dbg) / 2
        pad_gap_dbg = np.linalg.norm(r_pad_dbg - l_pad_dbg)
        pad_dir_dbg = r_pad_dbg - l_pad_dbg
        pad_angle_dbg = math.degrees(math.atan2(pad_dir_dbg[1], pad_dir_dbg[0]))
        # 真机没有工具 body id：用视觉抓取点作参考，而不是仿真真值
        if host.BACKEND.is_real:
            tp_dbg = np.array([gp.x, gp.y, gp.z])
            tc_disp = None
        else:
            tp_dbg = host.get_tool_center(tool_id, tool_type)
            tc_disp = np.linalg.norm(tp_dbg - tc_before_descent)
        xy_err = np.hypot(pad_mid_dbg[0] - tp_dbg[0], pad_mid_dbg[1] - tp_dbg[1])
        # 闭合方向(直线)与工具长轴(直线)的夹角：期望≈90°（垫沿工具宽边闭合）
        tool_yaw_deg = math.degrees(tool_yaw)
        _raw = abs(pad_angle_dbg - tool_yaw_deg) % 180
        line_angle = min(_raw, 180 - _raw)  # 两直线夹角 ∈ [0,90]
        perpendicular_err = abs(line_angle - 90)  # 越接近0越垂直
        l_aabb_dbg = p.getAABB(robot.id, host.L_PAD_LINK)
        r_aabb_dbg = p.getAABB(robot.id, host.R_PAD_LINK)
        pad_bottom_dbg = min(l_aabb_dbg[0][2], r_aabb_dbg[0][2])
        print(f"    [下降结束] 垫中心=({pad_mid_dbg[0]:.3f},{pad_mid_dbg[1]:.3f},"
              f"{pad_mid_dbg[2]:.3f})  "
              f"参考点=({tp_dbg[0]:.3f},{tp_dbg[1]:.3f},{tp_dbg[2]:.3f})")
        print(f"    [下降结束] 垫间距={pad_gap_dbg*1000:.1f}mm  对中误差={xy_err*1000:.1f}mm  "
              f"垫底z={pad_bottom_dbg:.4f} 离桌面={1000*(pad_bottom_dbg-table_height):.1f}mm  "
              f"参考z={tool_center_z:.3f}")
        if tc_disp is not None:
            print(f"    [下降结束] 工具被推动={1000*tc_disp:.2f}mm  "
                  f"({'✅ 未推动' if tc_disp < 0.002 else '⚠️ 有位移'})")
        print(f"    [下降结束] 闭合方向={pad_angle_dbg:.0f}° 工具长轴={tool_yaw_deg:.0f}°  "
              f"线夹角={line_angle:.0f}° 垂直偏差={perpendicular_err:.0f}°  "
              f"({'✅ 垂直' if perpendicular_err < 15 else '❌ 需修正'})")
        _trace_sample(host, robot, tool_id, tool_type, "preclose", 0, L_preshape)

        # 低位高度探测：下降到规划高度后立即停止，不闭合、不微调。
        # 配合 REAL_PAD_TABLE_CLEARANCE 从 10mm → 4mm → 1mm 逐级验证。
        if os.environ.get("GRASP_LOW_PROBE") == "1":
            _pb = host.get_gripper_pad_midpoint(robot)[2] - pad_half_h
            print(f"  [低位探测] 垫底 z={_pb:.4f}m 桌面 z={table_height:.4f}m "
                  f"余量={1000*(_pb-table_height):.1f}mm（停止，不闭合）")
            raise KeyboardInterrupt

        # 真机抓前一次判定：偏了就放弃并回正，绝不在抓取状态微调
        if is_real:
            if xy_err > REAL_PREGRASP_XY_TOL_M:
                raise RuntimeError(
                    f"抓前对中偏差 {xy_err*1000:.1f}mm > "
                    f"{REAL_PREGRASP_XY_TOL_M*1000:.0f}mm，放弃本次并回正")
            if perpendicular_err > REAL_PREGRASP_PERP_TOL_DEG:
                raise RuntimeError(
                    f"抓前姿态垂直偏差 {perpendicular_err:.0f}° > "
                    f"{REAL_PREGRASP_PERP_TOL_DEG:.0f}°，放弃本次并回正")
            print(f"    [抓前判定] 对中 {xy_err*1000:.1f}mm、垂直偏差 "
                  f"{perpendicular_err:.0f}° 在阈值内，进入闭合")

        # 下降终止判断：垫底不得低于"桌面+安全余量"。
        # 用运动学实测垫中心（getLinkState，与上方诊断同源）算垫底；
        # IK 残差会让实际落点低于目标数 mm，垫片一旦扎进桌面会被卡住、
        # 闭合退化成单点接触（seed17 打滑根因）。闭环抬升对齐消除残差。
        if not host.BACKEND.is_real:
            desc_floor_z = host.TABLE_HEIGHT + host.PAD_TABLE_CLEARANCE
            for _ in range(2):
                pad_mid_guard = host.get_gripper_pad_midpoint(robot)
                pad_bottom_guard = pad_mid_guard[2] - pad_half_h
                pen = desc_floor_z - pad_bottom_guard
                if pen <= 0.0005:
                    break
                ee_now = np.array(p.getLinkState(robot.id, robot.eef_id,
                                                 computeForwardKinematics=1)[0])
                j_up = host.ik_solve_simple(robot,
                                       [ee_now[0], ee_now[1], ee_now[2] + pen],
                                       grasp_orn)
                if j_up is None:
                    print("    [下降终止] 抬升 IK 无解，保持当前高度")
                    break
                host.move_to_joints(robot, j_up, L_preshape,
                               settle_steps=20, interp_steps=40)
                print(f"    [下降终止] 垫底低于安全高度 {pen*1000:.1f}mm → 抬升对齐")

        # 阶段3：闭合夹爪（手臂锁定，仅夹爪运动）
        print("  [阶段3] 闭合夹爪...")
        grip_final = L_final
        grip_mid = L_mid
        print(f"    开度规划: 内开口 下降={1000*(tool_w+0.020):.1f}mm "
              f"中间={1000*(tool_w+0.003):.1f}mm 最终={1000*tool_w*0.6:.1f}mm "
              f"(工具宽={1000*tool_w:.1f}mm)")
        j_hold = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]

        # 缓慢闭合（分两段：先到 grip_mid，再完全夹紧）
        backend = host._backend_for(robot)
        grip_limited = False
        stop_close = False
        grip_safe = max(L_preshape, robot.gripper_range[0])
        # 新一轮闭合流程：清零稳定计数，避免沿用上次残留
        if backend.is_real:
            host._reset_closure_stable(robot)
        for i in range(300):
            s = i / 300
            gv = L_preshape - (L_preshape - grip_mid) * s
            cmd = max(gv, robot.gripper_range[0])
            backend.hold_step(j_hold, cmd, force=3000, max_velocity=1.0)
            grip_limited = host.grip_safety_limited(robot, tool_id)
            if grip_limited:            # 超限：回退到最后一个未超限的开度
                break
            grip_safe = cmd
            if i % 5 == 0:
                _trace_sample(host, robot, tool_id, tool_type, "close", i, cmd)
            if host.force_target_reached(robot, tool_id, require_bilateral=True):   # 力控闭合达到目标
                stop_close = True
                break
            # 真机：每 5 tick 喂一次稳定判定累计（不用看返回值）
            if backend.is_real and i % 5 == 0:
                host.force_closure_real(robot)
            if i in (0, 100, 200, 299):
                lp = np.array(p.getLinkState(robot.id, host.L_PAD_LINK, computeForwardKinematics=1)[0])
                rp = np.array(p.getLinkState(robot.id, host.R_PAD_LINK, computeForwardKinematics=1)[0])
                gap = np.linalg.norm(rp - lp)
                mid = (lp + rp) / 2
                if host.BACKEND.is_real:
                    xy_e = np.hypot(mid[0] - gp.x, mid[1] - gp.y)
                else:
                    tp_c = host.get_tool_center(tool_id, tool_type)
                    xy_e = np.hypot(mid[0] - tp_c[0], mid[1] - tp_c[1])
                print(f"    闭合i={i} 目标开度={gv*1000:.0f}mm 实际垫距={gap*1000:.1f}mm  "
                      f"对中误差={xy_e*1000:.1f}mm 垫z={mid[2]:.3f}")

        # 完全夹紧
        print(f"    夹紧... 工具宽={tool_w*1000:.0f}mm 目标最终开度={grip_final*1000:.0f}mm")
        for i in range(400):
            if grip_limited or stop_close:
                break
            s = i / 400
            gv = grip_mid - (grip_mid - grip_final) * s
            cmd = max(gv, robot.gripper_range[0])
            backend.hold_step(j_hold, cmd, force=3000, max_velocity=1.0)
            grip_limited = host.grip_safety_limited(robot, tool_id)
            if grip_limited:            # 超限：回退到最后一个未超限的开度
                break
            grip_safe = cmd
            if i % 5 == 0:
                _trace_sample(host, robot, tool_id, tool_type, "clamp", i, cmd)
            if host.force_target_reached(robot, tool_id, require_bilateral=True):
                stop_close = True
                break
            if backend.is_real and i % 5 == 0:
                host.force_closure_real(robot)
            if i in (0, 200, 399):
                lp = np.array(p.getLinkState(robot.id, host.L_PAD_LINK, computeForwardKinematics=1)[0])
                rp = np.array(p.getLinkState(robot.id, host.R_PAD_LINK, computeForwardKinematics=1)[0])
                gap = np.linalg.norm(rp - lp)
                print(f"    夹紧i={i} 目标开度={gv*1000:.0f}mm 实际垫距={gap*1000:.1f}mm")

        # 保持最后安全开度；后续抬升也继续使用 grip_safe
        print(f"    保持... 安全开度={grip_safe*1000:.2f}mm")
        for i in range(200):
            backend.hold_step(j_hold, grip_safe, force=3000, max_velocity=1.0)
            if i % 10 == 0:
                _trace_sample(host, robot, tool_id, tool_type, "hold", i, grip_safe)
            # 保持阶段扭矩稳定，持续累计稳定时间
            if backend.is_real and i % 3 == 0:
                host.force_closure_real(robot)

        # 闭合结束诊断：左右垫坐标、间距、接触明细（指标1+指标2）
        l_pad_end = np.array(p.getLinkState(robot.id, host.L_PAD_LINK, computeForwardKinematics=1)[0])
        r_pad_end = np.array(p.getLinkState(robot.id, host.R_PAD_LINK, computeForwardKinematics=1)[0])
        pad_gap_end = np.linalg.norm(r_pad_end - l_pad_end)
        pad_mid_end = (l_pad_end + r_pad_end) / 2
        if host.BACKEND.is_real:
            xy_err_end = np.hypot(pad_mid_end[0] - gp.x, pad_mid_end[1] - gp.y)
        else:
            tool_pos_end = host.get_tool_center(tool_id, tool_type)
            xy_err_end = np.hypot(pad_mid_end[0] - tool_pos_end[0],
                                  pad_mid_end[1] - tool_pos_end[1])
        print(f"    [闭合结束] 左垫=({l_pad_end[0]:.3f},{l_pad_end[1]:.3f},{l_pad_end[2]:.3f})")
        print(f"    [闭合结束] 右垫=({r_pad_end[0]:.3f},{r_pad_end[1]:.3f},{r_pad_end[2]:.3f})")
        print(f"    [闭合结束] 垫距={pad_gap_end*1000:.2f}mm 工具宽={tool_w*1000:.0f}mm  "
              f"对中误差={xy_err_end*1000:.2f}mm  "
              f"过盈={1000*(tool_w-pad_gap_end):.2f}mm")
        if not host.BACKEND.is_real:
            # 诊断：闭合过程中器械是否被推走/被顶倾斜；垫相对器械轴心的横向偏差
            # 过大（>约半宽）时只会单侧接触，闭合后必然打滑
            _tc_end = host.get_tool_center(tool_id, tool_type)
            _moved = float(np.linalg.norm(_tc_end - tc_before_descent))
            _eul = p.getEulerFromQuaternion(
                p.getBasePositionAndOrientation(tool_id)[1])
            _ax = np.array([math.cos(tool_yaw), math.sin(tool_yaw)])
            _dxy = pad_mid_end[:2] - _tc_end[:2]
            _along = float(np.dot(_dxy, _ax))
            _cross = float(-_dxy[0] * _ax[1] + _dxy[1] * _ax[0])
            print(f"    [闭合诊断] 器械位移={_moved*1000:.1f}mm "
                  f"横滚/俯仰=({math.degrees(_eul[0]):.1f},"
                  f"{math.degrees(_eul[1]):.1f})° "
                  f"垫相对器械中心: 沿轴={_along*1000:+.1f}mm "
                  f"横向={_cross*1000:+.1f}mm")
        l_cnt, r_cnt, l_force, r_force = host.contact_report(robot, tool_id, "闭合结束")
        ft = host._force_sensor(robot).read(tool_id)
        if ft is not None:
            print(f"    [F/T] 合力={ft.force_mag:.2f}N "
                  f"(Fx={ft.fx:.2f} Fy={ft.fy:.2f} Fz={ft.fz:.2f}) "
                  f"合力矩={ft.torque_mag:.2f}N·m "
                  f"(Tx={ft.tx:.2f} Ty={ft.ty:.2f} Tz={ft.tz:.2f})")

        # 力闭合判定
        if host._backend_for(robot).is_real:
            force_closure = host.force_closure_real(robot)
            if not force_closure:
                print("    [力闭合] ❌ 真机判定未夹住（扭矩或开度不满足）")
        else:
            force_closure = (l_cnt > 0 and r_cnt > 0 and
                             l_force > host.FORCE_CLOSE_MIN and r_force > host.FORCE_CLOSE_MIN)
            if force_closure:
                print(f"    [力闭合] ✅ 两侧受力(左{l_force:.2f}N/右{r_force:.2f}N)，可做纯物理抓取")
            else:
                print(f"    [力闭合] ❌ 不满足(左{l_cnt}点/右{r_cnt}点)")
        if not force_closure:
            fallback_s = ("抬起阶段打滑会启用兜底约束" if host.ALLOW_CONSTRAINT
                          else "验收模式已禁用兜底约束，打滑即判失败")
            print(f"    {fallback_s}")
            # 换点重试：器械通常还在原位，张开后移到次优候选点再闭合
            if gp.alts:
                print(f"  [换点] 尝试 {len(gp.alts)} 个次优候选")
                ret, grip_safe = host.retry_alt_points(
                    robot, tool_id, tool_type, gp.alts,
                    grasp_orn, pad_offset, pre_close_pad_z,
                    pre_close_ee_z, L_preshape, L_mid, L_final, tool_w,
                    grasp_rp=(gp.roll, gp.pitch))
                if ret is not None:
                    l_cnt, r_cnt, l_force, r_force = ret
                    force_closure = True
                    print("  [换点] ✅ 次优候选力闭合成立")
                else:
                    print("  [换点] 次优候选仍未闭合，按原结果继续")

        # 记录抓取瞬间工具相对夹爪基座的位姿，供兜底约束使用
        # 真机没有工具 body id，也没有可用的 PyBullet 约束，跳过
        if tool_id is not None:
            rel_pos_grasp, rel_orn_grasp = host.GRIPPER.relative_pose(robot.id, tool_id)
        else:
            rel_pos_grasp = rel_orn_grasp = None

        # 阶段4：先纯物理抬起 5cm 做打滑检验（指标3），确认滑了才启用兜底约束
        print("  [阶段4] 抬起（先物理检验是否打滑）...")
        ee_cur = np.array(p.getLinkState(robot.id, robot.eef_id, computeForwardKinematics=1)[0])
        pad_cur = host.get_gripper_pad_midpoint(robot)
        pad_offset_lift = pad_cur - ee_cur
        # 竖直抬起：直接在当前位置正上方，不需读工具真值
        # 抬升不要求保持抓取朝向（器械已夹住），姿态容差放宽到 20°。
        # 远端器械在高处常超出工作空间（实测 x≈0.70 处 z≥0.30 即无解），
        # 因此按"原地抬升 → 降低高度 → 向基座回收"依次找可达目标，
        # 避免器械已夹紧却因一次 IK 失败而完全抬不起来。
        base_xy = np.array(p.getBasePositionAndOrientation(robot.id)[0][:2])

        def _lift_candidates(pad_now):
            """从给定垫中心位置生成抬升 EE 目标（垫中心→EE 是刚体偏移，全程不变）。

            依次：原地抬到目标高度 → 降低高度 → 向基座回收 0.10m。
            可重入：每次基于当前垫中心重算，供「抬不够就换下一个」回退使用。
            pad_now=pad_cur 时与原硬编码候选逐位一致，成功路径行为不变。
            """
            ee_x = float(pad_now[0]) - pad_offset_lift[0]
            ee_y = float(pad_now[1]) - pad_offset_lift[1]
            z_full = host.LIFT_HEIGHT - pad_offset_lift[2]
            lift_xy = np.array([ee_x, ee_y], dtype=float)
            toward = base_xy - lift_xy
            dist = float(np.linalg.norm(toward))
            toward = (toward / dist * min(0.10, dist)
                      if dist > 1e-6 else np.zeros(2))
            return [
                ("原地抬升", [ee_x, ee_y, z_full]),
                ("降低抬升高度", [ee_x, ee_y, min(z_full, float(pad_now[2]) + 0.20)]),
                ("向基座回收 0.10m", [ee_x + toward[0], ee_y + toward[1],
                                     min(z_full, float(pad_now[2]) + 0.28)]),
            ]

        # 首试目标（真机单段运动 + 仿真探针回退）：取第一个 IK 可行候选。
        lift_candidates = _lift_candidates(pad_cur)
        j_lift = None
        for k, (label, cand) in enumerate(lift_candidates):
            j_lift = host.ik_solve_simple(robot, cand, grasp_orn,
                                     orn_tol=math.radians(20.0))
            if j_lift is not None:
                if k:
                    print(f"  [抬起] 原地抬升不可达，改用「{label}」 "
                          f"目标=({cand[0]:.3f},{cand[1]:.3f},{cand[2]:.3f})")
                break
        if j_lift is None:
            # 真机兜底：允许转腕抬升。器械离基座较远时，"工具轴保持竖直"的
            # 抬升逆解会顶到 J5 限位（实测 70~73°/上限 75°），而人手搬运本来
            # 就是边抬边转腕，所以这里只约束位置、放宽容态容差。
            for k, (label, cand) in enumerate(lift_candidates):
                j_lift = host.ik_solve_simple(
                    robot, cand, grasp_orn, orn_tol=math.radians(180.0))
                if j_lift is not None:
                    print(f"  [抬起] 竖直姿态无解 → 改用允许转腕的抬升（人手搬运方式） "
                          f"目标=({cand[0]:.3f},{cand[1]:.3f},{cand[2]:.3f})")
                    break
        if j_lift is None:
            print("  [抬起] 所有抬升候选均 IK 无解，本次无法抬升，将按未抬起判定")

        # 执行层：真机必须走 backend（驱动层按 5°/s 插值），
        # 直接 setJointMotorControl2 只会动数字孪生，真实机械臂根本不抬。
        backend_now = host._backend_for(robot)
        is_real = backend_now.is_real

        # ---- 力控闭环（仿真逐步可控；真机待驱动支持逐拍夹爪力控制）----
        servo = None
        slip_detector = None
        ft_target = host._active_force_target()
        grip_cmd_max = grip_safe
        ft_target_max = (host.FORCE_TARGET_MAX_N if host.FORCE_TARGET_MAX_N > 0
                         else max(ft_target * 1.5, ft_target + 5.0))
        if ft_target > 0 and not is_real:
            servo = force_control.GripForceServo(ft_target, max_n=ft_target_max)
            slip_detector = force_control.SlipDetector(drift_tol=host.SLIP_DRIFT_TOL)
            print(f"    [力控] 抬升/保持阶段维持夹持力 {ft_target:g}N"
                  f"（上限 {ft_target_max:g}N）")

        # 打滑基准：真机没有器械位姿跟踪时无法测量，显式标记未验证
        tc0, orn0 = host.tool_pose(tool_id, tool_type, is_real)
        can_verify = tc0 is not None and orn0 is not None
        if can_verify:
            rel0 = tc0 - pad_cur
            z0 = float(tc0[2])
        else:
            rel0 = None
            z0 = None
            print("    [打滑检验] 当前后端无器械位姿反馈 → 无法验证打滑，本次按未验证处理")

        slipped = False
        tilt_deg = 0.0          # 全程抬升后的姿态变化（仅记录，不参与判定）
        peak_ang_speed = 0.0    # 抬升过程峰值角速度（rad/s，仅记录）
        if j_lift is not None:
            # ---- 检验段：抬 2cm（幅度小，滑了也能立刻兜住）----
            probe_pad_z = pad_cur[2] + 0.02
            probe_ee = [pad_cur[0] - pad_offset_lift[0], pad_cur[1] - pad_offset_lift[1],
                        probe_pad_z - pad_offset_lift[2]]
            j_probe = host.ik_solve_simple(robot, probe_ee, grasp_orn,
                                      orn_tol=math.radians(20.0))
            if j_probe is None:
                j_probe = j_lift
            if is_real:
                backend_now.move_joints(list(j_probe), grip_safe)
            else:
                start_j = [p.getJointState(robot.id, j)[0]
                           for j in robot.arm_controllable_joints]
                probe_steps = 150
                for i in range(probe_steps + 1):
                    if backend_now.is_stopped():
                        break
                    t = i / probe_steps
                    s = t * t * (3 - 2 * t)
                    cur_j = [start_j[j] + (j_probe[j] - start_j[j]) * s for j in range(6)]
                    host.grip_position_control(robot, grip_safe)
                    for j, jid in enumerate(robot.arm_controllable_joints):
                        p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, cur_j[j],
                                                force=3000, maxVelocity=1.5)
                    p.stepSimulation()
                    host.safety_gate(robot)
                    host._ft_safety_gate(robot, tool_id)
                    if servo is not None and i % 10 == 0:
                        grip_safe = servo.update(
                            host._force_sensor(robot).grip_force(tool_id),
                            grip_safe, robot.gripper_range[0], grip_cmd_max)
                    time.sleep(1 / 240.)

            # ---- 打滑判定 ----
            if backend_now.is_stopped():
                print("    [打滑检验] 用户已停止 → 跳过检验")
            elif can_verify:
                pad_now_lift = host.get_gripper_pad_midpoint(robot)
                tc_now_lift, orn_now = host.tool_pose(tool_id, tool_type, is_real)
                drift = np.linalg.norm((tc_now_lift - pad_now_lift) - rel0)
                # 打滑应看"器械相对夹爪"的姿态变化：世界系绝对姿态会把
                # 夹爪自身转腕也算成打滑（器械随夹爪一起转并不是打滑）
                rel_now = (host.GRIPPER.relative_pose(robot.id, tool_id)
                           if tool_id is not None else None)
                if rel_orn_grasp is not None and rel_now is not None:
                    dangle = host.quat_angle_deg(rel_orn_grasp, rel_now[1])
                else:
                    dangle = host.quat_angle_deg(orn0, orn_now)
                rise = tc_now_lift[2] - z0
                slipped = (drift > host.SLIP_DRIFT_TOL) or (dangle > host.SLIP_ANGLE_TOL_DEG) \
                          or (rise < host.SLIP_MIN_RISE)
                print(f"    [打滑检验] 相对漂移={drift*1000:.2f}mm "
                      f"姿态变化={dangle:.1f}° 抬升={rise*1000:.1f}mm")
            else:
                print("    [打滑检验] 跳过（无器械位姿反馈）")
            # 器械可能在 2cm 探针中从单侧预接触坐稳为双侧夹持。只有探针
            # 无滑移且此时双侧力均超过闭合阈值才更新旧快照；验收标准不放松。
            if (not force_closure and not slipped and not is_real and can_verify
                    and _has_bilateral_contact(
                        backend_now, tool_id, host.FORCE_CLOSE_MIN)):
                force_closure = True
                print("    [力闭合] ✅ 2cm 无滑移探针后双侧受力，更新闭合状态")
            if slipped:
                if host.ALLOW_CONSTRAINT and tool_id is not None:
                    print("    ⚠️ 判定打滑 → 启用兜底约束（仿真中替代力控闭环，属合理技术手段）")
                    st.grasp_constraint = host.GRIPPER.make_grasp_constraint(
                        robot.id, tool_id, rel_pos_grasp, rel_orn_grasp,
                        max_force=1000)
                    print(f"    ✅ 兜底约束已建立 rel_pos=({rel_pos_grasp[0]:.3f},"
                          f"{rel_pos_grasp[1]:.3f},{rel_pos_grasp[2]:.3f})")
                else:
                    print("    ❌ 判定打滑，且验收模式禁用兜底约束 → 本次按物理抓取失败计")
            elif can_verify:
                print("    ✅ 无打滑，纯物理抓取成立（未使用任何约束）")

            # ---- 继续抬到目标高度 ----
            if is_real:
                # 真机走驱动插值到目标；远端可达性由上层候选选择兜底。
                backend_now.move_joints(list(j_lift), grip_safe)
            else:
                # 仿真：依次尝试抬升候选，每个执行后实测净抬升；不足 10cm
                # 就换下一个（向基座回收）。远端边界上 IK 有解但控制器可能
                # 中途停住，只看 IK 会把"夹住了却没抬够"误判成失败。
                MIN_NET_LIFT = 0.10
                pad_now = host.get_gripper_pad_midpoint(robot)
                for label, cand in _lift_candidates(pad_now):
                    jc = host.ik_solve_simple(robot, cand, grasp_orn,
                                         orn_tol=math.radians(20.0))
                    if jc is None:
                        print(f"  [抬起] 「{label}」 IK 无解，跳过")
                        continue
                    if label != "原地抬升":
                        print(f"  [抬起] 上一候选净抬升不足，改用「{label}」 "
                              f"目标=({cand[0]:.3f},{cand[1]:.3f},{cand[2]:.3f})")
                    start_j = [p.getJointState(robot.id, j)[0]
                               for j in robot.arm_controllable_joints]
                    for i in range(350):
                        if backend_now.is_stopped():
                            break
                        t = i / 300
                        s = min(1.0, t) * t * (3 - 2 * min(1.0, t))
                        if i < 300:
                            cur_j = [start_j[j] + (jc[j] - start_j[j]) * s
                                     for j in range(6)]
                        else:
                            cur_j = jc
                        host.grip_position_control(robot, grip_safe)
                        for j, jid in enumerate(robot.arm_controllable_joints):
                            p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL,
                                                    cur_j[j], force=3000, maxVelocity=2.0)
                        p.stepSimulation()
                        host.safety_gate(robot)
                        host._ft_safety_gate(robot, tool_id)
                        time.sleep(1 / 240.)
                        if i % 10 == 0:
                            _trace_sample(host, robot, tool_id, tool_type, "lift", i, grip_safe)
                            if servo is not None:
                                f_now = host._force_sensor(robot).grip_force(tool_id)
                                grip_safe = servo.update(
                                    f_now, grip_safe,
                                    robot.gripper_range[0], grip_cmd_max)
                                if can_verify and slip_detector is not None:
                                    tc_n = host.get_tool_center(tool_id, tool_type)
                                    pad_n = host.get_gripper_pad_midpoint(robot)
                                    drift_n = float(np.linalg.norm(
                                        (tc_n - pad_n) - rel0))
                                    if slip_detector.update(drift=drift_n,
                                                            grip_force=f_now):
                                        if ft_target < ft_target_max:
                                            ft_target = min(ft_target_max,
                                                            ft_target * 1.5)
                                            servo.target_n = ft_target
                                            slip_detector.reset()
                                            print(f"    [力控] 检测到滑移 → "
                                                  f"夹持力目标上调至 {ft_target:g}N")
                                        else:
                                            slipped = True
                                            print("    [力控] 滑移持续且已达夹持力"
                                                  "上限 → 本次按打滑处理")
                                            break
                            wv = p.getBaseVelocity(tool_id)[1]
                            peak_ang_speed = max(peak_ang_speed,
                                                 math.sqrt(wv[0] ** 2 + wv[1] ** 2 + wv[2] ** 2))
                        if i % 100 == 0:
                            tp = host.get_tool_center(tool_id, tool_type)
                            print(f"    抬起中... 工具中心z={tp[2]:.3f}")
                    if slipped:
                        print("  [抬起] 滑移未止住，停止继续抬升")
                        break
                    z_after = float(host.get_tool_center(tool_id, tool_type)[2])
                    rise = (z_after - z0) if z0 is not None else 0.0
                    if rise >= MIN_NET_LIFT:
                        print(f"  [抬起] 「{label}」 净抬升={rise*1000:.0f}mm "
                              f"≥100mm，满足")
                        j_lift = jc
                        break
                    print(f"  [抬起] 「{label}」 净抬升仅 {rise*1000:.0f}mm "
                          f"<100mm，继续尝试下一候选")
                    pad_now = host.get_gripper_pad_midpoint(robot)
                else:
                    print("  [抬起] 所有抬升候选均 IK 无解或抬升不足，本次无法抬升")

            if can_verify:
                _, orn_lift = host.tool_pose(tool_id, tool_type, is_real)
                tilt_deg = host.quat_angle_deg(orn0, orn_lift)

        # 验证：保持住，看器械是否跟着走
        if is_real:
            hold_j = [p.getJointState(robot.id, j)[0]
                      for j in robot.arm_controllable_joints]
            backend_now.move_joints(list(hold_j), grip_safe)
        else:
            for _ in range(60):
                if backend_now.is_stopped():
                    break
                p.stepSimulation()
                host.safety_gate(robot)
                host._ft_safety_gate(robot, tool_id)
                time.sleep(1 / 240.)
        final_pos, _ = host.tool_pose(tool_id, tool_type, is_real)
        pad_final = host.get_gripper_pad_midpoint(robot)
        if final_pos is not None and rel0 is not None:
            final_drift = float(np.linalg.norm((final_pos - pad_final) - rel0))
        else:
            final_drift = 0.0
        final_slipped = slipped or final_drift > host.SLIP_DRIFT_TOL
        l_cnt2, r_cnt2, l_force2, r_force2 = host.contact_report(robot, tool_id, "抬起后")
        # 抬起判定用"相对初始高度的净抬升"，而非绝对 LIFT_HEIGHT：
        # 抬升目标可能因可达性回退而降低/回收，只要器械被真正抬离桌面
        # （净抬升 ≥10cm）就算抬起；绝对判据会把这类成功误判成未抬起。
        if final_pos is None:
            lifted = False
        elif z0 is not None:
            lifted = (final_pos[2] - z0) >= 0.10
        else:
            lifted = final_pos[2] > host.LIFT_HEIGHT - 0.05
        if final_pos is None:
            pos_desc = "未知（无器械位姿反馈）"
            print("    [验收] 当前后端给不出器械位姿 → 无法确认是否抬起，按未验证失败计")
        else:
            pos_desc = f"{final_pos[2]:.3f}"
        used_constraint = st.grasp_constraint is not None
        mode = "兜底约束" if used_constraint else "纯物理抓取"
        # 五态验收：纯物理成功必须力闭合，且探测和最终保持均无滑移。
        tag, outcome = host._classify_grasp_result(
            lifted, used_constraint, force_closure, final_slipped,
            verified=can_verify and final_pos is not None)
        success = tag in ("PURE_PHYSICAL", "CONSTRAINT_RESCUE")
        if success:
            print(f"  ✅ 抓取成功！工具中心 z={pos_desc}  方式={mode}")
            ui.dialog.set_status(f"✅ {outcome}！{tool_spec['name_cn']}（{mode}）")
            ui.update_status_text(f"✅ {outcome}: {tool_spec['name_cn']}", [0, 0.7, 0])
            host.PERCEIVED.pop(tool_type, None)   # 该工具已离开桌面
            st.grasped_tools.add(tool_type)
        else:
            if backend_now.is_stopped():
                print(f"  [停止] 用户中止本次抓取，工具中心 z={pos_desc}")
                ui.dialog.set_status("已停止")
                ui.update_status_text(f"已停止: {tool_spec['name_cn']}", [0.8, 0.5, 0])
            elif not (can_verify and final_pos is not None):
                # 真机没有器械位姿反馈：不能确认是否抬起，也不能算失败
                print(f"  ⚠️ 抓取未验证（无器械位姿反馈，无法确认是否抬起）"
                      f"，工具中心 z={pos_desc}")
                ui.dialog.set_status("⚠️ 未验证（缺器械位姿反馈）")
                ui.update_status_text(f"未验证: {tool_spec['name_cn']}", [0.8, 0.5, 0])
                # 未验证不是失败样本，不回流到 online_learn 的失败集
            else:
                print(f"  ❌ 抓取失败，工具中心 z={pos_desc}  方式={mode}")
                ui.dialog.set_status("❌ 抓取失败")
                ui.update_status_text(f"❌ 失败: {tool_spec['name_cn']}", [0.8, 0, 0])
                host._record_failure(gp, tool_type, "打滑" if final_slipped else "未抬起")
        # ---- 真机放置（可选）：按示教放置点把器械搬过去并松开 ----
        # 触发条件是"确实夹住了"（力闭合且不打滑），不依赖器械位姿跟踪：
        # 真机没有器械本体反馈，视觉跟踪在偏暗画面下也会失败。
        _do_place = False
        _place_env = os.environ.get("REAL_PLACE_POINTS_JSON", "").strip()
        # 真机夹爪扭矩噪声约 ±0.2N·m，单点扭矩阈值会时有时无；再用"开度被
        # 器械挡住"作为夹住的旁证：实测开度明显大于目标闭合开度说明夹到了东西。
        _fb_now = (backend_now.grip_feedback() or {}) if host.BACKEND.is_real else {}
        _open_now = _fb_now.get("opening_mm")
        _held_by_open = (_open_now is not None
                         and _open_now > tool_w * 0.6 * 1000.0 + 3.0)
        if _held_by_open and not force_closure:
            print(f"  [夹持] 开度={_open_now:.1f}mm 大于目标闭合开度 "
                  f"{tool_w * 0.6 * 1000:.1f}mm，判定器械挡住夹爪（按夹住处理）")
        if (host.BACKEND.is_real and _place_env
                and (force_closure or _held_by_open) and not final_slipped):
            try:
                with open(_place_env, encoding="utf-8") as _f:
                    _places = json.load(_f)
                _pt = _places.get(tool_type)
            except Exception as _e:
                _pt = None
                print(f"  [放置] 读取放置点失败: {_e}")
            if _pt:
                _px, _py, _pz = (float(v) for v in _pt)
                _open_cmd = host.opening_to_grip_len(0.05)
                _seed = list(backend_now.joint_states())
                print(f"  [放置] 目标 ({_px:.3f},{_py:.3f},{_pz:.3f})")
                _ok = True
                for _dz in (0.12, 0.06, 0.0):
                    _j = host.ik_solve_simple(
                        robot, [_px, _py, _pz + _dz], grasp_orn, seed=_seed)
                    if _j is None and hasattr(robot, "flip_orn"):
                        _j = host.ik_solve_simple(
                            robot, [_px, _py, _pz + _dz],
                            robot.flip_orn(grasp_orn), seed=_seed)
                    if _j is None:
                        print(f"  [放置] z+{_dz:.2f} 无 IK 解，放弃放置、保持夹持")
                        _ok = False
                        break
                    backend_now.move_joints(list(_j), grip_safe)
                    _seed = list(_j)
                    if backend_now.is_stopped():
                        _ok = False
                        break
                if _ok:
                    _do_place = True
                    backend_now.move_joints(list(_seed), _open_cmd)
                    time.sleep(1.2)
                    _jr = host.ik_solve_simple(
                        robot, [_px, _py, _pz + 0.10], grasp_orn, seed=_seed)
                    if _jr is not None:
                        backend_now.move_joints(list(_jr), _open_cmd)
                    print(f"  [放置] 已放下 {tool_spec['name_cn']} 并张开夹爪")

        if backend_now.is_stopped():
            contract.aborted()
        else:
            contract.acceptance(tag, outcome, force_closure, final_slipped,
                                used_constraint)
        print(f"  [汇总] 力闭合={force_closure} 打滑={final_slipped} 最终滑移={final_drift*1000:.2f}mm "
              f"抬起后接触=左{l_cnt2}/右{r_cnt2} "
              f"法向力=左{l_force2:.2f}N/右{r_force2:.2f}N "
              f"抬升倾角={tilt_deg:.1f}° 峰值角速度={math.degrees(peak_ang_speed):.1f}°/s")

        # ---- 仿真放置验收（SIM_PLACE=1）：抓取成功后搬到放置区并判定 ----
        if (not is_real) and success and os.environ.get("SIM_PLACE") == "1":
            _sim_place(host, robot, st, tool_id, tool_type, grip_safe)

        # 真机：失败/中止后软停夹爪，避免持续高扭矩空夹或夹着器械。
        # 成功时不能软停——effort 归零会让已夹住的器械松脱。
        if not success and not _do_place:
            host._release_gripper(robot)
        host._record_stop(success, tag)
        st.grasp_triggered = False
        print("=" * 60 + "\n")

        # 掉回桌面后重新感知再抓：器械位姿已变，必须重拍重算，
        # 不能复用本次参数（内部换点重试只覆盖闭合失败）
        if st.auto_mode and not success and st.auto_retries < st.auto_retry_max:
            st.auto_retries += 1
            print(f"  [重抓] 本次验收未成功，重新感知后再抓（第 {st.auto_retries} 次）")
            st.auto_fired = False
            st.target_tool_type = tool_type
            return "continue"

        # 自动测试模式：抓取完成后退出
        if st.auto_mode:
            raise KeyboardInterrupt
