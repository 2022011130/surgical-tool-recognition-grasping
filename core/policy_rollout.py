# -*- coding: utf-8 -*-
"""学习策略闭环 rollout（POLICY_SOURCE=bc + POLICY_ROLLOUT=1）。

从 `demo_grasp._run_policy_rollout` 机械迁移而来，行为与 stdout 输出格式不变
（`eval_policy.py` 按 `[策略验收]` 正则解析，任何 print 改动都算破坏契约）。

宿主模块的模块级常量 / helper / 运行期状态（PERCEIVED、TOOL_SPECS、各环境开关与
运动原语）通过 `host` 在调用时读取，不做 import 期值绑定。
"""
import math
import os

import numpy as np
import pybullet as p

from core import contract
from core import grasp_language


def run(host, robot, tools, init_pose):
    """POLICY_SOURCE=bc + POLICY_ROLLOUT=1：学习策略闭环执行一次抓取。

    观测里带目标抓取点（由现有感知/抓取点模块给出），策略只负责生成运动动作，
    用于和规则原语做同场景对比。
    """
    from core import policy as policy_mod
    pol = policy_mod.make_policy()
    if not pol.available():
        print(f"  [策略] 不可用（POLICY_SOURCE={os.environ.get('POLICY_SOURCE')!r} "
              f"POLICY_PATH={os.environ.get('POLICY_PATH')!r}）")
        return {"ok": False, "reason": "policy_unavailable"}
    target = os.environ.get("TARGET_TOOL", "scalpel")
    if target not in tools or target not in host.PERCEIVED:
        cands = [t for t in host.PERCEIVED if t in tools]
        if not cands:
            print("  [策略] 视觉未识别到可抓器械")
            return {"ok": False, "reason": "no_target"}
        target = cands[0]
    tool_id = tools[target]
    host._set_current_grasp_tool(target)   # 闭合力控读取当前器械与抓取源配置
    # T3 守卫按器械白名单门控；默认覆盖三类 BC 器械，可用环境变量做对照。
    _t3_guard = host.POLICY_STALL_GUARD_ON and target in host.POLICY_STALL_GUARD_BC_TOOLS
    cond = grasp_language.parse(os.environ.get("GRASP_CONDITION", ""))
    try:
        gp = host.predict_grasp_params(tool_id, target, source=host.GRASP_SOURCE,
                                  perceived=host.PERCEIVED, conditioning=cond)
    except RuntimeError as err:
        print(f"  [策略] 抓取点不可用：{err}")
        return {"ok": False, "reason": "no_grasp_point"}
    target_pos = np.array([gp.x, gp.y, gp.z], float)
    target_yaw = float(gp.yaw)
    # T2：仿真下把指令抓取点沿工具长轴拉回器械中线，修正感知截断导致的目标偏移，
    # 使策略观测回到示教分布内（forceps BC seed1/13/14：偏目标 → 策略停滞不下降）。
    # 真机无真值，由 T1 感知补正承担；偏差过大时同样跳过，避免拽坏有效抓取点。
    # 仅对 ALONG_AXIS_GUARD_BC_TOOLS（forceps/scalpel）生效：hemostat 中心落环/枢轴，
    # 拉回反而失稳（见常量注释），故排除。
    if host.ALONG_AXIS_GUARD_ON and tool_id is not None and target in host.ALONG_AXIS_GUARD_BC_TOOLS:
        _cxy, _along = host._along_axis_correct_xy(
            tool_id, target, target_pos[:2], target_yaw,
            deadband=host.ALONG_AXIS_GUARD_MM_BC)
        if host.ALONG_AXIS_GUARD_MM_BC < abs(_along) <= host.ALONG_AXIS_GUARD_MAX:
            if (host.BC_REACTIVE_T2 and target in host.BC_FORCEPS_FIX_TOOLS
                    and abs(_along) <= host.ALONG_AXIS_GUARD_MM):
                # 小幅偏差先保留网络抓取点，停滞时再校正；超过规则死区的
                # 偏差与专家一致预先校正，避免在明显错误的位置直接闭合。
                _t2_xy = (float(_cxy[0]), float(_cxy[1]))
            else:
                target_pos[0], target_pos[1] = float(_cxy[0]), float(_cxy[1])
                print(f"  [策略] 目标沿轴补正 {_along*1000:+.1f}mm → 拉回器械中线", flush=True)
    target_width = float(gp.width)
    lang = (cond.to_vector() if cond is not None
            else np.zeros(grasp_language.COND_DIM, np.float32))
    text = cond.text if cond is not None else ""
    print(f"  [策略] BC 闭环，目标={host.TOOL_SPECS[target]['name_cn']} "
          f"抓取点=({target_pos[0]:.3f},{target_pos[1]:.3f},{target_pos[2]:.3f})")

    host.move_arm_to_pose(robot, init_pose, settle_steps=60)
    # DAgger 数据采集：POLICY_ROLLOUT 下也允许录制策略访问过的状态（默认关闭）。
    # 必须在取 backend 之前启动，这样 backend 指向录制代理。
    if os.environ.get("DEMO_RECORD") == "1":
        host._record_start(robot, target,
                      target=[float(gp.x), float(gp.y), float(gp.z),
                              float(gp.yaw), float(gp.width)])
    backend = host._backend_for(robot)
    backend.set_gripper(robot.gripper_range[1], reset=True)

    max_steps = int(os.environ.get("POLICY_ROLLOUT_STEPS", "1800"))
    log_every = max(1, int(os.environ.get("POLICY_LOG_EVERY", "200")))
    tol = float(os.environ.get("POLICY_DQ_SNAP", "0.02"))
    move_dq = float(os.environ.get("POLICY_MOVE_DQ", "0.30"))
    move_interp = int(os.environ.get("POLICY_MOVE_INTERP", "30"))
    move_settle = int(os.environ.get("POLICY_MOVE_SETTLE", "5"))
    max_dq = float(os.environ.get("POLICY_MAX_DQ", "0"))   # >0 时启用单步限幅
    # >0 时：EE 离抓取点还远就强制保持张开，避免策略过早闭合（到不了位就夹空）
    grip_gate = float(os.environ.get("POLICY_GRIP_GATE", "0"))
    is_task = bool(getattr(pol, "action_space", "absolute") == "task")
    # 混合方案：规则负责接近，策略只学抓取相位（绝对路点 + 夹爪二分类）
    is_grasp = bool(getattr(pol, "action_space", "absolute") == "grasp")
    # 任务空间单步位移上限（米），防止策略外推时猛甩末端；0=不限幅。
    # 训练时记录了 dpos 的 95 分位，则默认取其 1.5 倍，避免重采样后的
    # 厘米级动作被旧的 5mm 上限截断。
    _scale = float(getattr(pol, "task_dpos_scale", 0.0) or 0.0)
    _dpos_default = max(0.005, _scale * 1.5) if _scale > 0 else 0.005
    task_dpos_max = float(os.environ.get("POLICY_TASK_DPOS_MAX", str(_dpos_default)))
    # 1=保持当前末端朝向只动位置（IK 更稳）；0=按预测 dyaw 旋转末端
    task_fix_orient = os.environ.get("POLICY_TASK_FIX_ORIENT", "1") != "0"
    z0 = float(host.get_tool_center(tool_id, target)[2])
    best_z = z0
    lifted = False
    force_closure = False
    lift = 0.0
    last_grip = float(robot.gripper_range[1])
    qtar = None
    chunk = None
    chunk_i = 0
    last_vec = np.zeros(policy_mod.ACTION_DIM, np.float32)
    horizon = max(1, int(getattr(pol, "horizon", 1)))
    # 任务空间：位控单 tick 速度有限，若每 tick 重规划会让 EE 卡在分布外的
    # "起步区"，模型随即输出 ~0 位移（自激停滞）。改为预测一次、保持执行
    # task_spa 个 tick，让位控真正到位，状态才留在示教流形上。
    # 若权重记录了训练时的动作跨度（action_stride），默认用同一跨度保持执行。
    _stride = getattr(pol, "action_stride", None)
    _spa_default = max(1, int(_stride)) if _stride else 8
    task_spa = max(1, int(os.environ.get("POLICY_TASK_STEPS_PER_ACTION",
                                         str(_spa_default))))
    task_target_eul = None
    task_base_ee = np.zeros(3, np.float64)
    task_dpos = np.zeros(3, np.float64)
    task_hold_grip = 0.0
    task_hold = 0
    ik_fail = 0
    # ---- 混合方案状态 ----
    grasp_orn = None
    L_preshape = L_mid = L_final = 0.0
    close_ramp = None
    close_i = 0
    # ---- Fix2 抓空重试状态：闭合后零接触 → 改回网络抓取点重降重闭，仅一次 ----
    _retry_avail = True
    _retry_lift_n = 0
    _retry_lift_q = None
    # ---- Fix1 力控停止状态：达到目标力后保持该开度（防抬升分支重置为 L_final 过夹）----
    _force_hold_grip = None
    _force_consec = 0
    # ---- Fix1 确定性抬升状态：力控停止后绕开策略冻结，垂直抬升送过验收 ----
    _force_lift = False
    _force_lift_n = 0
    _force_lift_pad0 = None
    _force_lift_ee_off = None
    # ---- Fix3 延迟 T2：预先算出的拉回目标点，停滞时才应用 ----
    _t2_xy = None
    close_done = False
    j_hold = np.zeros(policy_mod.ARM_DIM, np.float64)
    close_prob = 0.0
    grasp_pose = np.zeros(3, np.float64)
    close_thresh = float(os.environ.get("POLICY_GRASP_CLOSE_P", "0.85"))
    # T3 守卫计数：停滞-远端 连续步数 / 到位后未闭合 的连续步数 / 兜底下降标志
    _stall_steps = 0
    _near_steps = 0
    _descending = False
    _pose_scale = float(getattr(pol, "pose_p95", 0.0) or 0.0)
    _pose_default = max(0.02, _pose_scale * 1.5) if _pose_scale > 0 else 0.03
    grasp_dpos_max = float(os.environ.get("POLICY_GRASP_DPOS_MAX", str(_pose_default)))
    # 绝对路点间距只有几毫米，必须用比规则默认 10mm 更严的 IK 残差，
    # 否则 IK 会把"当前关节"当成合格解 → 策略算出了路点却原地不动。
    grasp_ik_tol = float(os.environ.get("POLICY_GRASP_IK_TOL", "0.002"))
    # 姿态容差必须收紧：规则默认 5° 会让 IK 落在不同腕部解上，夹爪垫中心
    # 相对 EE 的偏移可差 8~13mm，策略按示教绝对路点下降到"正确 EE"时
    # 垫片其实还在器械上方。示教实测姿态与 grasp_orn 只差 0.0~0.3°。
    grasp_orn_tol = math.radians(float(os.environ.get("POLICY_GRASP_ORN_TOL_DEG", "1.0")))
    # 抬升必须平滑插值：示教每帧只升 0.5mm，策略一拍 1 个 10 帧路点≈5.5mm，
    # 直接 snap 等于每拍瞬移 5.5mm，器械在夹爪里会被"甩"滑（实测抬升 9mm 即掉）。
    grasp_lift_interp = int(os.environ.get("POLICY_GRASP_LIFT_INTERP", "20"))
    # 下降终点微调：示教闭合点到垫中心还有几毫米偏差，策略的静止锚点又会
    # 把终点往上拉 ~5mm；这里下压一点，让二分类的判定区（p≈0.7）在收敛前
    # 就能到达，从而在垫中心与器械同高附近闭合（与规则阶段2一致）。
    grasp_ee_dz = float(os.environ.get("POLICY_GRASP_EE_DZ", "0.0"))

    if is_grasp:
        # ---- 规则负责接近：IK 到抓取点正上方 + 预张开（与专家阶段1/预张开一致）----
        print("  [策略] 混合模式：规则接近 → 策略接管抓取相位")
        grasp_orn = (robot.grasp_orn(gp.roll, gp.pitch, gp.yaw)
                     if hasattr(robot, "grasp_orn") else [gp.roll, gp.pitch, gp.yaw])
        j_app = host.ik_solve_simple(robot, [gp.x, gp.y, host.APPROACH_HEIGHT], grasp_orn)
        if j_app is None and hasattr(robot, "flip_orn"):
            orn_flip = robot.flip_orn(grasp_orn)
            j_app = host.ik_solve_simple(robot, [gp.x, gp.y, host.APPROACH_HEIGHT], orn_flip)
            if j_app is not None:
                grasp_orn = orn_flip
                print("  [策略] 接近 IK 翻转 180° 后成功")
        if j_app is None:
            print("  [策略] 规则接近 IK 无解，终止 rollout")
            host._record_stop(success=False, tag="grasp_approach_ik_fail")
            return {"ok": False, "reason": "approach_ik"}
        host.move_to_joints(robot, j_app, robot.gripper_range[1],
                       settle_steps=40, interp_steps=60)
        L_preshape = host.opening_to_grip_len(target_width + 0.020)
        L_mid = host.opening_to_grip_len(target_width + 0.003)
        L_final = host.opening_to_grip_len(max(0.002, target_width * 0.6
                                          * max(host.CLOSE_SCALE, 1.0)))
        # 规则链可能按器械关闭力控；高置信度 BC 闭合仍需与示教一致地
        # 建立夹持力，此时沿用通用目标，而不是退化成盲闭到最小开度。
        bc_force_target = host._active_force_target() or host.FORCE_TARGET_N
        for _ in range(20):
            host.reset_gripper_joints(robot, L_preshape)
            if not backend.is_real:
                p.stepSimulation()
        last_grip = float(L_preshape)
        print(f"  [策略] 接近完成，预张开={L_preshape*1000:.1f}mm，"
              f"最终开度={L_final*1000:.1f}mm，策略接管")

    for i in range(max_steps):
        if backend.is_stopped():
            print("  [策略] 收到停止请求")
            break
        obs = policy_mod.Observation.from_backend(
            backend, gripper=last_grip, lang_vec=lang,
            target_pos=target_pos, target_yaw=target_yaw,
            target_width=target_width, prev_action=last_vec, text=text)
        # 动作块：每 H 步重新规划一次，块内开环执行（ACT/Diffusion Policy 常用方式）
        if is_task:
            if task_hold <= 0:
                # 重新规划：取一个新的任务空间动作，固定目标 EE 位姿保持 task_spa 个 tick
                if chunk is None or chunk_i >= len(chunk):
                    chunk = pol.predict_chunk(obs, 1)
                    chunk_i = 0
                action = chunk[chunk_i]
                chunk_i += 1
                task = np.asarray(action.info.get("task"), np.float32).reshape(-1)
                dpos = task[:3].astype(float)
                dyaw = float(task[3]) if task.size >= 4 else 0.0
                if task_dpos_max > 0:
                    nrm = float(np.linalg.norm(dpos))
                    if nrm > task_dpos_max:
                        dpos = dpos * (task_dpos_max / nrm)
                task_base_ee = np.asarray(obs.ee_pos, np.float64).copy()
                task_dpos = np.asarray(dpos, np.float64)
                ce = list(p.getEulerFromQuaternion(obs.ee_quat))
                if not task_fix_orient:
                    ce[2] = ce[2] + dyaw
                task_target_eul = ce
                task_hold_grip = float(action.gripper)
                task_hold = task_spa
                if os.environ.get("POLICY_DEBUG") and i % max(1, int(os.environ.get("POLICY_DEBUG_EVERY", "100"))) == 0:
                    print(f"    [task-dbg] step={i} dpos(mm)={np.round(dpos*1000,3)} "
                          f"hold={task_spa} ee={np.round(obs.ee_pos,4)} quat={np.round(obs.ee_quat,4)} "
                          f"q={np.round(obs.q,3)} grip={last_grip:.3f} "
                          f"tgt={np.round(target_pos,3)} yaw={math.degrees(target_yaw):.0f} "
                          f"w={target_width:.4f}")
            # IK 兜底：整步不可达时逐级缩小位移，避免一次无解就整段停滞
            solved = None
            for _scale in (1.0, 0.5, 0.25):
                _tgt = task_base_ee + task_dpos * _scale
                solved = host.ik_solve_simple(
                    robot, [float(_tgt[0]), float(_tgt[1]), float(_tgt[2])],
                    task_target_eul)
                if solved is not None:
                    break
            if solved is None:
                ik_fail += 1
                qtar = np.asarray(obs.q, np.float32)
                if ik_fail >= 20:
                    print("  [策略] IK 连续失败，终止 rollout")
                    break
            else:
                ik_fail = 0
                qtar = np.asarray(solved, np.float32)
            grip = float(np.clip(task_hold_grip, 0.0, robot.gripper_range[1]))
            task_hold -= 1
        elif is_grasp:
            if _force_lift and _force_lift_n > 0:
                # Fix1：力控停止后策略观测的 gripper≠L_final（示教分布），策略会
                # 冻结不抬升（|dq|=0、z 不动，见 logs/forceps_s1_v2.log）。走确定
                # 性闭环垂直抬升：XY 锁定在初始垫中心（手柄上方），z 线性抬
                # BC_FORCE_LIFT_M，把工具送过验收 100mm 阈值后由现有保持 30 步验收
                # 接管。开度保持双侧接触达到目标力时的 _force_hold_grip。
                grip = (float(np.clip(_force_hold_grip, 0.0, robot.gripper_range[1]))
                        if _force_hold_grip is not None else
                        float(np.clip(L_final, 0.0, robot.gripper_range[1])))
                _pad = np.asarray(host.get_gripper_pad_midpoint(robot), float)
                if _force_lift_pad0 is None:
                    _force_lift_pad0 = _pad.copy()
                    _force_lift_ee_off = _pad - np.asarray(obs.ee_pos, float)
                _prog = 1.0 - float(_force_lift_n) / float(host.BC_FORCE_LIFT_STEPS)
                _tgt_pad_z = float(_force_lift_pad0[2]) + _prog * host.BC_FORCE_LIFT_M
                _tgt_ee = [float(_force_lift_pad0[0] - _force_lift_ee_off[0]),
                           float(_force_lift_pad0[1] - _force_lift_ee_off[1]),
                           float(_tgt_pad_z - _force_lift_ee_off[2])]
                _solved = host.ik_solve_simple(
                    robot, _tgt_ee, grasp_orn, orn_tol=math.radians(20.0))
                if _solved is not None:
                    qtar = np.asarray(_solved, np.float32)
                else:
                    qtar = np.asarray(obs.q, np.float32)
                _force_lift_n -= 1
            elif _retry_lift_n > 0:
                # Fix2 抓空重试阶段1：张开夹爪 + 抬升 BC_RETRY_LIFT_M；抬升到位后
                # 置 _descending，交由 T3 兜底下降把垫送到新 target_pos（网络抓取点，
                # 即 forceps 手柄），到位后走正常闭合触发（_force_close 兜底保证闭合）。
                grip = float(np.clip(L_preshape, 0.0, robot.gripper_range[1]))
                if _retry_lift_q is None:
                    _cur_ee = np.asarray(obs.ee_pos, float)
                    _lift_tgt = _cur_ee + np.array([0.0, 0.0, host.BC_RETRY_LIFT_M])
                    _retry_lift_q = host.ik_solve_simple(
                        robot, [float(_lift_tgt[0]), float(_lift_tgt[1]),
                                float(_lift_tgt[2])], grasp_orn)
                if _retry_lift_q is not None:
                    qtar = np.asarray(_retry_lift_q, np.float32)
                else:
                    qtar = np.asarray(obs.q, np.float32)
                _retry_lift_n -= 1
                if _retry_lift_n == 0:
                    _descending = True
                    _stall_steps = 0
                    _near_steps = 0
            elif close_ramp is not None and not close_done:
                # 闭合阶段：手臂锁定在当前关节，只按规则开度曲线收夹爪
                if close_i < len(close_ramp):
                    grip = float(np.clip(close_ramp[close_i], 0.0,
                                         robot.gripper_range[1]))
                    close_i += 1
                    # 网络确认的闭合且双侧接触达到目标力后，对齐专家阶段3停止
                    # 继续闭合，避免盲闭到 L_final 过夹。单侧接触或低置信度
                    # 超时强制闭合仍完成原开度曲线，不在未稳定夹持时提前抬升。
                    if (host.BC_FORCE_CLOSE_STOP and target in host.BC_FORCEPS_FIX_TOOLS
                            and close_prob >= close_thresh - 0.15
                            and not backend.is_real):
                        _sides = backend.contact_sides(tool_id)
                        _bilateral = bool(_sides and _sides[0] > 0 and _sides[1] > 0)
                        if (_bilateral and host.force_target_reached(
                                robot, tool_id, target_n=bc_force_target)):
                            _force_consec += 1
                        else:
                            _force_consec = 0
                        if _force_consec >= host.FORCE_CLOSE_MIN:
                            close_done = True
                            close_ramp = None
                            _force_hold_grip = float(grip)
                            _force_lift = True
                            _force_lift_n = host.BC_FORCE_LIFT_STEPS
                            _force_lift_pad0 = None
                            print("  [策略] 力控停止闭合（达到目标夹持力），"
                                  "保持开度并确定性抬升")
                            if os.environ.get("POLICY_DEBUG"):
                                print(f"    [力控停止诊断] grip={_force_hold_grip:.4f} "
                                      f"接触={backend.contact_sides(tool_id)}")
                else:
                    close_done = True
                    close_ramp = None
                    grip = float(np.clip(L_final, 0.0, robot.gripper_range[1]))
                    print("  [策略] 闭合完成，策略接管抬升")
                    _pad = host.get_gripper_pad_midpoint(robot)
                    _tc = host.get_tool_center(tool_id, target)
                    _lp = np.array(p.getLinkState(robot.id, host.L_PAD_LINK,
                                                  computeForwardKinematics=1)[0])
                    _rp = np.array(p.getLinkState(robot.id, host.R_PAD_LINK,
                                                  computeForwardKinematics=1)[0])
                    print(f"    [闭合后] pad=({_pad[0]:.3f},{_pad[1]:.3f},{_pad[2]:.3f}) "
                          f"tool=({_tc[0]:.3f},{_tc[1]:.3f},{_tc[2]:.3f}) "
                          f"dxy={np.linalg.norm(_pad[:2]-_tc[:2])*1000:.0f}mm "
                          f"dz={(_pad[2]-_tc[2])*1000:+.0f}mm "
                          f"gap={np.linalg.norm(_rp-_lp)*1000:.1f}mm "
                          f"接触={backend.contact_sides(tool_id)}")
                    # Fix2：抓空检测——闭合后双侧零接触（感知截断 + T2 把目标拽到
                    # 托架内细杆身，夹爪下降碰托架卡闭抓空，forceps BC seed1）→
                    # 重开、抬升、改回网络原始抓取点（forceps 手柄，规则成功落点）
                    # 重降重闭。仅仿真、仅一次，只在失败样本触发（成功样本必有接触）。
                    if (host.BC_MISS_RETRY and target in host.BC_FORCEPS_FIX_TOOLS
                            and _retry_avail
                            and not backend.is_real):
                        _sides = backend.contact_sides(tool_id)
                        if _sides is None or not (_sides[0] > 0 and _sides[1] > 0):
                            _retry_avail = False
                            close_done = False
                            close_ramp = None
                            target_pos[0], target_pos[1] = float(gp.x), float(gp.y)
                            _retry_lift_n = host.BC_RETRY_LIFT_STEPS
                            _retry_lift_q = None
                            _descending = False
                            _stall_steps = 0
                            _near_steps = 0
                            print(f"  [策略] 抓空重试：零接触 → 改回网络抓取点 "
                                  f"({gp.x:.3f},{gp.y:.3f}) 抬升后重降重闭")
                qtar = np.asarray(j_hold, np.float32)
            else:
                cur_ee = np.asarray(obs.ee_pos, np.float64)
                _pad_now = np.asarray(host.get_gripper_pad_midpoint(robot), float)
                # ---- T3 策略守卫状态机：距离门 + 停滞下降兜底 + 到位强制闭合 ----
                # 距离/停滞判定基于"垫中心→目标"，而非腕部→目标：腕部到垫有约 140mm
                # 固定偏移，垫已到位时腕部仍距目标 140mm，用腕部距离会把已到位的抓取
                # 误判为"过远"而抑制闭合（forceps BC seed1/13/14 正是此问题）。
                # xy 与 z 解耦：BC 策略常停在目标正上方 ~8mm（xy 近、z 偏高），3D 距离
                # 仅 8mm 会被误判为"到位"而提前闭合夹空；故 z 单独设容限，偏高则继续下降。
                _xy_to_tgt = float(np.linalg.norm(_pad_now[:2] - target_pos[:2]))
                _z_above = float(_pad_now[2] - target_pos[2])   # >0 垫在目标上方
                _far = _xy_to_tgt > host.POLICY_CLOSE_MAX_DIST        # xy 远（z 单独判定）
                _z_too_high = _z_above > host.POLICY_CLOSE_Z_TOL      # 垫仍悬在目标上方
                # 与专家下降结束的高度闭环一致：低位 IK 残差可能为负，垫片低于
                # 器械时同样不能闭合；只判断“过高”会在器械下方空夹或碰托架卡开。
                _z_misaligned = _z_too_high or _z_above < -0.0015
                # xy 近（<30mm）但未到精度（>4mm）：策略收敛残差，需兜底精定位
                _xy_imprecise = (not _far) and (_xy_to_tgt > host.POLICY_FINE_XY_TOL)
                _ee_to_tgt = float(np.linalg.norm(_pad_now - target_pos))  # 诊断用
                if _t3_guard:
                    _arrived = ((not close_done) and (not _far)
                                and (not _z_too_high))
                    if close_done or _arrived:
                        _descending = False
                        _stall_steps = 0
                        _near_steps = 0 if close_done else _near_steps + 1
                    else:
                        _near_steps = 0
                    # 垫偏高或 xy 未到精度 → 立即兜底把垫精确定位到目标（z + xy），
                    # 不等停滞计数；xy 仍远（>30mm）时走下方的 |dq|≈0 停滞计数，
                    # 避免抢策略的长距离横向对位运动。
                    if (_z_misaligned or _xy_imprecise) and not close_done:
                        _descending = True
                    _close_allowed = ((not _far) and (not _z_misaligned)
                                      and (not _xy_imprecise))
                    _force_close = ((not close_done) and (not _z_misaligned)
                                    and (not _xy_imprecise)
                                    and _near_steps >= host.POLICY_CLOSE_GRACE_STEPS)
                else:
                    _descending = False
                    _close_allowed = True
                    _force_close = False
                if _descending:
                    # 策略在目标上方停滞：合成一条指向"目标 EE"的路点，复用下方
                    # 限幅 + 紧 IK + 移动管线（策略前 200 步的小步下降已验证该管线
                    # 可用）。垫→EE 偏移换算使垫中心落到目标点；每步位移被
                    # grasp_dpos_max 限幅，避免大步 IK 不收敛。
                    _pad_off = _pad_now - cur_ee
                    grasp_pose = np.asarray(target_pos - _pad_off, float)
                    close_prob = 0.0
                    if os.environ.get("POLICY_DEBUG") and i % 100 == 0:
                        print(f"    [兜底下降] ee={np.round(cur_ee, 4)} "
                              f"→ tgt_ee={np.round(grasp_pose, 4)} "
                              f"|ee-tgt|={_ee_to_tgt * 1000:.0f}mm")
                else:
                    grasp_pose, close_prob = pol.predict_grasp(obs)
                    grasp_pose = np.asarray(grasp_pose, np.float64).reshape(-1)
                    if not close_done:
                        grasp_pose[2] -= grasp_ee_dz
                    _dn0 = float(np.linalg.norm(grasp_pose - cur_ee))
                    if os.environ.get("POLICY_DEBUG") and _dn0 <= 0.002 and i % 200 == 0:
                        print(f"    [停滞诊断] ee={np.round(obs.ee_pos, 4)} "
                              f"pred={np.round(grasp_pose, 4)} "
                              f"tgt={np.round(obs.target_pos, 4)} "
                              f"w={obs.target_width:.4f} grip={obs.gripper:.4f} "
                              f"eul={[round(math.degrees(v), 1) for v in p.getEulerFromQuaternion(list(obs.ee_quat))]} "
                              f"tyaw={round(math.degrees(obs.target_yaw), 1)} p={close_prob:.2f}")
                    if _t3_guard and (_dn0 <= 0.002) and _far and not close_done:
                        _stall_steps += 1
                    else:
                        _stall_steps = 0
                    if _t3_guard and _stall_steps >= host.POLICY_STALL_STEPS:
                        # Fix3：停滞时才应用预先算出的 T2 沿轴拉回（seed13/14 需
                        # 此修正才能下降；seed1 不停滞，保留手柄落点）。
                        if _t2_xy is not None:
                            target_pos[0], target_pos[1] = _t2_xy
                            print(f"  [策略] 停滞触发沿轴补正 → 拉回器械中线 "
                                  f"({target_pos[0]:.3f},{target_pos[1]:.3f})")
                            _t2_xy = None
                        _descending = True
                        print(f"  [策略] 停滞 {host.POLICY_STALL_STEPS} 步且距目标 "
                              f"{_ee_to_tgt * 1000:.0f}mm → 朝目标下降兜底")
                        _stall_steps = 0
                # ---- 共享：限幅 → IK → 闭合触发（兜底与策略共用同一下降/移动管线）----
                dvec = grasp_pose - cur_ee
                dn = float(np.linalg.norm(dvec))
                if grasp_dpos_max > 0 and dn > grasp_dpos_max:
                    grasp_pose = cur_ee + dvec * (grasp_dpos_max / dn)
                    dn = grasp_dpos_max
                # 抓取相位不学 yaw（roll≈π 时 yaw 退化、抬升段规则又放宽 20°），
                # 朝向沿用规则接近时的 grasp_orn；抬升段放宽姿态容差。
                orn_tol = math.radians(20.0) if close_done else grasp_orn_tol
                solved = None
                for _s in (1.0, 0.5, 0.25):
                    _p = cur_ee + (grasp_pose - cur_ee) * _s
                    solved = host.ik_solve_simple(
                        robot, [float(_p[0]), float(_p[1]), float(_p[2])],
                        grasp_orn, orn_tol=orn_tol, pos_tol=grasp_ik_tol)
                    if solved is not None:
                        break
                if solved is None:
                    ik_fail += 1
                    qtar = np.asarray(obs.q, np.float32)
                    if ik_fail >= 20:
                        print("  [策略] IK 连续失败，终止 rollout")
                        break
                else:
                    ik_fail = 0
                    qtar = np.asarray(solved, np.float32)
                if (not close_done) and _close_allowed and (
                        close_prob >= close_thresh
                        or (dn <= 0.002 and close_prob >= close_thresh - 0.15)
                        or _force_close):
                    # 二分类触发：锁定当前关节，按规则开度曲线开始闭合
                    j_hold = np.asarray(obs.q, np.float64).copy()
                    close_ramp = host._grasp_close_ramp(
                        L_preshape, L_mid, L_final,
                        lower=float(robot.gripper_range[0]))
                    close_i = 1
                    grip = float(np.clip(close_ramp[0], 0.0,
                                         robot.gripper_range[1]))
                    qtar = np.asarray(j_hold, np.float32)
                    print(f"  [策略] 夹爪闭合触发 p={close_prob:.2f} "
                          f"{'(强制-到位超时)' if _force_close else ''}"
                          f"z={obs.ee_pos[2]:.3f} "
                          f"|ee-tgt|={np.linalg.norm(obs.ee_pos - target_pos)*1000:.0f}mm")
                    if os.environ.get("POLICY_DEBUG"):
                        _pad = host.get_gripper_pad_midpoint(robot)
                        _tc = host.get_tool_center(tool_id, target)
                        print(f"    [触发诊断] pad=({_pad[0]:.3f},{_pad[1]:.3f},{_pad[2]:.3f}) "
                              f"tool=({_tc[0]:.3f},{_tc[1]:.3f},{_tc[2]:.3f}) "
                              f"dxy={(np.linalg.norm(_pad[:2]-_tc[:2]))*1000:.0f}mm "
                              f"dz={( _pad[2]-_tc[2])*1000:+.0f}mm "
                              f"eul={[round(math.degrees(v),1) for v in p.getEulerFromQuaternion(list(obs.ee_quat))]} "
                              f"接触={backend.contact_sides(tool_id)}")
                else:
                    # 已闭合则保持最终开度（否则会把夹爪重新张开，抬升状态
                    # 与示教分布不匹配，策略会停在原地）
                    if (not close_done and not _close_allowed
                            and close_prob >= close_thresh and i % 200 == 0):
                        print(f"  [策略] 距目标过远，抑制闭合 p={close_prob:.2f} "
                              f"|ee-tgt|={_ee_to_tgt * 1000:.0f}mm")
                    if close_done and _force_hold_grip is not None:
                        # Fix1：力控停止后保持该开度，避免被重置为 L_final 过夹。
                        grip = float(np.clip(_force_hold_grip, 0.0,
                                             robot.gripper_range[1]))
                    else:
                        grip = float(np.clip(L_final if close_done else L_preshape,
                                             0.0, robot.gripper_range[1]))
        else:
            if chunk is None or chunk_i >= len(chunk):
                chunk = pol.predict_chunk(obs, horizon)
                chunk_i = 0
            action = chunk[chunk_i]
            chunk_i += 1
            qtar = np.clip(action.target_q, -math.pi, math.pi)
            grip = float(np.clip(action.gripper, 0.0, robot.gripper_range[1]))
        if grip_gate > 0:
            _far = float(np.linalg.norm(obs.ee_pos - target_pos))
            if _far > grip_gate:
                grip = float(robot.gripper_range[1])
        delta = qtar - obs.q
        dmax = float(np.max(np.abs(delta)))
        if max_dq > 0 and dmax > max_dq:
            # 可选限幅：真机建议开启，避免策略外推时猛甩关节
            qtar = obs.q + delta * (max_dq / dmax)
            dmax = max_dq
        # prev_action 必须记录"实际下发"的增量（与示教数据同义），
        # 否则限幅后状态与 prev_action 不一致，闭环会自激。
        last_vec = np.concatenate([qtar - obs.q, [grip]]).astype(np.float32)
        if is_grasp and close_done and dmax > tol:
            # 已夹住器械：用"保持夹持力 + 关节平滑插值"抬升。
            # 不能用 move_joints：它每步 reset 夹爪，会把手指瞬移进器械，
            # 反复挤推导致器械从夹爪里被顶出去（实测抬 3cm 就掉）。
            _start = np.asarray(obs.q, np.float64)
            _n = max(2, grasp_lift_interp)
            for _k in range(1, _n + 1):
                _s = _k / float(_n)
                _s = _s * _s * (3.0 - 2.0 * _s)
                _cur = _start + (np.asarray(qtar, np.float64) - _start) * _s
                backend.hold_step(_cur, grip, force=3000, max_velocity=1.5)
        elif dmax > move_dq:
            # 大步过渡：用和专家录制时相同的插值运动原语（步数可调以加快 rollout）
            backend.move_joints(qtar, grip, interp_steps=max(1, move_interp),
                                settle_steps=max(0, move_settle))
        elif dmax > tol:
            backend.snap_joints(qtar, grip)
            # resetJointState 只改状态、不改电机目标；补一拍 hold 把电机重新
            # 指到新目标，否则上一段的电机会把手臂拉回去（任务空间 rollout
            # 曾因此从"朝目标走"变成"往回漂"）
            backend.hold_step(qtar, grip, force=3000, max_velocity=1.0)
        else:
            backend.hold_step(qtar, grip, force=3000, max_velocity=1.0)
        last_grip = grip
        z = float(host.get_tool_center(tool_id, target)[2])
        best_z = max(best_z, z)
        if (z - z0) >= 0.10:
            # 抬起后保持 30 步，确认不是瞬间弹起/撞飞
            for _ in range(30):
                backend.hold_step(qtar, last_grip, force=3000, max_velocity=1.0)
            z2 = float(host.get_tool_center(tool_id, target)[2])
            sides = backend.contact_sides(tool_id)
            force_closure = bool(sides and sides[0] > 0 and sides[1] > 0 and
                                 sides[2] > host.FORCE_CLOSE_MIN and sides[3] > host.FORCE_CLOSE_MIN)
            lifted = (z2 - z0) >= 0.08 and force_closure
            lift = z2 - z0
            print(f"  [策略] 抬升保持后 z={z2:.3f}（基线 {z0:.3f}） "
                  f"力闭合={force_closure} 接触={sides} grip={last_grip:.3f}")
            break
        if i % log_every == 0:
            _ee = obs.ee_pos
            _dist = float(np.linalg.norm(_ee - target_pos))
            _extra = (f"  close_p={close_prob:.2f}" if is_grasp else "")
            if is_grasp and close_done:
                _extra += f"  eul={[round(math.degrees(v),1) for v in p.getEulerFromQuaternion(list(obs.ee_quat))]}"
            print(f"  [策略] 步 {i}/{max_steps}  z={z:.3f}  grip={last_grip:.3f}  "
                  f"|dq|max={dmax:.3f}  ee_dist={_dist * 1000:.0f}mm{_extra}")
    else:
        lift = best_z - z0
    contract.policy_result(lifted, lift, force_closure, target)
    host._record_stop(success=lifted, tag="policy_rollout")
    return {"ok": lifted, "lift": lift, "target": target,
            "force_closure": force_closure}
