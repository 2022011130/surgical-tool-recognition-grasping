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
import math
import time

import numpy as np
import pybullet as p

from core import force_control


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
                print("[验收结果] FAIL (提前中止: 视觉未识别/无抓取点)")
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
        if j_approach is None and hasattr(robot, "flip_orn"):
            # 器械长轴与开口轴夹角特殊时会顶到腕部限位（PiPER J6 ±170°），
            # 绕工具轴翻转 180° 是等价抓取，通常就能解出来。
            orn_flip = robot.flip_orn(grasp_orn)
            j_approach = host.ik_solve_simple(
                robot, [tool_center[0], tool_center[1], host.APPROACH_HEIGHT], orn_flip)
            if j_approach is not None:
                grasp_orn = orn_flip
                print("  [提示] 原朝向 IK 无解 → 绕工具轴翻转 180° 重解成功")
        if j_approach is None:
            print("  [错误] IK求解失败！")
            st.grasp_triggered = False
            if st.auto_mode:
                print("[验收结果] FAIL (提前中止: 趋近 IK 无解)")
                raise KeyboardInterrupt
            return "continue"
        host.move_to_joints(robot, j_approach, robot.gripper_range[1], settle_steps=40, interp_steps=80)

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
        pre_close_pad_z = tool_center_z
        # 安全校验：垫底仍须高于桌面（否则退回"垫底留余量"的定位方式）
        if pre_close_pad_z - pad_half_h < host.TABLE_HEIGHT + host.PAD_TABLE_CLEARANCE:
            pre_close_pad_z = host.TABLE_HEIGHT + host.PAD_TABLE_CLEARANCE + pad_half_h
            print("    [高度] 托架偏低，退回垫底留余量定位")
        pre_close_ee_z = pre_close_pad_z - pad_offset[2]
        print(f"    [高度] 垫片高={pad_half_h*2*1000:.1f}mm 垫中心目标z={pre_close_pad_z:.4f} "
              f"垫底z={pre_close_pad_z - pad_half_h:.4f} 工具中心z={tool_center_z:.4f} "
              f"托架顶z={host.TABLE_HEIGHT + host.REST_HEIGHT:.4f} 桌面z={host.TABLE_HEIGHT:.3f}")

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
        half_steps = host.GRASP_STEPS // 2
        for step in range(half_steps + 1):
            s = step / half_steps
            j_step = [j_high[j] + (j_mid[j] - j_high[j]) * s for j in range(6)]
            host.step_to_joints(robot, j_step, L_preshape)
            host.descent_contact_debug(robot, tool_id, tool_type, tool_spec, tc_before_descent,
                                  "high-mid", step, descent_debug_state)

        # 中途实测：垫中点与目标抓取点的残差，用于第二段修正（不使用仿真真值）
        pad_now = host.get_gripper_pad_midpoint(robot)
        resid = tc_now[:2] - pad_now[:2]
        resid = np.clip(resid, -0.03, 0.03)  # 单次修正限幅 30mm，防跳变
        print(f"    [对中] 中间点 垫=({pad_now[0]:.3f},{pad_now[1]:.3f})  "
              f"目标抓取点=({tc_now[0]:.3f},{tc_now[1]:.3f})  "
              f"残差=({resid[0]*1000:.0f},{resid[1]*1000:.0f})mm")

        # 第二段：按残差修正后降到闭合高度
        ee_low = [ee_mid[0] + resid[0], ee_mid[1] + resid[1], pre_close_ee_z]
        j_low = host.ik_solve_simple(robot, ee_low, grasp_orn)
        if j_low is None:
            print("  [警告] 低位IK求解失败，沿用中间点")
            j_low = j_mid
        remaining = host.GRASP_STEPS - half_steps
        for step in range(remaining + 1):
            s = step / remaining
            j_step = [j_mid[j] + (j_low[j] - j_mid[j]) * s for j in range(6)]
            host.step_to_joints(robot, j_step, L_preshape)
            host.descent_contact_debug(robot, tool_id, tool_type, tool_spec, tc_before_descent,
                                  "mid-low", step, descent_debug_state)

        # 闭环高度对齐：低位 IK 的位置残差（默认容差 10mm）会让垫中心比目标高
        # 数 mm。垫片整体偏高时器械落在垫片上缘/指节处，闭合会把轻器械顶走、
        # 退化成单侧接触后打滑（seed201 手术刀）。这里用实测垫中心把 z 残差补回。
        # perception 源 + 宽器械（hemostat）不适用：下压会把器械顶走。
        _height_align = (host.HEIGHT_ALIGN_ON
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
              f"垫底z={pad_bottom_dbg:.4f} 离桌面={1000*(pad_bottom_dbg-host.TABLE_HEIGHT):.1f}mm  "
              f"参考z={tool_center_z:.3f}")
        if tc_disp is not None:
            print(f"    [下降结束] 工具被推动={1000*tc_disp:.2f}mm  "
                  f"({'✅ 未推动' if tc_disp < 0.002 else '⚠️ 有位移'})")
        print(f"    [下降结束] 闭合方向={pad_angle_dbg:.0f}° 工具长轴={tool_yaw_deg:.0f}°  "
              f"线夹角={line_angle:.0f}° 垂直偏差={perpendicular_err:.0f}°  "
              f"({'✅ 垂直' if perpendicular_err < 15 else '❌ 需修正'})")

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
            if host.force_target_reached(robot, tool_id):   # 力控闭合达到目标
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
            if host.force_target_reached(robot, tool_id):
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
        lift_ee = [pad_cur[0] - pad_offset_lift[0],
                   pad_cur[1] - pad_offset_lift[1],
                   host.LIFT_HEIGHT - pad_offset_lift[2]]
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
            slip_detector = force_control.SlipDetector()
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
            lifted, used_constraint, force_closure, final_slipped)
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
            else:
                print(f"  ❌ 抓取失败，工具中心 z={pos_desc}  方式={mode}")
                ui.dialog.set_status(f"❌ 抓取失败")
                ui.update_status_text(f"❌ 失败: {tool_spec['name_cn']}", [0.8, 0, 0])
                host._record_failure(gp, tool_type, "打滑" if final_slipped else "未抬起")
        if backend_now.is_stopped():
            print("  [验收结果] ABORTED（用户中止，不计入抓取结果）")
        else:
            print(f"  [验收结果] {tag} ({outcome})  力闭合={force_closure} 打滑={final_slipped} "
                  f"约束={'是' if used_constraint else '否'}")
        print(f"  [汇总] 力闭合={force_closure} 打滑={final_slipped} 最终滑移={final_drift*1000:.2f}mm "
              f"抬起后接触=左{l_cnt2}/右{r_cnt2} "
              f"法向力=左{l_force2:.2f}N/右{r_force2:.2f}N "
              f"抬升倾角={tilt_deg:.1f}° 峰值角速度={math.degrees(peak_ang_speed):.1f}°/s")

        # 真机：失败/中止后软停夹爪，避免持续高扭矩空夹或夹着器械。
        # 成功时不能软停——effort 归零会让已夹住的器械松脱。
        if not success:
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
