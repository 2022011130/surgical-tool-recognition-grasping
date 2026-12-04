#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""基座对齐数据采集（交互）：真机 FK(基座系) + 同一物理点的世界坐标 -> base_world.npz。

现场流程（对应 docs/real_calibration.md 第 3 节）：
  1. 本脚本只读：打开 CAN 读关节反馈 + 相机取流，**不使能、不发任何运动指令**；
     移动机械臂由操作者完成（失能状态手拖动，或另开终端用 piper_move_joint）；
  2. 把末端（TCP 装尖针/标记物）移到一个姿态，按 空格：
     - 读关节角 -> FK -> 该点在**基座系**的坐标（可用 --tool-offset 修正
       标记物相对 link6 原点的固定偏移）；
     - 相机模式下在窗口点击标记物中心 -> 像素+深度 -> 外参 -> 世界系坐标；
       --manual 模式改为控制台输入直尺量出的世界坐标（不需要相机/外参）；
  3. 逐点落盘（崩溃不丢）；建议 6~10 点、空间分布张开、不要共面；
  4. 结束后跑解算：
       python scripts/real/calib_base_alignment.py --npz <out> --invert --out config/calib_base.json

按键（相机模式）：空格=采集当前位姿   左键=点标记物   z=撤销   q/Esc=结束
安全：脚本全程只读；采集时臂必须静止（反馈跳变会被 driver 拒绝）。

用法：
    python scripts/real/calib_collect_base.py --out real_data/calib/base_world.npz
    python scripts/real/calib_collect_base.py --manual          # 直尺量点，不用相机
    python scripts/real/calib_collect_base.py --tool-offset 0 0 -0.105   # 尖针在法兰下 105mm
"""
import argparse
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from calib_collect_common import (ClickPicker, camera_to_world, open_camera,
                                  pixel_to_camera, prompt_point,
                                  read_points_file, sample_depth, save_npz)


def make_fk():
    """离线 FK：PyBullet DIRECT + PiperSim(base 在原点)。

    返回 fk(joints_deg) -> (pos, quat)：pos 为 link6 原点在**基座系**的坐标。
    与 core/backend 的孪生镜像同一套 URDF/换算，保证与真机执行层一致。
    """
    import pybullet as p
    cid = p.connect(p.DIRECT)
    from core.piper_sim import PiperSim
    sim = PiperSim(base_pos=(0, 0, 0))
    robot = sim.robot

    def fk(joints_deg):
        q = robot.physical_q_to_urdf([math.radians(v) for v in joints_deg])
        return sim.fk(q)          # (pos, quat)，基座在原点 -> pos 即基座系坐标

    return fk, robot, cid


def fk_base_point(fk, robot, joints_deg, tool_offset):
    """FK + 标记物偏移 -> 该物理点在基座系的坐标（米）。

    tool_offset 是标记物相对 link6 原点的偏移（**link6 坐标系**，米）：
    p_base = pos + R_link6 @ offset。不带标记物偏移时直接用 link6 原点。
    """
    import pybullet as p
    pos, quat = fk(joints_deg)
    off = np.asarray(tool_offset, dtype=float)
    if np.allclose(off, 0.0):
        return np.asarray(pos, dtype=float)
    R = np.asarray(p.getMatrixFromQuaternion(quat), dtype=float).reshape(3, 3)
    return np.asarray(pos, dtype=float) + R @ off


def main(argv=None):
    ap = argparse.ArgumentParser(description="基座对齐数据采集 -> base_world.npz（全程只读）")
    ap.add_argument("--sn", default=None, help="RealSense 序列号（--manual 时不需要）")
    ap.add_argument("--out", default="real_data/calib/base_world.npz",
                    help="输出 .npz（默认 real_data/calib/base_world.npz）")
    ap.add_argument("--channel", type=int, default=0, help="CAN 通道（默认 0）")
    ap.add_argument("--ext-json", default=None,
                    help="相机外参 JSON（相机模式必填其一，见 --manual）")
    ap.add_argument("--manual", action="store_true",
                    help="手动模式：世界坐标由控制台输入/points-file 提供，不开相机")
    ap.add_argument("--points-file", default=None,
                    help="手动模式预定义世界点 CSV（每行 x,y,z 米）")
    ap.add_argument("--tool-offset", nargs=3, type=float, default=[0.0, 0.0, 0.0],
                    metavar=("X", "Y", "Z"),
                    help="标记物相对 link6 原点的偏移（link6 系，米；默认 0）")
    args = ap.parse_args(argv)

    if args.manual:
        R = t = None
        print("[手动模式] 世界坐标来自控制台输入/--points-file，不需要相机与外参")
    else:
        from calib_collect_common import load_world_from_camera
        R, t, ext_src = load_world_from_camera(args.ext_json)
        print(f"✓ 外参来源: {ext_src}")

    # ---- 相机（可选）----
    src = picker = None
    if not args.manual:
        src, _intr = open_camera(args.sn)
        picker = ClickPicker("Calib: base alignment (SPACE=capture, click marker)")

    predefined = (read_points_file(args.points_file)
                  if args.points_file else None)
    if predefined:
        print(f"✓ 预定义世界点 {len(predefined)} 个")

    # ---- CAN（只读）----
    from core import piper_driver as pd_mod
    driver = pd_mod.PiperDriver(channel=args.channel)
    try:
        driver.open()
    except Exception as exc:
        raise SystemExit(
            f"❌ CAN 打开失败: {type(exc).__name__}: {exc}\n"
            "   请检查 CAN 适配器/通道号、24V 电源已上电；本脚本只需要反馈帧，"
            "无需使能机械臂")
    print(f"✓ CAN 已打开（channel={args.channel}，只读模式，不会发送任何运动指令）")

    fk, robot, _cid = make_fk()
    base_pts, world_pts = [], []
    tool_offset = list(args.tool_offset)
    if not np.allclose(tool_offset, 0.0):
        print(f"✓ 标记物偏移（link6 系）: {tool_offset} m")

    print("\n========== 基座对齐采集 ==========")
    print("  移动臂到一个姿态 -> 空格采集（臂必须静止）-> 相机模式再点击标记物中心")
    print("  建议 6~10 点，空间分布张开；z 撤销，q 结束。")
    print("  ⚠️ 急停可触达、工作空间清场后再开始。")
    print("==================================\n")

    idx = 0
    try:
        while True:
            # --- 采集当前位姿（空格 / 手动模式回车）---
            if args.manual:
                raw = input("  [Enter=采集当前位姿, z=撤销上一对, q=结束] ").strip().lower()
                if raw == "q":
                    break
                if raw == "z":
                    if base_pts:
                        base_pts.pop()
                        world_pts.pop()
                        idx -= 1
                        save_npz(args.out, base=np.array(base_pts, float),
                                 world=np.array(world_pts, float))
                        print(f"  ↩ 撤销，剩 {len(base_pts)} 对")
                    else:
                        print("  ⚠️ 没有可撤销的点")
                    continue
            else:
                # 实时显示 + 等待空格（z 撤销上一对）
                triggered = False
                while True:
                    rgb, depth = src.grab()
                    frame = cv2_show(rgb, base_pts, world_pts, tool_offset)
                    cv2.imshow(picker.window, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == 32:               # 空格
                        triggered = True
                        break
                    if key == ord('z'):
                        if base_pts:
                            base_pts.pop()
                            world_pts.pop()
                            idx -= 1
                            save_npz(args.out, base=np.array(base_pts, float),
                                     world=np.array(world_pts, float))
                            print(f"  ↩ 撤销，剩 {len(base_pts)} 对")
                        continue
                    if key in (ord('q'), 27):
                        triggered = None
                        break
                    if picker._click is not None:   # 误点忽略
                        picker._click = None
                if triggered is None:
                    print("  [q] 结束采集")
                    break

            # --- 读关节 + FK ---
            try:
                state = driver.read()
            except Exception as exc:
                print(f"  ⚠️ 关节反馈读取失败: {exc}（确认臂上电、CAN 正常）")
                continue
            if state.joints is None or any(v is None for v in state.joints):
                print(f"  ⚠️ 关节反馈不完整 {state.joints}，未记录；重试空格")
                continue
            try:
                base_pt = fk_base_point(fk, robot, list(state.joints), tool_offset)
            except Exception as exc:
                print(f"  ⚠️ FK 失败: {exc}")
                continue
            print(f"  ✓ base = ({base_pt[0]:+.4f}, {base_pt[1]:+.4f}, {base_pt[2]:+.4f}) m"
                  f"   joints(deg)={[round(v, 1) for v in state.joints]}")

            # --- 世界坐标 ---
            if args.manual:
                if predefined and idx < len(predefined):
                    wpt = predefined[idx]
                    print(f"  world(预定义 #{idx + 1}) = {wpt}")
                else:
                    wpt = prompt_point(idx + 1)
                if wpt is None:
                    print("  ⚠️ 未输入世界坐标，该点放弃（臂挪到新姿态重来）")
                    continue
            else:
                print("  请在窗口点击标记物中心（q=放弃本点）...")
                got = picker.wait_click(src.grab)
                if got is None:
                    print("  ⚠️ 已放弃本点")
                    continue
                (u, v), _rgb, dep = got
                z = sample_depth(dep, u, v)
                if z is None:
                    print(f"  ⚠️ ({u},{v}) 深度无效（空洞/超界），该点放弃；"
                          "标记物可换哑光/带十字的贴片")
                    continue
                cam = pixel_to_camera(_intr, u, v, z)
                wpt = tuple(camera_to_world(R, t, cam))
                print(f"  ✓ world = ({wpt[0]:+.4f}, {wpt[1]:+.4f}, {wpt[2]:+.4f}) m"
                      f"   pixel=({u:.0f},{v:.0f}) depth={z:.3f}")

            wx, wy, wz = wpt
            if not (-1.0 <= wx <= 1.0 and -1.0 <= wy <= 1.0 and 0.0 <= wz <= 1.5):
                print("  ⚠️ 世界坐标超出合理工作区（|x|,|y|≤1m, z∈[0,1.5]m），"
                      "请核对外参/量取值；点未记录")
                continue

            base_pts.append([float(v) for v in base_pt])
            world_pts.append([wx, wy, wz])
            idx += 1
            save_npz(args.out, base=np.array(base_pts, float),
                     world=np.array(world_pts, float))
            print(f"  ✓ #{idx} 已保存 -> {args.out}\n")
    finally:
        if picker is not None:
            picker.close()
        if src is not None:
            src.stop()
        driver.close()
        try:
            import pybullet as p
            p.disconnect()
        except Exception:
            pass

    if len(base_pts) < 3:
        print(f"\n❌ 只采到 {len(base_pts)} 点（<3），数据仍已保存，建议补采")
        return 1
    print(f"\n✓ 共 {len(base_pts)} 点 -> {args.out}")
    print(f"  下一步：python scripts/real/calib_base_alignment.py --npz {args.out} "
          "--invert --out config/calib_base.json")
    return 0


def cv2_show(rgb, base_pts, world_pts, tool_offset):
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    msg = (f"pairs={len(base_pts)}  offset={tool_offset}  "
           "SPACE=capture  z=undo  q=finish")
    cv2.putText(frame, msg, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (240, 240, 240), 1)
    return frame


if __name__ == "__main__":
    sys.exit(main())
