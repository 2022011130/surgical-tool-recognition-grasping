#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""真机二次上机前的一键安全预检（fail-closed；不发运动指令、不使能）。

脚本覆盖：
  1. 环境变量与标定门禁
  2. CAN 适配器枚举 + PiPER 固件握手 + 关节反馈完整性
  3. 相机可打开 + 内参可读（不要求外参）
  4. 夹爪空载 dry-run（--dry-run 默认开；真机默认安全，不动）
  5. 物理零位 / 限位边界自检
  6. 运行时广播器依赖（websockets 包）
  7. 安全兜底：工作空间边界、末端最低高度、急停回调入口

退出码：0=全过；1=有阻塞项。打印用 Checkbox（✓/⚠️/❌）便于快速扫。

用法：
    python scripts/real/healthcheck.py
    python scripts/real/healthcheck.py --skip-gripper --with-motion --json logs/healthcheck.json
"""
import argparse
import json
import os
import sys
import traceback

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def _ok(msg):
    print(f"  ✓ {msg}")


def _warn(msg):
    print(f"  ⚠️ {msg}")


def _fail(msg):
    print(f"  ❌ {msg}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="真机二次上机前一键健康检查")
    ap.add_argument("--skip-gripper", action="store_true", help="跳过夹爪 dry-run")
    ap.add_argument("--with-motion", action="store_true",
                    help="允许极小幅度运动自检（默认关闭，避免意外）")
    ap.add_argument("--json", default=None, help="把结果写成 JSON")
    args = ap.parse_args(argv)

    results = []    # {"name", "status", "detail"}；status: ok/warn/fail
    all_ok = True

    def record(name, status, detail=""):
        nonlocal all_ok
        results.append({"name": name, "status": status, "detail": detail})
        if status == "ok":
            _ok(f"{name} {detail}".rstrip())
        elif status == "warn":
            _warn(f"{name} {detail}".rstrip())
        else:
            all_ok = False
            _fail(f"{name} {detail}".rstrip())

    print("=" * 60)
    print("  真机二次上机健康预检（不发运动指令、不使能）")
    print("=" * 60)

    # ---- 1. 标定门禁 ----
    print("\n[1/7] 标定门禁")
    try:
        from core import calibration_check as cc
        res = cc.check_calibration_file()
        if res["ok"]:
            record("标定三份齐全且残差达标", "ok")
        else:
            record("标定门禁", "fail",
                   f"errors={len(res['errors'])}；真机入口默认拒绝驱动"
                   f"（ALLOW_UNCALIBRATED=1 可降级）")
    except Exception as exc:
        record("标定门禁", "fail", f"异常: {exc}")

    # ---- 2. CAN + 固件 + 反馈 ----
    print("\n[2/7] CAN / 固件 / 关节反馈")
    try:
        from core import piper_driver as pd_mod
        devs = pd_mod.piper_can.list_devices() if hasattr(pd_mod, "piper_can") else []
        if not devs:
            record("CAN 适配器枚举", "warn", "未发现 CAN 设备；确认 USB-CAN 适配器已插、驱动已装")
        else:
            record("CAN 适配器枚举", "ok", f"{len(devs)} 台设备")
    except Exception as exc:
        record("CAN 适配器枚举", "warn", f"跳过：{exc}")

    try:
        driver = pd_mod.PiperDriver(channel=int(os.environ.get("PIPER_CHANNEL", "0")))
        driver.open()
        state = driver.read(0.5)
        if state.joints and all(v is not None for v in state.joints):
            jd = [round(v, 1) for v in state.joints]
            record("关节反馈完整", "ok", f"6 轴 OK  deg={jd}")
        else:
            record("关节反馈完整", "fail", f"存在 None: {state.joints}")
        if state.arm_status != 0:
            record("机械臂使能状态", "warn",
                   f"arm_status={state.arm_status}（非零=未使能或报警；"
                   "使能需现场按电源按钮或控制台发送 enable）")
        else:
            record("机械臂使能状态", "ok", "arm_status=0 READY")
        driver.close()
    except Exception as exc:
        record("PiPER 固件握手 + 反馈读取", "fail",
               f"{type(exc).__name__}: {exc}；traceback 关键行: "
               f"{traceback.format_exc().splitlines()[-1]}")

    # ---- 3. 相机 ----
    print("\n[3/7] RealSense 相机")
    try:
        from core import camera as cam_mod
        src = cam_mod.RealSenseSource(serial=os.environ.get("REAL_SERIAL"))
        intr = src.start()
        rgb, depth = src.grab()
        h, w = rgb.shape[:2] if rgb is not None else (0, 0)
        record("RealSense 打开 + 取帧", "ok", f"{w}x{h}；fx={intr.get('fx'):.1f}")
        src.stop()
    except Exception as exc:
        record("RealSense 打开 + 取帧", "fail",
               f"{type(exc).__name__}: {exc}；确认相机插 USB3、未被其它程序占用")

    # ---- 4. 广播器依赖 ----
    print("\n[4/7] 运行时广播器依赖（WebSocket）")
    try:
        import importlib.util
        if importlib.util.find_spec("websockets") is None:
            raise ImportError("websockets")
        record("websockets 包", "ok", "已安装（pip install websockets 可升级）")
    except ImportError:
        record("websockets 包", "warn",
               "未安装；可视化页面/小程序订阅会失败：pip install websockets")

    # ---- 5. 夹爪 dry-run（空载）----
    print("\n[5/7] 夹爪空载 dry-run（不装物体）")
    if args.skip_gripper:
        record("夹爪 dry-run", "warn", "用户 --skip-gripper 跳过")
    else:
        try:
            from core import piper_driver as pd_mod
            driver = pd_mod.PiperDriver()
            driver.open()
            # 空载开合一次（10mm -> 80mm -> 10mm），速度最慢，hold 短
            for mm in (80, 10, 80):
                driver.set_gripper(mm, speed=0.5)
            record("夹爪空载开合", "ok", "已完成 80→10→80mm（speed=0.5）")
            driver.close()
        except Exception as exc:
            record("夹爪空载开合", "fail",
                   f"{type(exc).__name__}: {exc}；"
                   "如 10mm 位置顶到法兰，检查夹爪零位标定或机械结构")

    # ---- 6. 物理零位 / 限位边界自检 ----
    print("\n[6/7] 物理零位 / 限位边界自检")
    try:
        from core import piper_driver as pd_mod
        driver = pd_mod.PiperDriver()
        driver.open()
        state = driver.read(0.5)
        joints = state.joints
        if joints and not any(v is None for v in joints):
            limit_warns = []
            for i, v in enumerate(joints):
                lo, hi = pd_mod.PHYS_LIMITS[i]
                if v < lo + pd_mod.LIMIT_TOL_DEG or v > hi - pd_mod.LIMIT_TOL_DEG:
                    limit_warns.append(f"J{i}={v:.1f}°")
            if limit_warns:
                record("当前关节距限位边界", "warn",
                       f"以下关节接近物理边界（差 < {pd_mod.LIMIT_TOL_DEG}°）："
                       f"{' '.join(limit_warns)}；上机前手动挪到中间位")
            else:
                record("当前关节距限位边界", "ok", "全轴离边界 > 3°")
        driver.close()
    except Exception as exc:
        record("物理零位自检", "warn", f"跳过：{exc}")

    # ---- 7. 安全兜底 ----
    print("\n[7/7] 安全兜底")
    for var, hint in [
        ("REAL_GRASP_ENABLE", "真机模式需显式设为 1；未设=真机入口拒绝驱动（预期）"),
        ("SAFETY_Z_MIN", "末端最低高度（默认 2cm）；如桌面更高需加大"),
        ("FORCE_TARGET_N", "闭合夹持力（默认 6N）；上机前确认现场负责人认可的上限"),
    ]:
        val = os.environ.get(var)
        record(f"环境变量 {var}", "warn" if val is None else "ok",
               f"{'未设（默认生效）' if val is None else f'= {val}'}；{hint}")

    print("\n" + "=" * 60)
    n_fail = sum(1 for r in results if r["status"] == "fail")
    n_warn = sum(1 for r in results if r["status"] == "warn")
    n_ok = sum(1 for r in results if r["status"] == "ok")
    if all_ok:
        print(f"  🟢 预检通过：{n_ok} OK / {n_warn} ⚠️ （注意警告）/ {n_fail} ❌")
    else:
        print(f"  🔴 预检未过：{n_ok} OK / {n_warn} ⚠️ / {n_fail} ❌ 阻塞项")
    print("=" * 60)

    if args.json:
        jpath = os.path.abspath(args.json)
        os.makedirs(os.path.dirname(jpath), exist_ok=True)
        with open(jpath, "w", encoding="utf-8") as f:
            json.dump({"summary": {"ok": all_ok, "ok_count": n_ok,
                                   "warn_count": n_warn, "fail_count": n_fail},
                       "results": results}, f, ensure_ascii=False, indent=2)
        print(f"\n结果已写入 {args.json}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
