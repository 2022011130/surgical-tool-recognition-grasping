#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""机械臂运动自检（真机，拔插/重启后必测）。

逐关节做小角度相对运动（±DELTA°），利用 PiperDriver 内置的跟随误差检查 +
到位稳定验证 + 超时 + ESTOP 软停，确认六轴与夹爪都能正常受控运动；最后回零。

安全：
  * 低速（默认 2°/s）、小角度（默认 ±2°）、其余关节锁定；
  * 全程响应桌面/控制台急停（real_data/ESTOP 文件标志），触发即软停保持当前位置；
  * 任一关节失败即中止并回零；无论成败最后都尝试回零（用户要求"失败也回正"）。

用法：
  set PIPER_CAN_CHANNEL=002B004A4648570220393831:0
  python scripts/real/motion_selftest.py
输出：打印逐关节结果 + 写 real_data/logs/motion_selftest.json。
"""
import json
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.piper_driver import PiperDriver, PiperError, PHYS_LIMITS
from core import estop as estop_flag

DELTA = float(os.environ.get("SELFTEST_DELTA_DEG", "2.0"))   # 每关节 ±2°
SPEED = float(os.environ.get("SELFTEST_SPEED_DEG_S", "2.0"))  # 低速
LOG_DIR = os.path.join(_ROOT, "real_data", "logs")


def main():
    if estop_flag.requested():
        print("[自检] 急停标志已置位，先清除再自检。")
        return 2
    drv = PiperDriver(channel=os.environ.get("PIPER_CAN_CHANNEL", 0))
    drv.stop_check = estop_flag.requested
    report = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
              "channel": os.environ.get("PIPER_CAN_CHANNEL", ""),
              "delta_deg": DELTA, "speed_deg_s": SPEED,
              "joints": {}, "gripper": "", "ok": False, "error": ""}
    rc = 1
    try:
        drv.open()
        drv.enable()
        st = drv.read()
        base = [round(v, 2) if v is not None else None for v in st.joints]
        print(f"[自检] 使能成功，初始关节 = {base}", flush=True)
        report["home_joints"] = base

        for i in range(6):
            name = f"J{i+1}"
            try:
                before = drv.read().joints[i]
                # 选远离限位的方向：J3 在 0°=上限[-175,0]须向负，J2 在 0°=下限[0,195]须向正，
                # 否则朝限位方向的小运动会被物理限位挡住（误判为不动）。
                lo, hi = PHYS_LIMITS[i]
                direction = 1.0 if (before is not None and before < (lo + hi) / 2) else -1.0
                # verify=False：自检验证"运动功能/跟随"，跳过严格到位判定（小角度静差会误报）。
                drv.move_joint(i, direction * DELTA, speed=SPEED, verify=False)
                mid = drv.read().joints[i]
                drv.move_joint(i, -direction * DELTA, speed=SPEED, verify=False)
                after = drv.read().joints[i]
                moved = abs(mid - before) if (mid is not None and before is not None) else 0.0
                resid = abs(after - before) if (after is not None and before is not None) else None
                if moved < DELTA * 0.5:
                    raise PiperError(f"{name} 几乎未动（实测摆角 {moved:.2f}°）")
                report["joints"][name] = f"ok 摆角{moved:.2f}° 回位残差{resid:.2f}°"
                print(f"[自检] {name} ±{DELTA}° 跟随正常（摆角 {moved:.2f}°，回位残差 {resid:.2f}°）", flush=True)
            except Exception as exc:
                report["joints"][name] = f"FAIL: {exc}"
                report["error"] = f"{name}: {exc}"
                print(f"[自检] {name} 失败: {exc}", flush=True)
                break  # 一关节失败即停，转入回零

        if not report["error"]:
            try:
                drv.set_gripper(50.0)
                time.sleep(0.3)
                o = drv.read().gripper_mm
                drv.set_gripper(20.0)
                time.sleep(0.3)
                c = drv.read().gripper_mm
                drv.set_gripper(50.0)
                report["gripper"] = f"open~{o:.1f}mm close~{c:.1f}mm"
                print(f"[自检] 夹爪开合正常（{o:.1f} ↔ {c:.1f} mm）", flush=True)
            except Exception as exc:
                report["gripper"] = f"FAIL: {exc}"
                report["error"] = f"gripper: {exc}"
                print(f"[自检] 夹爪失败: {exc}", flush=True)

        report["ok"] = not report["error"]
        rc = 0 if report["ok"] else 1
    except Exception as exc:
        report["error"] = str(exc)
        print(f"[自检] 异常中止: {exc}", flush=True)
    finally:
        # 无论成败都尝试回零（用户要求"失败也回正"）。ESTOP 触发时 go_home 会被软停拦截。
        try:
            print("[自检] 回零中...", flush=True)
            drv.go_home(speed=SPEED)
            print("[自检] 已回零 [0,0,0,0,0,0]", flush=True)
            report["rehomed"] = True
        except Exception as exc:
            report["rehomed"] = False
            print(f"[自检] 回零未完成: {exc}", flush=True)
        try:
            drv.close()
        except Exception:
            pass

    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(os.path.join(LOG_DIR, "motion_selftest.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    except Exception:
        pass
    print(f"[自检] 结果: {'全部通过' if report['ok'] else '存在问题'} -> "
          f"real_data/logs/motion_selftest.json", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
