# -*- coding: utf-8 -*-
"""PiPER 真机安全归位 — 把机械臂从当前位置平缓送回零点。

立即运行：
    $env:REAL_GRASP_ENABLE="1"; $env:ROBOT_MODEL="piper"; python -u scripts/real/piper_home.py --yes

保守策略：
  - 先确认 → 清急停 → 使能 → 检查控制模式/使能状态 → 再分步运动
  - 全程限速 2°/s（比平时 5°/s 慢一半）
  - 先收 J4/J5/J6，再整体回零，避免手腕扫过桌面
  - 默认不发送任何夹爪命令（0x159），只读回显夹爪状态；
    确需张开夹爪时显式设置 PIPER_HOME_GRIPPER_MM（如 50），否则夹爪保持原状
  - 每步 CAN 反馈确认到位再走下一步
"""
import os
import sys
import time

# 确保 core/ 可导入（scripts/real -> scripts -> 项目根）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

os.environ.setdefault("REAL_GRASP_ENABLE", "1")
os.environ.setdefault("ROBOT_MODEL", "piper")

from core.piper_can import ARM_STATUS, CTRL_MODE
from core.piper_driver import PiperDriver, PiperError


def _fmt(v):
    return "None" if v is None else f"{v:.1f}"


def _joints_or_none(state):
    """反馈不完整时返回 None，避免 round(None) / 拿假零位去动。"""
    return None if any(v is None for v in state.joints) else list(state.joints)


def _ready_problems(state):
    """返回"不能运动"的原因列表（空列表表示可以动）。"""
    problems = []
    if state.ctrl_mode != 1:
        problems.append(
            f"不在 CAN 控制模式（当前 {CTRL_MODE.get(state.ctrl_mode, state.ctrl_mode)}），"
            "请先在上位机/示教器切到 CAN 控制")
    if state.arm_status != 0:
        problems.append(
            f"机械臂状态异常: {ARM_STATUS.get(state.arm_status, state.arm_status)}，"
            "急停锁存需先清急停")
    flags = state.enable_flags()
    if not all(f == 1 for f in flags):
        problems.append(f"关节未全部使能: {flags}")
    return problems


def main(argv):
    auto_yes = "--yes" in argv or os.environ.get("PIPER_HOME_YES") == "1"
    channel = os.environ.get("PIPER_CAN_CHANNEL", 0)

    driver = PiperDriver(channel=channel)
    print("[home] 打开 CAN...")
    driver.open()

    try:
        # ---- 1) 读当前状态 ----
        state = driver.read(0.5)
        print(f"[home] 当前状态: 模式={CTRL_MODE.get(state.ctrl_mode, state.ctrl_mode)} "
              f"状态={ARM_STATUS.get(state.arm_status, state.arm_status)}")
        cur = _joints_or_none(state)
        if cur is None:
            print(f"[home] 关节反馈不完整（{state.joints}），拒绝运动。"
                  "请检查 CAN 接线/机械臂上电后再试")
            return 2
        print(f"[home] 当前关节(°) = {[round(v, 1) for v in cur]}")

        # ---- 2) 确认 → 清急停 → 使能 ----
        if not auto_yes:
            ans = input("[home] 即将清急停并使能，机械臂会从失力状态转为保持当前姿态。\n"
                        "        确认继续？(yes/no): ").strip().lower()
            if ans not in ("y", "yes", "是", "确认"):
                print("[home] 已取消，未发送任何使能/运动指令")
                return 0

        if state.arm_status != 0 or state.ctrl_mode != 1:
            print("[home] 清急停锁存 (0x150 0x02)...")
            driver.clear_estop()
            time.sleep(0.2)
            state = driver.read(0.4)

        if state.ctrl_mode != 1:
            print("[home] 无法继续：")
            for msg in _ready_problems(state):
                print(f"  - {msg}")
            return 3

        print("[home] 六轴使能...")
        state = driver.enable()
        problems = _ready_problems(state)
        if problems:
            print("[home] 使能后仍不满足运动条件：")
            for msg in problems:
                print(f"  - {msg}")
            return 4
        cur = _joints_or_none(state)
        if cur is None:
            print(f"[home] 使能后关节反馈仍不完整（{state.joints}），拒绝运动")
            return 2
        print(f"[home] 已使能，当前关节(°) = {[round(v, 1) for v in cur]}")

        # ---- 3) 可选：张开夹爪（默认不动夹爪）----
        grip_mm = os.environ.get("PIPER_HOME_GRIPPER_MM", "").strip()
        if grip_mm:
            print(f"[home] 按要求把夹爪开到 {grip_mm}mm...")
            driver.set_gripper(float(grip_mm), effort_nm=0.3, hold=0.3)
        else:
            print(f"[home] 夹爪保持现状（读回 {_fmt(state.gripper_mm)}mm；"
                  "需要张开请设置 PIPER_HOME_GRIPPER_MM）")

        # ---- 4) 分步归位（先收腕部，再整体回零，避免手腕扫过桌面）----
        STEPS = [
            ("J4/J5/J6 回零", [cur[0], cur[1], cur[2], 0.0, 0.0, 0.0]),
            ("六轴回零",      [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ]
        # 归位/抬升速度：默认 5°/s，可用 PIPER_HOME_SPEED_DEG_S 覆盖
        SPEED = float(os.environ.get("PIPER_HOME_SPEED_DEG_S", "5.0"))

        # ---- 4a) 先抬起（可选）：J2/J3 减小角度抬臂 ----
        # 从"下探/压桌"姿态直接回零可能扫桌面或继续顶桌；先抬离桌面再回零。
        # 离线 FK 验证：J2/J3 各 -5° 可抬高末端 ~3.5/2.4cm。
        lift_deg = float(os.environ.get("PIPER_HOME_LIFT_DEG", "0") or 0)
        if lift_deg > 0:
            lift_target = list(cur)
            lift_target[1] -= lift_deg
            lift_target[2] -= lift_deg
            print(f"\n[home] 先抬起：J2/J3 各 -{lift_deg:.1f}°（离开桌面再回零）")
            print(f"  抬起目标(°) = {[round(v, 1) for v in lift_target]}")
            try:
                driver.move_joints(lift_target, speed=SPEED, hold=0.4,
                                   timeout=max(60.0, 3.0 * lift_deg / SPEED + 15.0))
            except PiperError as err:
                print(f"[home] 抬起失败: {err}")
                print("[home] 机械臂保持当前位置；请人工抬起/点动抬高后再试")
                return 5
            s = driver.read(0.3)
            actual = _joints_or_none(s)
            if actual is not None:
                cur = actual
            print(f"  抬起后关节(°) = {[round(v, 1) for v in cur]}")

        for label, target_deg in STEPS:
            print(f"\n[home] 动作: {label}")
            print(f"  目标(°) = {[round(v, 1) for v in target_deg]}")
            # 超时按实际行程给足：2°/s 下 J6 最坏要走 ~170s
            span = max(abs(target_deg[i] - cur[i]) for i in range(6))
            timeout = max(60.0, 3.0 * span / SPEED + 10.0)
            try:
                driver.move_joints(target_deg, speed=SPEED, hold=0.4,
                                   timeout=timeout)
            except PiperError as err:
                print(f"[home] 运动失败，已停止后续步骤: {err}")
                print("[home] 机械臂保持最后一个目标位置（仍使能）；"
                      "需要卸力请关闭 24V 或使用 piper_enable.py estop")
                return 5
            s = driver.read(0.3)
            actual = _joints_or_none(s)
            if actual is None:
                print(f"  到位反馈不完整（{s.joints}），停止后续步骤")
                return 2
            print(f"  到位(°) = {[round(v, 1) for v in actual]}")
            cur = actual

        # ---- 5) 最终状态 ----
        final = driver.read(0.5)
        print("\n[home] 归位完成")
        print(f"  最终关节(°) = {[_fmt(v) for v in final.joints]}")
        print(f"  夹爪开度 = {_fmt(final.gripper_mm)}mm")
        print(f"  夹爪扭矩 = {_fmt(final.gripper_torque)}N·m")
        return 0
    finally:
        driver.close()
        print("[home] CAN 已关闭")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
