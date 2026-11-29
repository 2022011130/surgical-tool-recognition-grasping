# -*- coding: utf-8 -*-
"""DIRECT 下比较无传感器抓取判定与 SimForceSensor 力真值。

场景：正常夹持、抓空、稳定保持/主动松爪滑脱。每次试验只重置场景，
不建立抓取约束，不使用力反馈控制夹爪。器械使用项目现有 tool_model 图元。
"""
import argparse
import math
import os
import statistics
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pybullet as p

from core.config import CFG
from core.force_control import SlipDetector as ForceSlipDetector
from core.force_sensor import SimForceSensor
from core.grasp_api import Robotiq85Gripper
from core.robot import UR5Robotiq85
from core.sensorless_grasp import ContactFromOpening, SensorlessSlipDetector
from core.tool_model import TOOL_SPECS_B, create_body, tool_bounds, tool_center_local

DT = 1.0 / 240.0
ARM_POSE = [0, -1.57, 1.57, -1.57, -1.57, 0]
FINAL_OPENING = 0.002
CLOSE_STEPS = 800
CLOSE_HOLD_STEPS = 240
UNSUPPORTED_SETTLE_STEPS = 120
STABLE_STEPS = 240
SLIP_BASELINE_STEPS = 60
RELEASE_STEPS = 360
FORCE_THRESHOLD_N = 0.5
FORCE_DROP_RATIO = 0.6
DRIFT_TOL_M = 0.006
OPENING_DROP_RATIO = 0.6
CONFIRM_STEPS = 3


def rotate_xy(point, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return [c * point[0] - s * point[1], s * point[0] + c * point[1], point[2]]


class Experiment:
    def __init__(self):
        if p.connect(p.DIRECT) < 0:
            raise RuntimeError("无法连接 PyBullet DIRECT")
        p.setTimeStep(DT)
        p.setGravity(0, 0, -9.81)
        self.gripper = Robotiq85Gripper()
        self.robot = UR5Robotiq85(gripper=self.gripper)
        self.robot.load()
        for link in self.gripper.finger_links:
            p.changeDynamics(self.robot.id, link, **CFG.finger_dynamics())
        self.sensor = SimForceSensor(self.robot.id, self.gripper)
        self.tool_id = None
        self.support_id = None
        self.tool_base_mass = None
        self.center_gap_offset = 0.0
        self.reset_robot(self.gripper.max_opening)
        self.center_gap_offset = (self.gripper.gap(self.robot.id) -
                                  self.gripper.max_opening)
        print(f"CALIBRATION pad_center_offset={self.center_gap_offset*1000:.3f}mm",
              flush=True)

    def close(self):
        self._remove_tool()
        if p.isConnected():
            p.disconnect()

    def _remove_tool(self):
        for attr in ("tool_id", "support_id"):
            body = getattr(self, attr)
            if body is not None and p.isConnected():
                try:
                    p.removeBody(body)
                except p.error:
                    pass
            setattr(self, attr, None)
        self.tool_base_mass = None

    def actual_opening(self):
        """垫中心距减去满开几何标定的垫宽偏置，得到内表面开度。"""
        return max(0.0, self.gripper.gap(self.robot.id) - self.center_gap_offset)

    def step(self, command_opening, motor_force):
        self.gripper.hold(
            self.robot.id, self.gripper.opening_to_command(command_opening),
            force=motor_force, max_velocity=0.15)
        for jid, angle in zip(self.robot.arm_controllable_joints, ARM_POSE):
            p.setJointMotorControl2(self.robot.id, jid, p.POSITION_CONTROL, angle,
                                    force=3000, maxVelocity=1.0)
        p.stepSimulation()

    def reset_robot(self, opening):
        self._remove_tool()
        for jid, angle in zip(self.robot.arm_controllable_joints, ARM_POSE):
            p.resetJointState(self.robot.id, jid, angle, targetVelocity=0)
        for _ in range(100):
            self.gripper.reset_joints(
                self.robot.id, self.gripper.opening_to_command(opening))
            for jid, angle in zip(self.robot.arm_controllable_joints, ARM_POSE):
                p.setJointMotorControl2(self.robot.id, jid, p.POSITION_CONTROL, angle,
                                        force=3000, maxVelocity=1.0)
            p.stepSimulation()

    def spawn_tool(self, tool_name, opening, empty, repeat):
        spec = TOOL_SPECS_B[tool_name]
        self.reset_robot(opening)
        pad = self.gripper.pad_midpoint(self.robot.id)
        yaw = math.radians((repeat - 1) * 2.0)
        along_offset = (repeat - 1) * 0.001
        offset = rotate_xy([along_offset, 0.25 if empty else 0.0, 0.0], yaw)
        center = [pad[i] + offset[i] for i in range(3)]
        local_center = tool_center_local(spec)
        rotated_center = rotate_xy(local_center, yaw)
        base_pos = [center[i] - rotated_center[i] for i in range(3)]
        self.tool_id = create_body(spec, base_pos, yaw)
        # 静态工装只用于闭合定位；进入稳定/滑脱观察前恢复原质量。
        self.tool_base_mass = p.getDynamicsInfo(self.tool_id, -1)[0]
        p.changeDynamics(self.tool_id, -1, mass=0)

        z_min = tool_bounds(spec)[2][0]
        support_top = center[2] + z_min - 0.0005
        support_half_y = min(0.002, max(0.0008, spec["width"] * 0.20))
        collision = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[0.11, support_half_y, 0.003])
        self.support_id = p.createMultiBody(
            0, collision, -1,
            [center[0], center[1], support_top - 0.003],
            p.getQuaternionFromEuler([0, 0, yaw]))
        p.changeDynamics(self.support_id, -1, **CFG.table_dynamics())
        for _ in range(80):
            self.step(opening, 50.0)

    def close_gripper(self, tool_name, motor_force):
        spec = TOOL_SPECS_B[tool_name]
        detector = ContactFromOpening(
            tool_width=spec["width"], width_tol=0.006,
            stall_tol=0.004, confirm=CONFIRM_STEPS)
        start_opening = min(self.gripper.max_opening, spec["width"] + 0.030)
        forces = []
        command = start_opening
        for i in range(CLOSE_STEPS + CLOSE_HOLD_STEPS):
            if i < CLOSE_STEPS:
                t = i / float(CLOSE_STEPS - 1)
                command = FINAL_OPENING + (start_opening - FINAL_OPENING) * (1.0 - t)
            else:
                command = FINAL_OPENING
            self.step(command, motor_force)
            opening = self.actual_opening()
            detector.update(command, opening)
            forces.append(self.sensor.grip_force(self.tool_id))
        return {
            "command": command,
            "opening": self.actual_opening(),
            "force": statistics.median(forces[-20:]),
            "contact_pred": detector.contact,
        }

    def tool_pose(self, tool_name):
        base_pos, orientation = p.getBasePositionAndOrientation(self.tool_id)
        center, _ = p.multiplyTransforms(
            base_pos, orientation, tool_center_local(TOOL_SPECS_B[tool_name]),
            [0, 0, 0, 1])
        return center, orientation, self.gripper.pad_midpoint(self.robot.id)

    @staticmethod
    def drift(reference, current):
        center0, orientation0, pad0 = reference
        center, orientation, pad = current
        inverse = p.invertTransform([0, 0, 0], orientation0)[1]
        local = p.multiplyTransforms(
            [0, 0, 0], inverse,
            [pad0[i] - center0[i] for i in range(3)], [0, 0, 0, 1])[0]
        expected_pad = p.multiplyTransforms(
            center, orientation, local, [0, 0, 0, 1])[0]
        return math.sqrt(sum((pad[i] - expected_pad[i]) ** 2 for i in range(3)))

    def observe_stability(self, tool_name, motor_force, release_delta=None):
        """去工装/支撑后先稳定，再保持或主动张爪；只统计扰动后的滑脱。"""
        p.changeDynamics(self.tool_id, -1, mass=self.tool_base_mass)
        if self.support_id is not None:
            p.removeBody(self.support_id)
            self.support_id = None
        for _ in range(UNSUPPORTED_SETTLE_STEPS):
            self.step(FINAL_OPENING, motor_force)

        reference = self.tool_pose(tool_name)
        force_detector = ForceSlipDetector(
            force_drop_ratio=FORCE_DROP_RATIO, confirm=CONFIRM_STEPS)
        sensorless_detector = SensorlessSlipDetector(
            drift_tol=DRIFT_TOL_M, drop_opening_ratio=OPENING_DROP_RATIO,
            confirm=CONFIRM_STEPS)
        forces = []
        max_drift = 0.0

        def observe(command):
            nonlocal max_drift
            self.step(command, motor_force)
            force = self.sensor.grip_force(self.tool_id)
            drift = self.drift(reference, self.tool_pose(tool_name))
            opening = self.actual_opening()
            forces.append(force)
            max_drift = max(max_drift, drift)
            return (force_detector.update(drift=None, grip_force=force),
                    sensorless_detector.update(drift=drift, opening=opening))

        pre_force = pre_sensorless = False
        baseline_steps = SLIP_BASELINE_STEPS if release_delta is not None else 0
        for _ in range(baseline_steps):
            fs, ss = observe(FINAL_OPENING)
            pre_force = pre_force or fs
            pre_sensorless = pre_sensorless or ss
        baseline_force = statistics.median(forces[-20:]) if forces else 0.0

        force_slip = sensorless_slip = False
        if release_delta is None:
            for _ in range(STABLE_STEPS):
                fs, ss = observe(FINAL_OPENING)
                force_slip = force_slip or fs
                sensorless_slip = sensorless_slip or ss
            final_command = FINAL_OPENING
        else:
            start_opening = self.actual_opening()
            final_command = min(self.gripper.max_opening,
                                start_opening + release_delta)
            for i in range(RELEASE_STEPS):
                t = min(1.0, (i + 1) / 60.0)
                command = FINAL_OPENING + (final_command - FINAL_OPENING) * t
                fs, ss = observe(command)
                force_slip = force_slip or fs
                sensorless_slip = sensorless_slip or ss
                if force_slip and sensorless_slip:
                    break

        return {
            "force_slip": force_slip,
            "sensorless_slip": sensorless_slip,
            "pre_force_slip": pre_force,
            "pre_sensorless_slip": pre_sensorless,
            "baseline_force": baseline_force,
            "final_force": statistics.median(forces[-20:]),
            "max_drift": max_drift,
            "final_opening": self.actual_opening(),
            "final_command": final_command,
        }

    def run_trial(self, scenario, tool_name, repeat, motor_force):
        spec = TOOL_SPECS_B[tool_name]
        start_opening = min(self.gripper.max_opening, spec["width"] + 0.030)
        self.spawn_tool(tool_name, start_opening, scenario == "empty", repeat)
        closure = self.close_gripper(tool_name, motor_force)
        closure["contact_truth"] = closure["force"] > FORCE_THRESHOLD_N
        row = {
            "scenario": scenario,
            "tool": tool_name,
            "repeat": repeat,
            "motor_force": motor_force,
            **closure,
        }
        if scenario == "empty":
            print(
                f"TRIAL empty {tool_name} r={repeat} motor={motor_force:.0f} "
                f"cmd={closure['command']*1000:.2f}mm actual={closure['opening']*1000:.2f}mm "
                f"force={closure['force']:.3f}N contact(force/pred)="
                f"{int(closure['contact_truth'])}/{int(closure['contact_pred'])}",
                flush=True)
            return row

        release_delta = None
        if scenario == "slip":
            release_delta = 0.020 + 0.005 * repeat
        stability = self.observe_stability(tool_name, motor_force, release_delta)
        row.update(stability)
        if scenario == "normal":
            print(
                f"TRIAL normal {tool_name} r={repeat} motor={motor_force:.0f} "
                f"cmd={closure['command']*1000:.2f}mm actual={closure['opening']*1000:.2f}mm "
                f"force={closure['force']:.3f}N contact(force/pred)="
                f"{int(closure['contact_truth'])}/{int(closure['contact_pred'])} "
                f"stable_force={stability['final_force']:.3f}N "
                f"drift={stability['max_drift']*1000:.2f}mm slip(force/pred)="
                f"{int(stability['force_slip'])}/{int(stability['sensorless_slip'])}",
                flush=True)
        else:
            valid = (stability["baseline_force"] > FORCE_THRESHOLD_N and
                     not stability["pre_force_slip"])
            row["valid_slip_start"] = valid
            print(
                f"TRIAL slip {tool_name} r={repeat} motor={motor_force:.0f} "
                f"release=+{release_delta*1000:.0f}mm valid_start={int(valid)} "
                f"base_force={stability['baseline_force']:.3f}N "
                f"final_force={stability['final_force']:.3f}N "
                f"actual={stability['final_opening']*1000:.2f}mm "
                f"drift={stability['max_drift']*1000:.2f}mm "
                f"pre_slip(force/pred)={int(stability['pre_force_slip'])}/"
                f"{int(stability['pre_sensorless_slip'])} post_slip(force/pred)="
                f"{int(stability['force_slip'])}/{int(stability['sensorless_slip'])}",
                flush=True)
        return row


def ratio(rows, predicate):
    return (sum(1 for row in rows if predicate(row)), len(rows))


def print_ratio(label, rows, predicate):
    hits, total = ratio(rows, predicate)
    value = 100.0 * hits / total if total else float("nan")
    print(f"METRIC {label}={hits}/{total}={value:.1f}%")
    return hits, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tools", nargs="+", default=["scalpel", "hemostat", "forceps"],
                        choices=sorted(TOOL_SPECS_B))
    parser.add_argument("--repeats", type=int, default=3,
                        help="每器械每场景次数；重复次改变位置、姿态、电机力和松爪量")
    parser.add_argument("--motor-force", type=float, default=50.0,
                        help="闭合位置控制的基准电机力；各重复次为 0.8/1.0/1.2 倍")
    args = parser.parse_args()
    if args.repeats < 1 or args.repeats > 3:
        parser.error("--repeats 取 1..3（内置三组受控扰动）")

    print("CONFIG backend=DIRECT grasp_constraint=none force_control=none "
          "fixture=static_tool_during_closure_then_dynamic "
          f"tools={','.join(args.tools)} repeats={args.repeats} "
          f"force_threshold={FORCE_THRESHOLD_N}N force_drop_ratio={FORCE_DROP_RATIO} "
          "contact(width_tol=6mm,stall_tol=4mm,confirm=3) "
          "sensorless_slip(drift=6mm,opening_ratio=0.6,confirm=3) "
          "actual_opening=calibrated_pad_center_gap", flush=True)
    experiment = Experiment()
    rows = []
    try:
        for scenario in ("normal", "empty", "slip"):
            for tool_name in args.tools:
                for repeat in range(args.repeats):
                    scale = (0.8, 1.0, 1.2)[repeat]
                    rows.append(experiment.run_trial(
                        scenario, tool_name, repeat, args.motor_force * scale))
    finally:
        experiment.close()

    normal = [r for r in rows if r["scenario"] == "normal"]
    empty = [r for r in rows if r["scenario"] == "empty"]
    slip = [r for r in rows if r["scenario"] == "slip"]
    contact = normal + empty
    stable = [r for r in normal if not r["force_slip"]]
    true_slips = [r for r in slip if r["force_slip"]]
    valid_slips = [r for r in slip if r.get("valid_slip_start", False)]

    print("SUMMARY_BEGIN")
    print_ratio("normal_contact_agreement", normal,
                lambda r: r["contact_truth"] == r["contact_pred"])
    print_ratio("empty_contact_agreement", empty,
                lambda r: r["contact_truth"] == r["contact_pred"])
    print_ratio("contact_accuracy", contact,
                lambda r: r["contact_truth"] == r["contact_pred"])
    print_ratio("contact_false_positive_on_empty",
                [r for r in empty if not r["contact_truth"]],
                lambda r: r["contact_pred"])
    print_ratio("slip_scenario_agreement", slip,
                lambda r: r["force_slip"] == r["sensorless_slip"])
    print_ratio("slip_detection_on_force_truth", true_slips,
                lambda r: r["sensorless_slip"])
    print_ratio("slip_false_positive_on_stable", stable,
                lambda r: r["sensorless_slip"])
    print_ratio("valid_slip_start", slip, lambda r: r.get("valid_slip_start", False))
    print(f"COUNTS normal={len(normal)} empty={len(empty)} slip={len(slip)} "
          f"force_positive_slip={len(true_slips)} stable_normal={len(stable)} "
          f"valid_slip={len(valid_slips)}")
    print("SUMMARY_END")
    return 0


if __name__ == "__main__":
    sys.exit(main())
