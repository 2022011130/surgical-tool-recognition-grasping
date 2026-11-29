# -*- coding: utf-8 -*-
"""PiPER 迁移仿真验证（离线，PyBullet DIRECT，不连 CAN/真机）。

目的：在上真机前，用 urdf/piper.urdf 验证
  1) 正运动学正确性（物理零位 FK 对照手册真值）；
  2) 抓取工作区可达性（**遵守物理关节限位**的 IK + 残差判定）；
  3) UR5 仿真抓取姿态 -> PiPER 末端姿态 的重定向。

为什么不用 pybullet.calculateInverseKinematics：实测（2026-11-29）它**不强制
关节限位**——把 J1 限位收窄到 ±20°，它仍返回 J1=180° 的后向解。真机若直接采用
该解会命令机械臂到超限位姿。因此这里自写"阻尼最小二乘 + 每步硬钳制到物理限位
+ 多种子"的数值 IK，保证输出解一定落在手册物理限位内。

坐标/角度约定见 core.robot.Piper6DoF：URDF 关节角 q = DH offset + 手册物理角。
"""
import math

import numpy as np
import pybullet as p

from core.robot import Piper6DoF

__all__ = ["PiperSim"]


def _rotvec(R):
    """旋转矩阵 -> 轴角向量（姿态误差用）。"""
    R = np.asarray(R, dtype=float)
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    ang = math.acos(c)
    if ang < 1e-9:
        return np.zeros(3)
    s = math.sin(ang)
    if abs(s) < 1e-9:
        # 近 180° 时退化为轴向近似，避免除零
        return ang * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0],
                               R[1, 0] - R[0, 1]]) / 2.0
    return ang / (2.0 * s) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0],
                                       R[1, 0] - R[0, 1]])


class PiperSim(object):
    """轻量 PiPER 运动学验证封装。调用前需已 p.connect(p.DIRECT)。"""

    def __init__(self, base_pos=(0, 0.5, 0), base_ori=(0, 0, 0)):
        self.robot = Piper6DoF(pos=base_pos, ori=base_ori)
        self.robot.load()
        self.id = self.robot.id
        self.eef = self.robot.eef_id
        self.base_pos = np.asarray(base_pos, dtype=float)
        self._lo = np.asarray(self.robot.arm_lower_limits, dtype=float)
        self._hi = np.asarray(self.robot.arm_upper_limits, dtype=float)

    # ---- 正运动学 ----
    def fk(self, q):
        """设置臂 6 关节角并返回末端 (pos, quat)。q 为 URDF 关节角（前 6 个）。"""
        for jid, val in zip(self.robot.arm_controllable_joints, q):
            p.resetJointState(self.id, jid, float(val), targetVelocity=0)
        ls = p.getLinkState(self.id, self.eef)
        return np.asarray(ls[0], dtype=float), np.asarray(ls[1], dtype=float)

    def ee_pos_at_physical_zero(self):
        """物理零位（手册角全 0）对应末端位置（相对基座系，米）。"""
        pos, _ = self.fk(list(self.robot.DH_OFFSETS))
        return pos - self.base_pos

    # ---- 带硬限位的数值 IK ----
    def _jacobian_arm(self):
        r = self.robot
        states = p.getJointStates(self.id, r.controllable_joints)
        qpos = [s[0] for s in states]
        zeros = [0.0] * len(qpos)
        jt, jr = p.calculateJacobian(self.id, self.eef, [0, 0, 0],
                                     qpos, zeros, zeros)
        J = np.vstack([np.asarray(jt, dtype=float),
                       np.asarray(jr, dtype=float)])
        return J[:, :r.arm_num_dofs]

    def _default_seeds(self):
        r = self.robot
        mid = r.physical_q_to_urdf(
            [(a + b) / 2.0 for a, b in zip(r.PHYSICAL_LOWER, r.PHYSICAL_UPPER)])
        forward = r.physical_q_to_urdf(
            [0.0, math.radians(60), math.radians(-60), 0.0, math.radians(60), 0.0])
        return [r.init_q(), list(r.DH_OFFSETS), forward, mid]

    def ik(self, pos, orn_rpy, seed=None, pos_tol=0.003, rot_tol=0.03,
           max_iter=160, damping=0.05, step=0.5):
        """带硬限位的数值 IK。返回 (q, fk_err_m, limits_ok)。

        每步把关节角钳制到物理限位（q 空间），故 limits_ok 恒为 True；
        fk_err_m 是最终位置残差，调用方据此判可达性。
        """
        pos = np.asarray(pos, dtype=float)
        target_R = np.asarray(
            p.getMatrixFromQuaternion(p.getQuaternionFromEuler(list(orn_rpy))),
            dtype=float).reshape(3, 3)
        seeds = [list(seed)] if seed is not None else self._default_seeds()
        best_q, best_err, best_ok = None, float("inf"), False
        for s0 in seeds:
            q = np.clip(np.asarray(s0, dtype=float)[:6], self._lo, self._hi)
            for _ in range(max_iter):
                fk_pos, fk_quat = self.fk(q)
                e_pos = pos - fk_pos
                Rc = np.asarray(p.getMatrixFromQuaternion(fk_quat),
                                dtype=float).reshape(3, 3)
                e_rot = _rotvec(target_R @ Rc.T)
                if np.linalg.norm(e_pos) < pos_tol and np.linalg.norm(e_rot) < rot_tol:
                    break
                J = self._jacobian_arm()
                err = np.concatenate([e_pos, e_rot])
                dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), err)
                dq = np.clip(dq, -0.25, 0.25)
                q = np.clip(q + step * dq, self._lo, self._hi)
            fk_pos, _ = self.fk(q)
            err = float(np.linalg.norm(fk_pos - pos))
            phys = self.robot.urdf_q_to_physical(list(q))
            ok, _ = self.robot.check_physical_limits(phys)
            if err < best_err:
                best_q, best_err, best_ok = list(q), err, ok
            if err < pos_tol and ok:
                break
        return best_q, best_err, best_ok

    def reachable(self, pos, orn_rpy, pos_tol=0.005):
        """目标位姿是否可达（限位内 IK 收敛、FK 残差 < pos_tol）。"""
        _, err, ok = self.ik(pos, orn_rpy, pos_tol=pos_tol)
        return bool(err < pos_tol and ok)

    # ---- UR5 -> PiPER 姿态重定向 ----
    def retarget_grasp_orn(self, ur5_rpy):
        """把 UR5 抓取姿态 (roll, pitch, yaw) 重定向为 PiPER 末端 RPY。"""
        return self.robot.grasp_orn(*ur5_rpy)

    def retarget_reachable(self, pos, ur5_rpy, pos_tol=0.005):
        """UR5 抓取目标（位置 + UR5 姿态）重定向到 PiPER 后是否可达。"""
        return self.reachable(pos, self.retarget_grasp_orn(ur5_rpy), pos_tol)


def selftest():
    """离线自测：FK 零位真值 + 可达/不可达 + 重定向。"""
    if not p.isConnected():
        p.connect(p.DIRECT)
    sim = PiperSim()
    zero = sim.ee_pos_at_physical_zero()
    expect = np.array([0.056128, 0.0, 0.213266])  # 手册真值（米）
    fk_err_mm = float(np.linalg.norm(zero - expect) * 1000.0)
    print(f"[selftest] 物理零位 FK 误差 = {fk_err_mm:.4f} mm（期望 < 0.01 mm）")

    home = sim.base_pos + np.array([0.30, 0.0, 0.25])
    ur5_orn = [math.pi, math.pi / 2, 0.0]
    ok_near = sim.retarget_reachable(home, ur5_orn)
    far = sim.base_pos + np.array([2.0, 0.0, 0.25])
    ok_far = sim.reachable(far, [math.pi, 0.0, 0.0])
    print(f"[selftest] 工作区内点可达={ok_near}（期望 True）；"
          f"2m 远点可达={ok_far}（期望 False）")

    ok = fk_err_mm < 0.01 and ok_near and not ok_far
    print("[selftest] " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(selftest())
