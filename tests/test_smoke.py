# -*- coding: utf-8 -*-
"""主链路冒烟测试（不跑完整抓取，只校验数学/接口契约）。

用法：
  python -m unittest discover -s tests -v
装了 pytest 的环境也可以：pytest tests -q
"""
import json
import math
import os
import sys
import tempfile
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pybullet as p

from core import backend
from core import camera
import demo_grasp as dg
from core import grasp_api
from core import grasp_net as gn
from core import perception
from core.piper_can import PiperState
from core.piper_driver import PiperDriver
from core import real_data
from core import run_logger
from core.robot import Piper6DoF
from core import safety
from core import seg_net
from core import tool_model
from core import vla


def setUpModule():
    p.connect(p.DIRECT)


def tearDownModule():
    p.disconnect()


class TestCalibrationTable(unittest.TestCase):
    def test_samples_valid(self):
        for tool in ("scalpel", "hemostat", "forceps"):
            rows = dg._calib_samples(tool)
            self.assertTrue(rows, f"{tool} 标定表为空")
            for s, q in rows:
                self.assertGreaterEqual(s, 0.0)
                self.assertLessEqual(s, 1.0)
                self.assertGreaterEqual(q, 0.0)
                self.assertLessEqual(q, 1.0)

    def test_safe_shift_within_limits(self):
        rows = dg._calib_samples("hemostat")
        length, half_safe = 0.12, 0.04
        for along in (-0.06, -0.02, 0.0, 0.02, 0.06):
            out = dg._calib_safe_shift(along, length, rows, half_safe)
            self.assertLessEqual(abs(out), half_safe + 1e-9)

    def test_prior_compresses_bad_region(self):
        mask = np.zeros((perception.IMG_H, perception.IMG_W), bool)
        mask[200:260, 300:420] = True
        pr = {"mask": mask}
        rows = dg._calib_samples("hemostat")
        prior = dg._make_calib_prior(pr, rows)
        self.assertIsNotNone(prior)
        yy, xx = np.nonzero(mask)
        vals = prior(xx.astype(np.float32) - gn.CROP_X0,
                     yy.astype(np.float32) - gn.CROP_Y0)
        self.assertTrue(np.all(vals >= 0.15 - 1e-6))
        self.assertTrue(np.all(vals <= 1.0 + 1e-6))
        self.assertLess(float(vals.min()), float(vals.max()))


class TestGraspNetMath(unittest.TestCase):
    def test_preprocess_shape(self):
        depth = np.full((perception.IMG_H, perception.IMG_W), 1.0, np.float32)
        out = gn.preprocess_depth(depth)
        self.assertEqual(out.shape, (1, gn.NET_H, gn.NET_W))

    def test_split_output_ranges(self):
        import torch
        raw = torch.zeros(1, 4, 8, 8)
        q, c, s, w = gn.split_output(raw)
        self.assertTrue(float(q.min()) >= 0.0 and float(q.max()) <= 1.0)
        self.assertTrue(float(w.min()) >= 0.0 and float(w.max()) <= gn.WIDTH_MAX)
        self.assertTrue(float(c.abs().max()) <= 1.0)

    def test_infer_candidates_returns_descending_scores(self):
        model = gn.GraspNet()
        model.eval()
        depth = np.full((perception.IMG_H, perception.IMG_W), 1.0, np.float32)
        mask = np.zeros((perception.IMG_H, perception.IMG_W), bool)
        mask[gn.CROP_Y0:gn.CROP_Y0 + gn.NET_H, gn.CROP_X0:gn.CROP_X0 + gn.NET_W] = True
        cands = gn.infer_candidates(model, depth, mask, topk=3)
        self.assertTrue(cands)
        scores = [c[4] for c in cands]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for u, v, yaw, width, score in cands:
            self.assertTrue(0 <= u < perception.IMG_W)
            self.assertTrue(0 <= v < perception.IMG_H)
            self.assertTrue(math.isfinite(yaw))


class TestCameraConfig(unittest.TestCase):
    """相机参数外部化后，默认值必须与原硬编码逐位一致。"""

    def test_defaults_match_hardcoded(self):
        self.assertEqual(camera.EYE, [0.72, 0.50, 1.10])
        self.assertEqual(camera.TARGET, [0.50, 0.50, 0.15])
        self.assertEqual(camera.UP, [0.0, 1.0, 0.0])
        self.assertEqual(camera.FOV_Y, 55.0)
        self.assertEqual((camera.WIDTH, camera.HEIGHT), (640, 480))
        self.assertEqual((camera.NEAR, camera.FAR), (0.05, 3.0))
        # 数组类型保持 list（与在线渲染接口一致）
        self.assertIsInstance(camera.EYE, list)
        self.assertIsInstance(camera.TARGET, list)
        self.assertIsInstance(camera.UP, list)
        # 仿真相关参数保持默认；fx/fy/cx/cy 是接入真实相机用的实测值，
        # 仿真渲染与反投影都不读它们（见 test_sim_ignores_configured_principal_point）。
        self.assertEqual((camera.K1, camera.K2), (0.0, 0.0))
        # perception 顶层常量取自 camera
        self.assertEqual(perception.CAM_EYE, [0.72, 0.50, 1.10])
        self.assertEqual(perception.CAM_TARGET, [0.50, 0.50, 0.15])
        self.assertEqual(perception.CAM_UP, [0.0, 1.0, 0.0])
        self.assertEqual(perception.FOV_Y, 55.0)
        self.assertEqual((perception.IMG_W, perception.IMG_H), (640, 480))
        self.assertEqual((perception.NEAR, perception.FAR), (0.05, 3.0))

    def test_focal_matches_fov(self):
        """仿真焦距必须由 fov_y 推算，不能读配置里的真实相机 fx。"""
        expect = (perception.IMG_H / 2.0) / math.tan(math.radians(perception.FOV_Y / 2.0))
        fpx, fpy = perception._focal()
        self.assertAlmostEqual(fpx, expect, places=12)
        self.assertAlmostEqual(fpy, expect, places=12)

    def test_sim_ignores_configured_principal_point(self):
        """仿真渲染的主点恒在图像中心：配置里填 cx/cy 不得影响仿真反投影。

        否则一旦把真实相机实测内参写进 camera.json，仿真"渲染用 fov_y、
        反投影用 cx/cy"就会整体错位。
        """
        old_cx, old_cy = camera.CX, camera.CY
        camera.CX, camera.CY = 300.0, 200.0
        try:
            eye, _, _, fwd = perception._cam_basis()
            actual = perception.backproject(
                np.array([perception.IMG_W / 2.0]),
                np.array([perception.IMG_H / 2.0]),
                np.array([1.0]))[0]
            np.testing.assert_allclose(actual, eye + fwd, atol=1e-9)
        finally:
            camera.CX, camera.CY = old_cx, old_cy

    def test_real_camera_uses_configured_intrinsics(self):
        """接入真实相机后，主点/焦距改用配置里的实测值。"""
        old_cx, old_cy = camera.CX, camera.CY
        camera.CX, camera.CY = 300.0, 200.0
        eye, right, up, fwd = perception._cam_basis()
        rotation = np.column_stack([right, up, fwd])
        perception.set_source(lambda: None)
        try:
            perception.set_extrinsics(rotation, eye)
            expected = eye + fwd
            actual = perception.backproject(
                np.array([300.0]), np.array([200.0]), np.array([1.0]))[0]
            np.testing.assert_allclose(actual, expected, atol=1e-9)

            u, v, depth = perception.project(actual[None])
            np.testing.assert_allclose([u[0], v[0], depth[0]], [300.0, 200.0, 1.0], atol=1e-9)
            np.testing.assert_allclose(camera.intrinsics()[:2, 2], [300.0, 200.0])

            z_plane = 0.17
            plane_point = gn._plane_point(np.array([300.0]), np.array([200.0]), z_plane)[0]
            scale = (z_plane - eye[2]) / fwd[2]
            np.testing.assert_allclose(plane_point, eye + fwd * scale, atol=1e-9)
        finally:
            perception.clear_source()
            camera.CX, camera.CY = old_cx, old_cy

    def test_real_camera_requires_extrinsics(self):
        """启用真实相机但没给外参时必须报错，而不是拿仿真相机位姿硬算。"""
        perception.set_source(lambda: None)
        try:
            with self.assertRaises(RuntimeError):
                perception._cam_basis()
        finally:
            perception.clear_source()


class TestGripperContract(unittest.TestCase):
    def test_opening_roundtrip(self):
        g = grasp_api.Robotiq85Gripper()
        for opening in (0.005, 0.01, 0.02, 0.04):
            cmd = g.opening_to_command(opening)
            back = g.command_to_opening(cmd)
            self.assertAlmostEqual(back, opening, places=4)

    def test_opening_monotonic(self):
        g = grasp_api.Robotiq85Gripper()
        cmds = [g.opening_to_command(x) for x in (0.005, 0.015, 0.03)]
        self.assertEqual(cmds, sorted(cmds))


class TestGeometryContract(unittest.TestCase):
    def test_tool_center_finite(self):
        for tool in ("scalpel", "hemostat", "forceps"):
            c = dg.get_tool_center_local(tool)
            self.assertEqual(c.shape, (3,))
            self.assertTrue(np.all(np.isfinite(c)))

    def test_tool_com_inside_bounds(self):
        for tool in ("scalpel", "hemostat", "forceps"):
            spec = dg.TOOL_SPECS[tool]
            (x0, x1), (y0, y1), (z0, z1) = tool_model.tool_bounds(spec)
            c = tool_model.tool_com_local(spec)
            self.assertTrue(x0 - 1e-9 <= c[0] <= x1 + 1e-9)
            self.assertTrue(y0 - 1e-9 <= c[1] <= y1 + 1e-9)
            self.assertTrue(z0 - 1e-9 <= c[2] <= z1 + 1e-9)
            s = tool_model.tool_com_norm(spec)
            self.assertGreaterEqual(s, 0.0)
            self.assertLessEqual(s, 1.0)

    def test_tool_com_is_mass_weighted(self):
        spec = {"mass": 0.1, "parts": [
            {"type": "box", "half": [0.02, 0.005, 0.005], "pos": [0.0, 0.0, 0.0]},
            {"type": "box", "half": [0.02, 0.005, 0.005], "pos": [0.20, 0.0, 0.0]},
        ]}
        # 两个等体积部件：质心在两者中心之间
        self.assertAlmostEqual(tool_model.tool_com_local(spec)[0], 0.10, places=6)
        # 第二件体积变为 3 倍：质心应偏向它
        spec["parts"][1]["half"] = [0.06, 0.005, 0.005]
        self.assertAlmostEqual(tool_model.tool_com_local(spec)[0], 0.15, places=6)

    def test_backproject_project_roundtrip(self):
        u = np.array([320.0, 400.0])
        v = np.array([240.0, 300.0])
        d = np.array([1.0, 1.1])
        world = perception.backproject(u, v, d)
        u2, v2, d2 = perception.project(world)
        self.assertLess(float(np.max(np.abs(u2 - u))), 1.0)
        self.assertLess(float(np.max(np.abs(v2 - v))), 1.0)
        self.assertLess(float(np.max(np.abs(d2 - d))), 0.01)

    def test_specs_positive(self):
        for tool in ("scalpel", "hemostat", "forceps"):
            spec = dg.TOOL_SPECS[tool]
            self.assertGreater(spec["width"], 0)
            self.assertGreater(spec["height"], 0)
            self.assertTrue(tool_model.TOOL_SPECS_B[tool]["parts"])


class TestGraspAcceptance(unittest.TestCase):
    def test_pure_physical_requires_closure_and_no_slip(self):
        self.assertEqual(dg._classify_grasp_result(True, False, True, False)[0],
                         "PURE_PHYSICAL")
        self.assertEqual(dg._classify_grasp_result(True, False, False, False)[0],
                         "FAIL_NO_CONTACT")
        self.assertEqual(dg._classify_grasp_result(True, False, True, True)[0],
                         "FAIL_SLIP")
        self.assertEqual(dg._classify_grasp_result(True, True, True, False)[0],
                         "CONSTRAINT_RESCUE")


class TestRobotControl(unittest.TestCase):
    HOME = [0, -1.57, 1.57, -1.57, -1.57, 0]

    def setUp(self):
        self.robot = dg.UR5Robotiq85((0, 0.5, 0), (0, 0, 0))
        self.robot.load()
        for jid, angle in zip(self.robot.arm_controllable_joints, self.HOME):
            p.resetJointState(self.robot.id, jid, angle, targetVelocity=0)
        p.stepSimulation()

    def tearDown(self):
        p.removeBody(self.robot.id)

    def test_unreachable_ik_returns_none_and_restores_state(self):
        before = [p.getJointState(self.robot.id, j)[0]
                  for j in self.robot.arm_controllable_joints]
        result = dg.ik_solve_simple(self.robot, [5.0, 5.0, 5.0], [math.pi, 0, 0])
        self.assertIsNone(result)
        after = [p.getJointState(self.robot.id, j)[0]
                 for j in self.robot.arm_controllable_joints]
        np.testing.assert_allclose(after, before, atol=1e-9)

    def test_current_pose_ik_is_accepted(self):
        state = p.getLinkState(self.robot.id, self.robot.eef_id,
                               computeForwardKinematics=1)
        orn = p.getEulerFromQuaternion(state[1])
        result = dg.ik_solve_simple(self.robot, state[0], orn)
        self.assertIsNotNone(result)
        for angle, lo, hi in zip(result, self.robot.arm_lower_limits,
                                 self.robot.arm_upper_limits):
            self.assertGreaterEqual(angle, lo - 1e-3)
            self.assertLessEqual(angle, hi + 1e-3)

    def test_grasp_approach_ik_is_accepted(self):
        result = dg.ik_solve_simple(self.robot, [0.50, 0.50, 0.55],
                                    [math.pi, math.pi / 2, 0.0])
        self.assertIsNotNone(result)

    def test_reset_motion_uses_effective_joint_speed(self):
        limits = safety.SafetyLimits()
        limits.enabled = True
        limits.max_joint_speed = 0.01
        previous_safety = dg.SAFETY
        dg.SAFETY = safety.SafetyMonitor(limits)
        target = list(self.HOME)
        target[1] += 0.1
        try:
            with self.assertRaises(dg.SafetyStop) as caught:
                dg.step_to_joints(self.robot, target, self.robot.gripper_range[1])
            self.assertIn("关节速度", str(caught.exception))
        finally:
            dg.SAFETY = previous_safety


class TestPiperTrajectory(unittest.TestCase):
    """真机关节插值：必须连续且准确到达目标，不接触硬件。"""

    def test_trapezoid_endpoints_and_continuity(self):
        for steps in (1, 2, 3, 30, 300):
            values = [PiperDriver._trapezoid_t(k, steps)
                      for k in range(steps + 1)]
            self.assertAlmostEqual(values[0], 0.0, places=12)
            self.assertAlmostEqual(values[-1], 1.0, places=12)
            self.assertTrue(all(b >= a - 1e-12
                                for a, b in zip(values, values[1:])))
            if steps >= 30:
                max_jump = max(b - a for a, b in zip(values, values[1:]))
                self.assertLessEqual(max_jump, 2.0 / steps + 1e-12)

    def test_limit_tolerance_accepts_calibrated_zero(self):
        """实测零位 J2≈-2°、J3≈+2° 压在手册边界上，回零目标不能被拒。"""
        PiperDriver._check_limits([-0.02, -2.0, 2.3, 0.6, 20.9, 0.5])
        PiperDriver._check_limits([0.0] * 6)

    def test_limit_rejects_far_out_of_range(self):
        for goal in ([0, -10.0, 0, 0, 0, 0], [200.0, 0, 0, 0, 0, 0],
                     [0, 0, 0, 0, 90.0, 0]):
            with self.assertRaises(Exception):
                PiperDriver._check_limits(goal)

    def test_feedback_frames_ignore_foreign_ids(self):
        """其它设备的帧不能掩盖关节反馈中断。"""
        from core.piper_can import PiperState
        state = PiperState()
        state.update(0x2A1, bytes(8))
        state.update(0x1C0, bytes(8))
        self.assertEqual(state.frames, 2)
        self.assertEqual(state.feedback_frames, 1)


class TestRealDataSchema(unittest.TestCase):
    """真实相机数据 schema：落盘/读取/校验必须闭环。"""

    def test_roundtrip(self):
        rgb = np.zeros((48, 64, 3), np.uint8)
        rgb[..., 0] = 200
        depth = np.full((48, 64), 1.0, np.float32)
        mask = np.zeros((48, 64), np.uint8)
        mask[10:20, 10:30] = 1
        pose = np.eye(4, dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "sub", "frame.npz")
            real_data.save_frame(path, rgb, depth, mask, pose=pose, meta={"session": "t"})
            fr = real_data.load_frame(path)
        np.testing.assert_array_equal(fr["rgb"], rgb)
        np.testing.assert_array_equal(fr["depth"], depth)
        np.testing.assert_array_equal(fr["mask"], mask)
        np.testing.assert_allclose(fr["pose"], pose)
        self.assertEqual(fr["meta"]["schema_version"], real_data.SCHEMA_VERSION)
        self.assertEqual(fr["meta"]["session"], "t")

    def test_reject_invalid_frames(self):
        rgb = np.zeros((8, 8, 3), np.uint8)
        depth = np.zeros((8, 8), np.float32)
        mask = np.zeros((8, 8), np.uint8)
        with self.assertRaises(ValueError):
            real_data.validate_frame(rgb, depth.astype(np.float64), mask)
        with self.assertRaises(ValueError):
            real_data.validate_frame(rgb, depth, np.zeros((7, 8), np.uint8))
        with self.assertRaises(ValueError):
            real_data.validate_frame(rgb, depth, mask + 4)
        with self.assertRaises(ValueError):
            real_data.validate_frame(rgb, depth, mask, pose=np.eye(3))


class TestSafety(unittest.TestCase):
    """安全约束层：默认关闭放行，各单项超限可被识别。"""

    SAFETY_KEYS = ("SAFETY_ENABLE", "SAFETY_MAX_GRIP_FORCE", "SAFETY_MAX_CONTACT_FORCE",
                   "SAFETY_MAX_JOINT_SPEED", "SAFETY_Z_MIN")

    def _monitor(self, **env):
        """临时设置环境变量后实例化（阈值在实例化时读取）。"""
        old = {k: os.environ.get(k) for k in self.SAFETY_KEYS}
        try:
            for k in self.SAFETY_KEYS:
                os.environ.pop(k, None)
            os.environ.update({k: str(v) for k, v in env.items()})
            return safety.SafetyMonitor()
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_default_allows_everything(self):
        m = self._monitor()
        self.assertFalse(m.enabled)
        self.assertEqual(m.check_grip(1e6), (True, ""))
        self.assertEqual(m.check(dict(joint_speeds=[1e3], ee_z=-1.0,
                                      contact_forces=[1e4], target_forces=[1e4])),
                         (True, ""))

    def test_grip_force_limit(self):
        m = self._monitor(SAFETY_ENABLE=1, SAFETY_MAX_GRIP_FORCE=40)
        ok, reason = m.check_grip(52.3)
        self.assertFalse(ok)
        self.assertIn("夹持力", reason)
        self.assertIn("40", reason)
        self.assertTrue(m.check_grip(10.0)[0])

    def test_joint_speed_limit(self):
        m = self._monitor(SAFETY_ENABLE=1, SAFETY_MAX_JOINT_SPEED=6.0)
        ok, reason = m.check(dict(joint_speeds=[0.1, 8.0]))
        self.assertFalse(ok)
        self.assertIn("关节速度", reason)
        self.assertTrue(m.check(dict(joint_speeds=[0.1, 5.9]))[0])

    def test_min_height_limit(self):
        m = self._monitor(SAFETY_ENABLE=1, SAFETY_Z_MIN=0.02)
        ok, reason = m.check(dict(ee_z=0.01))
        self.assertFalse(ok)
        self.assertIn("末端高度", reason)
        self.assertTrue(m.check(dict(ee_z=0.2))[0])


class TestPerceptionShaft(unittest.TestCase):
    """perception 掩码质心→钳杆中点修正的纯函数 _best_shaft_da。"""

    @staticmethod
    def _scan(width_fn, half=0.040, step=0.002):
        out = []
        da = -half
        while da <= half + 1e-9:
            out.append((round(da, 6), width_fn(da)))
            da += step
        return out

    def test_hemostat_rings_pull_centroid(self):
        # 止血钳：da≤0 一侧钳杆宽 8mm，da>0 一侧环柄宽 30mm；
        # 掩码质心落在 da=0（交界处），应取钳杆段中点 da≈-0.019。
        def w(da):
            if da <= 0.001:
                return 0.008
            if da <= 0.020:
                return 0.008 + (da - 0.001) * 1.1   # 8→30mm 过渡
            return 0.030
        da_best = dg._best_shaft_da(self._scan(w), nom_width=0.008)
        self.assertIsNotNone(da_best)
        self.assertAlmostEqual(da_best, -0.019, delta=0.004)
        self.assertLess(da_best, 0.0)

    def test_uniform_tool_no_shift(self):
        # 手术刀/镊子宽度均匀：最长段中点即质心 da=0，不移动。
        da_best = dg._best_shaft_da(self._scan(lambda da: 0.010), nom_width=0.010)
        self.assertIsNotNone(da_best)
        self.assertAlmostEqual(da_best, 0.0, delta=0.002)

    def test_all_too_wide_falls_back(self):
        # 全程过宽无钳杆段 → None，调用方回退到掩码质心。
        self.assertIsNone(dg._best_shaft_da(self._scan(lambda da: 0.030),
                                            nom_width=0.008))

    def test_short_run_excluded(self):
        # 匹配段过短（<16mm）→ None，避免移到小特征上。
        scan = [(0.0, 0.008), (0.002, 0.008), (0.004, 0.008)]
        self.assertIsNone(dg._best_shaft_da(scan, nom_width=0.008))

    def test_tie_prefers_centroid(self):
        # 两段等长（各 10 采样），取离质心近者：B 段 mid=+0.013 优于 A 段 -0.031。
        scan = []
        da = -0.040
        while da <= 0.040 + 1e-9:
            match = (-0.040 <= da <= -0.022) or (0.004 <= da <= 0.022)
            scan.append((round(da, 6), 0.008 if match else None))
            da += 0.002
        da_best = dg._best_shaft_da(scan, nom_width=0.008)
        self.assertIsNotNone(da_best)
        self.assertAlmostEqual(da_best, 0.013, delta=0.002)

    def test_centroid_well_inside_no_shift(self):
        # 钳杆段 [-30,+50]mm 不对称（中点 +10mm），但质心 da=0 两侧都
        # 留有 >= 10mm 均匀杆身 → 保持质心(0)。中位数质心天然偏向点云最密
        # 的实心杆身，强行移到段中点可能落到远端双瓣投影区反而失稳。
        scan = []
        da = -0.040
        while da <= 0.050 + 1e-9:
            match = -0.030 <= da <= 0.050
            scan.append((round(da, 6), 0.008 if match else None))
            da += 0.002
        da_best = dg._best_shaft_da(scan, nom_width=0.008)
        self.assertIsNotNone(da_best)
        self.assertAlmostEqual(da_best, 0.0, delta=1e-9)

    def test_hemostat_boundary_centroid_pulled_to_mid(self):
        # 止血钳典型情形：da<0 环柄(30mm)、da>=0 钳杆(8mm)，质心 da=0
        # 贴在杆/环交界。钳杆段 [0,+40]mm 中点 +20mm → 应拉回到 +20mm，
        # 使垫片不搭到环柄。
        scan = []
        da = -0.040
        while da <= 0.040 + 1e-9:
            w = 0.030 if da < -0.001 else 0.008
            scan.append((round(da, 6), w))
            da += 0.002
        da_best = dg._best_shaft_da(scan, nom_width=0.008)
        self.assertIsNotNone(da_best)
        self.assertAlmostEqual(da_best, 0.020, delta=0.002)

    def test_centroid_outside_run_shifts_to_mid(self):
        # 质心不在钳杆段上（段 [+20,+50]mm），必须回移到段中点 +35mm。
        scan = []
        da = -0.010
        while da <= 0.060 + 1e-9:
            match = 0.020 <= da <= 0.050
            scan.append((round(da, 6), 0.008 if match else None))
            da += 0.002
        da_best = dg._best_shaft_da(scan, nom_width=0.008)
        self.assertIsNotNone(da_best)
        self.assertAlmostEqual(da_best, 0.035, delta=0.002)


class ReleaseGripperTest(unittest.TestCase):
    """失败/中止后的夹爪软停接线。

    真机后端独有 stop_gripper()（保持开度、effort 归零）；仿真后端没有该
    能力，_release_gripper 必须静默跳过，不能影响仿真抓取流程。
    """

    def test_sim_backend_is_noop(self):
        prev = dg.BACKEND
        try:
            dg.BACKEND = None
            dg._release_gripper(object())      # 不应抛异常
            self.assertFalse(dg.BACKEND.is_real)
            self.assertFalse(hasattr(dg.BACKEND, "stop_gripper"))
        finally:
            dg.BACKEND = prev

    def test_real_backend_exposes_stop_gripper(self):
        self.assertTrue(hasattr(dg.backend_mod.RealBackend, "stop_gripper"))


class _FakePiperDriver(object):
    """PiperDriver 的最小替身：只实现 RealBackend 用到的接口，不碰 CAN。"""

    def __init__(self, joints_deg=None, gripper_mm=10.0, gripper_torque=0.0):
        self.state = PiperState()
        self.state.joints = list(joints_deg or [0.0] * 6)
        self.state.gripper_mm = gripper_mm
        self.state.gripper_torque = gripper_torque
        self.stop_check = None
        self._stopped = False
        self.calls = []

    def read(self, settle=0.15):
        self.calls.append(("read", settle))
        return self.state

    def move_joints(self, target_deg, speed=None, hold=0.35, refresh=True):
        self.calls.append(("move_joints", list(target_deg)))
        self.state.joints = list(target_deg)
        return self.state

    def tick(self, joints_deg, angle_mm, state, dt=1 / 240.0, effort_nm=1.0):
        self.calls.append(("tick", list(joints_deg), angle_mm))
        return state

    def command_gripper(self, angle_mm, effort_nm=1.0):
        self.calls.append(("command_gripper", angle_mm))

    def set_gripper(self, angle_mm, effort_nm=1.0, hold=0.05, timeout=None):
        self.calls.append(("set_gripper", angle_mm))
        self.state.gripper_mm = angle_mm
        return self.state

    def stop_gripper(self):
        self.calls.append(("stop_gripper",))
        self.state.gripper_torque = 0.0
        return self.state

    def request_stop(self):
        self._stopped = True

    def clear_stop(self):
        self._stopped = False

    def is_stopped(self):
        return self._stopped

    def _poll_stop(self):
        return self._stopped

    def estop(self):
        self.calls.append(("estop",))
        self._stopped = True


class TestRealBackendSafety(unittest.TestCase):
    """真机后端安全门：无环境开关不得构造，末端 Z 预检必须在下发前拦截。"""

    ENV_KEY = "REAL_GRASP_ENABLE"

    def setUp(self):
        self._old_env = os.environ.get(self.ENV_KEY)
        os.environ.pop(self.ENV_KEY, None)
        self.driver = _FakePiperDriver()
        self.robot = None

    def tearDown(self):
        if self.robot is not None:
            p.removeBody(self.robot.id)
        if self._old_env is None:
            os.environ.pop(self.ENV_KEY, None)
        else:
            os.environ[self.ENV_KEY] = self._old_env

    def _make_backend(self):
        os.environ[self.ENV_KEY] = "1"
        self.robot = Piper6DoF((0, 0.0, 0), (0, 0, 0))
        self.robot.load()
        return backend.RealBackend(self.driver, self.robot)

    def test_requires_enable_flag(self):
        """缺少 REAL_GRASP_ENABLE 时构造即失败，且不触碰驱动（不下发任何指令）。"""
        with self.assertRaises(RuntimeError) as ctx:
            backend.RealBackend(self.driver, None)
        self.assertIn("REAL_GRASP_ENABLE", str(ctx.exception))
        self.assertEqual(self.driver.calls, [])

    def test_defaults_and_capabilities(self):
        bk = self._make_backend()
        self.assertTrue(bk.is_real)
        self.assertFalse(bk.supports_contact)
        self.assertTrue(bk.check_ee_on_move)
        self.assertAlmostEqual(bk.ee_z_lower, 0.02, places=6)
        # 真机没有接触力传感器，不能伪造左右接触
        self.assertIsNone(bk.contact_sides(0))

    def test_physical_to_urdf_applies_dh_offset(self):
        bk = self._make_backend()
        np.testing.assert_allclose(bk._to_urdf([0.0] * 6),
                                   self.robot.DH_OFFSETS, atol=1e-12)
        np.testing.assert_allclose(bk._to_phys(self.robot.DH_OFFSETS),
                                   [0.0] * 6, atol=1e-12)
        np.testing.assert_allclose(bk._to_phys(bk._to_urdf([0.3] * 6)),
                                   [0.3] * 6, atol=1e-12)

    @staticmethod
    def _target_ee_z(bk, target_urdf):
        """按 snap_joints 同样的换算路径，算出目标关节角对应的末端 Z。"""
        deg = [math.degrees(v) for v in bk._to_phys(target_urdf)]
        return bk._ee_z_from_deg(deg)

    def test_precheck_blocks_before_any_motion(self):
        bk = self._make_backend()
        home = [0.0] * 6
        bk.ee_z_lower = self._target_ee_z(bk, home) + 0.01   # 阈值略高于目标末端高度
        self.driver.calls.clear()
        with self.assertRaises(RuntimeError) as ctx:
            bk.snap_joints(home, 0.05)
        self.assertIn("安全门", str(ctx.exception))
        self.assertEqual([c[0] for c in self.driver.calls], [])

    def test_precheck_allows_when_threshold_lower(self):
        bk = self._make_backend()
        home = [0.0] * 6
        bk.ee_z_lower = self._target_ee_z(bk, home) - 0.01
        bk.snap_joints(home, 0.05)
        self.assertIn("move_joints", [c[0] for c in self.driver.calls])

    def test_precheck_can_be_disabled(self):
        bk = self._make_backend()
        bk.ee_z_lower = 10.0          # 必然触发
        bk.check_ee_on_move = False   # 但显式关闭预检
        bk.snap_joints([0.0] * 6, 0.05)
        self.assertIn("move_joints", [c[0] for c in self.driver.calls])

    def test_hold_step_prechecks_only_once(self):
        """闭合/保持阶段目标关节不变，预检只应做一次，不能 240Hz 反复算 FK。"""
        bk = self._make_backend()
        counter = {"n": 0}

        def fake_ee_z(deg):
            counter["n"] += 1
            return 0.5

        bk._ee_z_from_deg = fake_ee_z
        for _ in range(3):
            bk.hold_step([0.0] * 6, 0.05)
        self.assertEqual(counter["n"], 1)
        self.assertEqual(sum(1 for c in self.driver.calls if c[0] == "tick"), 3)

    def test_estop_is_hardware_stop(self):
        bk = self._make_backend()
        bk.estop()
        self.assertIn("estop", [c[0] for c in self.driver.calls])
        self.assertTrue(bk.is_stopped())

    def test_grip_feedback_reflects_driver_state(self):
        bk = self._make_backend()
        self.driver.state.gripper_torque = 0.31
        self.driver.state.gripper_mm = 8.2
        fb = bk.grip_feedback()
        self.assertAlmostEqual(fb["torque_nm"], 0.31)
        self.assertAlmostEqual(fb["opening_mm"], 8.2)


class TestVlaParser(unittest.TestCase):
    """自然语言指令解析：规则 parser 是默认且唯一的兜底。"""

    ENV_KEYS = ("VLA_PARSER", "VLA_API_KEY")

    def setUp(self):
        self._old = {k: os.environ.get(k) for k in self.ENV_KEYS}
        for k in self.ENV_KEYS:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_tool_aliases(self):
        self.assertEqual(vla.parse_command("抓手术刀")["target"], "scalpel")
        self.assertEqual(vla.parse_command("抓取止血钳")["target"], "hemostat")
        self.assertEqual(vla.parse_command("帮我拿镊子")["target"], "forceps")
        self.assertEqual(vla.parse_command("grasp scalpel")["target"], "scalpel")

    def test_bare_tool_name_means_grasp(self):
        self.assertEqual(vla.parse_command("手术刀"),
                         {"action": "grasp", "target": "scalpel"})

    def test_control_actions(self):
        self.assertEqual(vla.parse_command("重置场景")["action"], "reset")
        self.assertEqual(vla.parse_command("急停")["action"], "stop")
        self.assertEqual(vla.parse_command("有哪些工具")["action"], "list")

    def test_count_extraction_and_clamp(self):
        self.assertEqual(vla.parse_command("抓手术刀3次")["count"], 3)
        self.assertEqual(vla.parse_command("抓手术刀99次")["count"], 10)
        self.assertNotIn("count", vla.parse_command("抓一次手术刀"))

    def test_fullwidth_and_empty(self):
        self.assertEqual(vla.parse_command("抓手术刀３次")["count"], 3)
        self.assertEqual(vla.parse_command("   ")["action"], "unknown")

    def test_llm_without_key_falls_back_to_rule(self):
        os.environ["VLA_PARSER"] = "llm"
        self.assertEqual(vla.parse_command("抓手术刀")["target"], "scalpel")

    def test_intent_to_cmd_bridge(self):
        self.assertEqual(vla.intent_to_cmd({"action": "grasp",
                                            "target": "forceps"}), "forceps")
        self.assertEqual(vla.intent_to_cmd({"action": "reset"}), "reset")
        for intent in ({"action": "stop"}, {"action": "list"},
                       {"action": "unknown"},
                       {"action": "grasp", "target": "unknown"}):
            self.assertIsNone(vla.intent_to_cmd(intent))


class TestRunLogger(unittest.TestCase):
    """阶段级 JSONL 日志：关闭时零副作用，开启时结构可解析。"""

    def test_disabled_is_noop(self):
        logger = run_logger.RunLogger(enabled=False)
        logger.phase("x")
        logger.data(a=1)
        logger.event("e")
        logger.phase_end()
        logger.close()
        self.assertFalse(logger.enabled)
        self.assertFalse(hasattr(logger, "_file"))

    def test_writes_structured_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "run.jsonl")
            logger = run_logger.RunLogger(enabled=True, path=path)
            logger.phase("approach", target="scalpel")
            logger.data(ik_ms=12)
            logger.phase_end(result="ok", extra=1)
            logger.event("note", x=2)
            logger.close(summary={"ok": True})
            with open(path, encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
        self.assertEqual([r["kind"] for r in rows],
                         ["session_start", "phase", "event", "session_end"])
        phase = rows[1]
        self.assertEqual(phase["phase"], "approach")
        self.assertEqual(phase["result"], "ok")
        self.assertEqual(phase["extra"], 1)
        self.assertGreaterEqual(phase["dt_ms"], 0)
        self.assertIn("scalpel", [e.get("target") for e in phase["entries"]])
        self.assertIn(12, [e.get("ik_ms") for e in phase["entries"]])
        # 同一 session 内带 session_id 的记录必须一致（event/session_end 不带该字段）
        self.assertEqual(len({r["session_id"] for r in rows if "session_id" in r}), 1)

    def test_phase_switch_autocloses_previous(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "run.jsonl")
            logger = run_logger.RunLogger(enabled=True, path=path)
            logger.phase("a")
            logger.phase("b")
            logger.close()
            with open(path, encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
        self.assertEqual([r["phase"] for r in rows if r["kind"] == "phase"],
                         ["a", "b"])

    def test_non_serializable_data_is_stringified(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "run.jsonl")
            logger = run_logger.RunLogger(enabled=True, path=path)
            logger.phase("p")
            logger.data(obj=object())
            logger.phase_end()
            logger.close()
            with open(path, encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
        entries = [r for r in rows if r["kind"] == "phase"][0]["entries"]
        self.assertTrue(entries)
        self.assertIsInstance(entries[0]["obj"], str)

    def test_singleton(self):
        old_env = os.environ.get("GRASP_JSON_LOG")
        old_logger = run_logger._DEFAULT_LOGGER
        os.environ["GRASP_JSON_LOG"] = "0"
        run_logger._DEFAULT_LOGGER = None
        try:
            a = run_logger.get_run_logger()
            b = run_logger.get_run_logger()
            self.assertIs(a, b)
            self.assertFalse(a.enabled)
        finally:
            run_logger._DEFAULT_LOGGER = old_logger
            if old_env is None:
                os.environ.pop("GRASP_JSON_LOG", None)
            else:
                os.environ["GRASP_JSON_LOG"] = old_env


class TestSegNetUnits(unittest.TestCase):
    """分割网络：宽度推断、预处理、前向与集成回退（不依赖权重文件）。"""

    def test_width_from_state(self):
        import torch
        self.assertEqual(seg_net._width_from_state(
            {"e1.0.weight": torch.zeros(32, 4, 5, 5)}), 32)

    def test_width_missing_key_warns_and_defaults(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            w = seg_net._width_from_state({"head.weight": object()})
        self.assertEqual(w, seg_net.DEFAULT_WIDTH)
        self.assertTrue(any("e1.0.weight" in str(c.message) for c in caught))

    def test_preprocess_normalizes_rgb_and_depth(self):
        rgb = np.full((perception.IMG_H, perception.IMG_W, 3), 128, np.uint8)
        depth = np.full((perception.IMG_H, perception.IMG_W), 1.0, np.float32)
        x = seg_net.preprocess(rgb, depth)
        self.assertEqual(x.shape, (4, seg_net.NET_H, seg_net.NET_W))
        self.assertEqual(x.dtype, np.float32)
        np.testing.assert_allclose(x[0], 128 / 255.0, atol=1e-6)
        self.assertTrue(np.all(x[3] >= 0.0) and np.all(x[3] <= 1.0))

    def test_forward_and_infer_shapes(self):
        import torch
        model = seg_net.SegNet(width=4)
        model.eval()
        with torch.no_grad():
            out = model(torch.zeros(1, 4, 64, 64))
        self.assertEqual(tuple(out.shape), (1, seg_net.N_CLASS, 64, 64))
        rgb = np.zeros((perception.IMG_H, perception.IMG_W, 3), np.uint8)
        depth = np.full((perception.IMG_H, perception.IMG_W), 1.0, np.float32)
        cls, conf = seg_net.infer(model, rgb, depth, with_conf=True)
        self.assertEqual(cls.shape, (perception.IMG_H, perception.IMG_W))
        self.assertEqual(cls.dtype, np.uint8)
        self.assertLess(int(cls.max()), seg_net.N_CLASS)
        self.assertTrue(np.all(conf >= 0.0) and np.all(conf <= 1.0))

    def test_ensemble_falls_back_when_metal_weight_missing(self):
        model = seg_net.SegNet(width=4)
        model.eval()
        old_metal, old_load = seg_net.METAL_WEIGHT, seg_net._cached_load
        seg_net.METAL_WEIGHT = os.path.join(tempfile.gettempdir(),
                                           "no_such_metal_weight.pt")
        seg_net._cached_load = lambda path: model
        try:
            rgb = np.zeros((perception.IMG_H, perception.IMG_W, 3), np.uint8)
            depth = np.full((perception.IMG_H, perception.IMG_W), 1.0, np.float32)
            got = seg_net.infer_ensemble(rgb, depth)
            want = seg_net.infer(model, rgb, depth)
        finally:
            seg_net.METAL_WEIGHT, seg_net._cached_load = old_metal, old_load
        np.testing.assert_array_equal(got, want)

    def test_save_load_roundtrip_infers_width(self):
        model = seg_net.SegNet(width=4)
        model.eval()
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "m.pt")
            seg_net.save_model(model, path)
            seg_net._MODEL_CACHE.pop(path, None)
            try:
                self.assertEqual(seg_net.load_model(path).width, 4)
            finally:
                seg_net._MODEL_CACHE.pop(path, None)


class TestRealExtrinsics(unittest.TestCase):
    """真机外参：标定汇总优先，未标定回退 camera.json 并明确报告来源。"""

    @staticmethod
    def _write(dirpath, payload):
        path = os.path.join(dirpath, "calibration.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return path

    def test_pose_to_extrinsics(self):
        eye = [0.7, 0.5, 1.1]
        target = [0.5, 0.5, 0.15]
        R, t = camera.extrinsics_from_pose(eye, target, [0.0, 1.0, 0.0])
        np.testing.assert_allclose(t, eye, atol=1e-12)
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        # 相机系 (右/上/前) 相对世界是左手系，项目约定 det(R) = -1
        self.assertAlmostEqual(float(np.linalg.det(R)), -1.0, places=12)
        np.testing.assert_allclose(np.cross(R[:, 0], R[:, 1]), -R[:, 2], atol=1e-12)
        fwd = np.array(target) - np.array(eye)
        np.testing.assert_allclose(R[:, 2], fwd / np.linalg.norm(fwd), atol=1e-12)
        # 传给 perception 后，主像素必须反投影到 eye + fwd（1m 处）
        perception.set_source(lambda: None)
        try:
            perception.set_extrinsics(R, t)
            cx, cy = perception._principal_point()
            got = perception.backproject(np.array([cx]), np.array([cy]),
                                        np.array([1.0]))[0]
            np.testing.assert_allclose(got, np.array(eye) + R[:, 2], atol=1e-9)
        finally:
            perception.clear_source()

    def test_prefers_done_calibration(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write(td, {
                "_status": "done",
                "camera_extrinsics": {"rotation": np.eye(3).tolist(),
                                      "translation": [1.0, 2.0, 3.0]},
            })
            (R, t), src = camera.real_extrinsics(path)
        self.assertEqual(src, "calibration")
        np.testing.assert_allclose(R, np.eye(3))
        np.testing.assert_allclose(t, [1.0, 2.0, 3.0])

    def test_unfilled_template_falls_back(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write(td, {
                "_status": "unfilled",
                "camera_extrinsics": {"rotation": None, "translation": None},
            })
            (R, t), src = camera.real_extrinsics(path)
        self.assertIn(src, ("camera.json", "default"))
        np.testing.assert_allclose(t, camera.EYE, atol=1e-12)
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)

    def test_repo_template_stays_uncalibrated(self):
        """仓库自带模板必须保持未标定，防止仿真位姿被当成真机外参。"""
        data = camera.load_calibration()
        self.assertIsNotNone(data)
        self.assertNotEqual(str(data.get("_status", "")).strip().lower(), "done")


if __name__ == "__main__":
    unittest.main(verbosity=2)
