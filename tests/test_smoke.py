# -*- coding: utf-8 -*-
"""主链路冒烟测试（不跑完整抓取，只校验数学/接口契约）。

用法：
  python -m unittest discover -s tests -v
装了 pytest 的环境也可以：pytest tests -q
"""
import math
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pybullet as p

from core import camera
import demo_grasp as dg
from core import grasp_api
from core import grasp_net as gn
from core import perception
from core.piper_driver import PiperDriver
from core import real_data
from core import safety
from core import tool_model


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
