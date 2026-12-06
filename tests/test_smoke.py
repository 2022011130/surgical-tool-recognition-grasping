# -*- coding: utf-8 -*-
"""主链路冒烟测试（不跑完整抓取，只校验数学/接口契约）。

用法：
  python -m unittest discover -s tests -v
装了 pytest 的环境也可以：pytest tests -q
"""
import ast
import contextlib
import importlib.util
import io
import json
import math
import os
import re
import sys
import tempfile
import unittest
import warnings
from unittest import mock
from types import SimpleNamespace

try:
    import cv2
except ImportError:      # 允许无 OpenCV 环境跑纯数学/接口用例
    cv2 = None
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pybullet as p

from core import backend
from core import camera
from core import calibration_chain as cc
from core import piper_sim as psim
from core import sensorless_grasp as sg
from core import force_control
from core import force_sensor
from core import grasp_language
from core import imitation
from core import open_vocab
from core import policy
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

    def test_condition_branch_identity_at_init(self):
        """条件分支零初始化：旧权重 + 任意 cond 输出应与无条件网络一致。"""
        import torch
        m0 = gn.GraspNet()
        m1 = gn.GraspNet(cond_dim=gn.COND_DIM)
        m1.load_state_dict(m0.state_dict(), strict=False)
        m0.eval()
        m1.eval()
        x = torch.randn(1, 1, gn.NET_H, gn.NET_W)
        with torch.no_grad():
            base = m0(x)
            cond = m1(x, torch.randn(1, gn.COND_DIM))
        self.assertEqual(tuple(cond.shape), (1, 4, gn.NET_H, gn.NET_W))
        self.assertTrue(torch.allclose(base, cond, atol=1e-6))

    def test_infer_candidates_accepts_cond(self):
        model = gn.GraspNet(cond_dim=gn.COND_DIM)
        model.eval()
        depth = np.full((perception.IMG_H, perception.IMG_W), 1.0, np.float32)
        mask = np.zeros((perception.IMG_H, perception.IMG_W), bool)
        mask[gn.CROP_Y0:gn.CROP_Y0 + gn.NET_H, gn.CROP_X0:gn.CROP_X0 + gn.NET_W] = True
        cands = gn.infer_candidates(model, depth, mask, topk=1,
                                    cond=np.zeros(gn.COND_DIM, np.float32))
        self.assertEqual(len(cands), 1)


class TestCameraConfig(unittest.TestCase):
    """相机参数外部化后，默认值必须与原硬编码逐位一致。"""

    def test_defaults_match_hardcoded(self):
        # 隔离现场 camera.json：这里只验证无配置时的内置默认值。
        with mock.patch.object(camera, "resolve_path", return_value=None):
            defaults, source = camera.load()
        self.assertEqual(source, "default")
        self.assertEqual(defaults["eye"], [0.72, 0.50, 1.10])
        self.assertEqual(defaults["target"], [0.50, 0.50, 0.15])
        self.assertEqual(defaults["up"], [0.0, 1.0, 0.0])
        self.assertEqual(defaults["fov_y"], 55.0)
        self.assertEqual((defaults["width"], defaults["height"]), (640, 480))
        self.assertEqual((defaults["near"], defaults["far"]), (0.05, 3.0))
        self.assertEqual((defaults["k1"], defaults["k2"]), (0.0, 0.0))
        # 数组类型保持 list（与在线渲染接口一致）。
        for key in ("eye", "target", "up"):
            self.assertIsInstance(defaults[key], list)
            self.assertIsInstance(camera.CFG[key], list)
        # 现场模块值可不同，但 camera 与 perception 必须来自同一份已加载配置。
        self.assertEqual(perception.CAM_EYE, camera.CFG["eye"])
        self.assertEqual(perception.CAM_TARGET, camera.CFG["target"])
        self.assertEqual(perception.CAM_UP, camera.CFG["up"])
        self.assertEqual(perception.FOV_Y, camera.CFG["fov_y"])
        self.assertEqual((perception.IMG_W, perception.IMG_H),
                         (camera.CFG["width"], camera.CFG["height"]))
        self.assertEqual((perception.NEAR, perception.FAR),
                         (camera.CFG["near"], camera.CFG["far"]))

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

    def test_camera_serial_env_fallback(self):
        """多相机场景：显式 SN 优先，其次 REAL_CAMERA_SERIAL / REAL_SERIAL。"""
        old = {k: os.environ.get(k) for k in ("REAL_CAMERA_SERIAL", "REAL_SERIAL")}
        try:
            os.environ.pop("REAL_CAMERA_SERIAL", None)
            os.environ.pop("REAL_SERIAL", None)
            self.assertEqual(camera.resolve_serial("SN-A", [("SN-A", "D435")]), "SN-A")
            os.environ["REAL_SERIAL"] = "SN-B"
            self.assertEqual(camera.resolve_serial(None, [("SN-B", "D435")]), "SN-B")
            os.environ["REAL_CAMERA_SERIAL"] = "SN-C"
            self.assertEqual(camera.resolve_serial(None, [("SN-B", "D435")]), "SN-C")
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_camera_serial_required_when_multiple(self):
        """多台相机且未指定 SN 时必须报错，不能静默选枚举到的第一台。"""
        old = {k: os.environ.get(k) for k in ("REAL_CAMERA_SERIAL", "REAL_SERIAL")}
        try:
            os.environ.pop("REAL_CAMERA_SERIAL", None)
            os.environ.pop("REAL_SERIAL", None)
            with self.assertRaises(RuntimeError):
                camera.resolve_serial(None, [("SN-1", "D435"), ("SN-2", "D435")])
            # 只有一台时自动选中，无需配置
            self.assertEqual(camera.resolve_serial(None, [("SN-1", "D435")]), "SN-1")
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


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
        # 真机无器械位姿反馈：既不能算成功，也不能算失败
        self.assertEqual(
            dg._classify_grasp_result(False, False, True, False, verified=False)[0],
            "UNVERIFIED")


class TestCalibrationCheck(unittest.TestCase):
    """真机标定 fail-closed 判据（core.calibration_check）。"""

    def setUp(self):
        from core import calibration_check as cc
        self.cc = cc
        rot = np.array([[1.0, 0.0, 0.0],
                        [0.0, -1.0, 0.0],
                        [0.0, 0.0, 1.0]])
        self.good = {
            "_status": "done",
            "camera_extrinsics": {
                "rotation": rot.tolist(), "translation": [0.68, 0.50, 1.08],
                "reprojection_rmse_px": 1.2, "reprojection_max_px": 3.0,
                "intrinsics": {"fx": 605.35, "fy": 604.22,
                               "cx": 320.76, "cy": 248.40},
            },
            "table": {"table_height": 0.173, "sim_table_height": 0.173,
                      "tilt_deg": 0.3, "residual_rms_mm": 0.8,
                      "inlier_ratio": 0.96},
            "base_alignment": {
                "rotation_world_from_base": np.eye(3).tolist(),
                "translation_world_from_base": [0.42, 0.51, 0.08],
                "rms_mm": 0.6, "max_mm": 1.8,
            },
        }

    def test_complete_calibration_passes(self):
        res = self.cc.check_calibration(self.good)
        self.assertTrue(res["ok"], res["errors"])
        self.assertEqual(res["errors"], [])

    def test_unfilled_and_out_of_tolerance_rejected(self):
        import copy
        unfilled = copy.deepcopy(self.good)
        unfilled["_status"] = "unfilled"
        self.assertFalse(self.cc.check_calibration(unfilled)["ok"])

        bad_cam = copy.deepcopy(self.good)
        bad_cam["camera_extrinsics"]["reprojection_rmse_px"] = 9.0
        self.assertFalse(self.cc.check_calibration(bad_cam)["ok"])

        bad_table = copy.deepcopy(self.good)
        bad_table["table"]["residual_rms_mm"] = 4.0
        self.assertFalse(self.cc.check_calibration(bad_table)["ok"])

        mirrored = copy.deepcopy(self.good)
        mirrored["base_alignment"]["rotation_world_from_base"] = \
            np.diag([1.0, 1.0, -1.0]).tolist()
        self.assertFalse(self.cc.check_calibration(mirrored)["ok"])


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

    def test_grasp_point_reachability_guard(self):
        """摆放可达性预检：近处可达、远端超工作空间不可达，且不改关节状态。"""
        before = [p.getJointState(self.robot.id, j)[0]
                  for j in self.robot.arm_controllable_joints]
        self.assertTrue(dg.grasp_point_reachable(self.robot, 0.50, 0.50, 0.0))
        self.assertFalse(dg.grasp_point_reachable(self.robot, 0.85, 0.65, 0.0))
        after = [p.getJointState(self.robot.id, j)[0]
                 for j in self.robot.arm_controllable_joints]
        np.testing.assert_allclose(after, before, atol=1e-9)

    def test_snap_joints_syncs_motor_targets_only_in_safety_mode(self):
        """安全模式同步六路电机目标；默认仿真保持旧轨迹行为。"""
        bk = dg._backend_for(self.robot)
        target = list(self.HOME)
        target[1] += 0.02
        arm_ids = set(self.robot.arm_controllable_joints)
        with mock.patch.dict(os.environ, {"SAFETY_ENABLE": "1"}), \
                mock.patch.object(backend.p, "setJointMotorControl2",
                                  wraps=backend.p.setJointMotorControl2) as control:
            bk.snap_joints(target, self.robot.gripper_range[1])
        calls = [call for call in control.call_args_list
                 if call.args[0] == self.robot.id and call.args[1] in arm_ids]
        self.assertEqual(len(calls), 6)
        for call in calls:
            joint_index = self.robot.arm_controllable_joints.index(call.args[1])
            self.assertAlmostEqual(call.args[3], target[joint_index])
        with mock.patch.dict(os.environ, {"SAFETY_ENABLE": "0"}), \
                mock.patch.object(backend.p, "setJointMotorControl2",
                                  wraps=backend.p.setJointMotorControl2) as control:
            bk.snap_joints(target, self.robot.gripper_range[1])
        calls = [call for call in control.call_args_list
                 if call.args[0] == self.robot.id and call.args[1] in arm_ids]
        self.assertEqual(calls, [])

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
            real_data.validate_frame(
                rgb, depth, mask + max(real_data.CLASS_IDS.values()) + 1)
        with self.assertRaises(ValueError):
            real_data.validate_frame(rgb, depth, mask, pose=np.eye(3))

    def test_pose_cov_roundtrip_and_validation(self):
        rgb = np.zeros((8, 8, 3), np.uint8)
        depth = np.zeros((8, 8), np.float32)
        mask = np.zeros((8, 8), np.uint8)
        cov = np.diag([1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4]).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "frame.npz")
            real_data.save_frame(path, rgb, depth, mask, pose_cov=cov)
            fr = real_data.load_frame(path)
        np.testing.assert_array_equal(fr["pose_cov"], cov)
        self.assertEqual(fr["meta"]["pose_frame"], "camera")
        with self.assertRaises(ValueError):
            real_data.save_frame(path, rgb, depth, mask, pose_cov=np.eye(5))
        bad = cov.copy()
        bad[0, 0] = -1
        with self.assertRaises(ValueError):
            real_data.save_frame(path, rgb, depth, mask, pose_cov=bad)


class TestSafety(unittest.TestCase):
    """安全约束层：默认关闭放行，各单项超限可被识别。"""

    SAFETY_KEYS = ("SAFETY_ENABLE", "SAFETY_MAX_GRIP_FORCE", "SAFETY_MAX_CONTACT_FORCE",
                   "SAFETY_MAX_JOINT_SPEED", "SAFETY_Z_MIN",
                   "SAFETY_MAX_FT_FORCE", "SAFETY_MAX_FT_TORQUE",
                   "SAFETY_COLLISION_CLEARANCE")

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

    def test_collision_precheck_table_plane(self):
        m = self._monitor(SAFETY_ENABLE=1)
        above = ((0.4, 0.4, 0.151), (0.5, 0.5, 0.25))
        through = ((0.4, 0.4, 0.149), (0.5, 0.5, 0.25))
        self.assertTrue(m.check_collision(above, 0.15)[0])
        ok, reason = m.check_collision(through, 0.15)
        self.assertFalse(ok)
        self.assertIn("穿过桌面", reason)
        self.assertEqual(self._monitor().check_collision(None, 0.15), (True, ""))

    def test_collision_precheck_non_target_aabb(self):
        m = self._monitor(SAFETY_ENABLE=1)
        gripper = ((0.4, 0.4, 0.2), (0.5, 0.5, 0.25))
        hit = ((0.45, 0.45, 0.20), (0.55, 0.55, 0.23))
        miss = ((0.6, 0.6, 0.20), (0.7, 0.7, 0.23))
        self.assertFalse(m.check_collision(gripper, 0.15, {"forceps": hit})[0])
        self.assertTrue(m.check_collision(gripper, 0.15, {"forceps": miss})[0])
        self.assertFalse(m.check_collision(None, 0.15)[0])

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

    def test_safety_state_keeps_external_contacts(self):
        """机械臂与桌面的接触必须保留，只排除自身接触和目标器械接触。"""
        robot = mock.Mock(id=1, eef_id=6, arm_controllable_joints=[0])

        def contact(body_a, body_b, force):
            row = [0] * 10
            row[1], row[2], row[9] = body_a, body_b, force
            return tuple(row)

        contacts = [contact(1, 2, 3.0), contact(7, 1, 4.0), contact(1, 1, 100.0)]
        old_tool = dg._SAFETY_TOOL_ID
        dg._SAFETY_TOOL_ID = 7
        try:
            with mock.patch.object(dg.p, "getJointState", return_value=(0.0, 0.0)), \
                    mock.patch.object(dg.p, "getLinkState", return_value=((0, 0, 0.2),)), \
                    mock.patch.object(dg.p, "getContactPoints", return_value=contacts):
                state = dg._safety_state(robot, joint_speeds=[0.1])
        finally:
            dg._SAFETY_TOOL_ID = old_tool
        self.assertEqual(state["contact_forces"], [3.0])

    def test_ft_force_limit(self):
        m = self._monitor(SAFETY_ENABLE=1, SAFETY_MAX_FT_FORCE=60)
        ok, reason = m.check_wrench(force_sensor.Wrench(fx=30.0, fy=40.0))  # 50N
        self.assertTrue(ok)
        ok, reason = m.check_wrench(force_sensor.Wrench(fx=50.0, fy=40.0))  # 64N
        self.assertFalse(ok)
        self.assertIn("合力", reason)
        self.assertIn("60", reason)

    def test_ft_torque_limit(self):
        m = self._monitor(SAFETY_ENABLE=1, SAFETY_MAX_FT_TORQUE=10)
        self.assertTrue(m.check_wrench(force_sensor.Wrench(tz=9.0))[0])
        ok, reason = m.check_wrench(force_sensor.Wrench(tz=12.0))
        self.assertFalse(ok)
        self.assertIn("合力矩", reason)
        self.assertTrue(m.check_wrench(None)[0])       # 传感器不可用直接放行


class TestForceSensor(unittest.TestCase):
    """虚拟 F/T：由接触点合成 wrench、单侧夹持力、真机 reader 注入。"""

    # pybullet 接触点元组：3=linkA 5=位置(A,世界系) 7=法向 9=法向力
    #                     10/11=切向1力与方向 12/13=切向2力与方向
    @staticmethod
    def _contact(link, pos, normal, nf, lat1=0.0, dir1=(0.0, 0.0, 0.0),
                 lat2=0.0, dir2=(0.0, 0.0, 0.0)):
        return (0, 0, 0, link, -1, pos, (0.0, 0.0, 0.0), normal, 0.0, nf,
                lat1, dir1, lat2, dir2)

    @staticmethod
    def _side_of(link):
        return {8: "left", 9: "right"}.get(link, "other")

    def test_wrench_magnitudes(self):
        w = force_sensor.Wrench(fx=3.0, fy=4.0, tz=12.0)
        self.assertAlmostEqual(w.force_mag, 5.0)
        self.assertAlmostEqual(w.torque_mag, 12.0)

    def test_wrench_add_sub(self):
        a = force_sensor.Wrench(fx=1.0, tz=2.0)
        b = force_sensor.Wrench(fx=0.5, tz=0.5)
        self.assertAlmostEqual((a + b).fx, 1.5)
        self.assertAlmostEqual((a - b).tz, 1.5)

    def test_net_force_cancels_torque_remains(self):
        """左右两指对夹：合力抵消，但对腕部仍形成一对力偶。"""
        contacts = [
            self._contact(8, (0.0, 0.0, 0.01), (0.0, 1.0, 0.0), 2.0),
            self._contact(9, (0.0, 0.0, -0.01), (0.0, -1.0, 0.0), 2.0),
        ]
        w = force_sensor.wrench_from_contacts(contacts, (0.0, 0.0, 0.0))
        self.assertAlmostEqual(w.force_mag, 0.0, places=9)
        self.assertAlmostEqual(w.tx, -0.04)      # ±0.01m 力臂 × 2N，同向叠加
        self.assertAlmostEqual(w.torque_mag, 0.04)

    def test_side_filter_excludes_other_links(self):
        contacts = [self._contact(99, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 100.0)]
        w = force_sensor.wrench_from_contacts(contacts, (0.0, 0.0, 0.0),
                                              side_filter=self._side_of)
        self.assertEqual(w.force_mag, 0.0)

    def test_grip_force_takes_single_side(self):
        contacts = [
            self._contact(8, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.0),
            self._contact(8, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 2.0),
            self._contact(9, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 2.5),
        ]
        self.assertAlmostEqual(
            force_sensor.grip_force_from_contacts(contacts, self._side_of), 3.0)

    def test_null_sensor_is_unavailable(self):
        s = force_sensor.NullForceSensor()
        self.assertFalse(s.available)
        self.assertIsNone(s.read(0))
        self.assertIsNone(s.grip_force(0))

    def test_real_sensor_injection_and_tare(self):
        state = {"w": force_sensor.Wrench(fx=5.0, fy=6.0, fz=7.0)}
        s = force_sensor.RealForceSensor(reader=lambda: state["w"])
        self.assertTrue(s.available)
        self.assertAlmostEqual(s.read().fz, 7.0)

        s.tare()
        self.assertAlmostEqual(s.read().force_mag, 0.0, places=9)
        state["w"] = force_sensor.Wrench(fx=6.0, fy=6.0, fz=7.0)
        self.assertAlmostEqual(s.read().fx, 1.0)


class TestForceControl(unittest.TestCase):
    """力控闭环纯数学：夹持力伺服方向/限幅、滑移检测确认计数。"""

    def test_servo_disabled_passthrough(self):
        s = force_control.GripForceServo(0)
        self.assertFalse(s.enabled)
        self.assertEqual(s.update(5.0, 0.03), 0.03)
        self.assertEqual(s.update(None, 0.03), 0.03)   # 传感器不可用

    def test_servo_closes_when_force_low(self):
        s = force_control.GripForceServo(10.0)
        cmd = 0.02
        new = s.update(5.0, cmd, 0.0, 0.05)
        self.assertLess(new, cmd)
        self.assertAlmostEqual(cmd - new, 1e-4)        # gain 2e-5 × 5N

    def test_servo_deadband(self):
        s = force_control.GripForceServo(10.0)
        self.assertEqual(s.update(10.1, 0.02), 0.02)

    def test_servo_relieves_over_max(self):
        s = force_control.GripForceServo(10.0, max_n=15.0)
        self.assertGreater(s.update(20.0, 0.02, 0.0, 0.05), 0.02)

    def test_servo_clamps_to_min(self):
        s = force_control.GripForceServo(50.0, gain=1e-3, max_step=1.0)
        self.assertEqual(s.update(0.0, 0.0002, 0.001, 0.05), 0.001)

    def test_slip_needs_confirmation(self):
        d = force_control.SlipDetector(confirm=3)
        self.assertFalse(d.update(drift=0.01))
        self.assertFalse(d.update(drift=0.0))          # 中断后计数清零
        self.assertFalse(d.update(drift=0.01))
        self.assertFalse(d.update(drift=0.01))
        self.assertTrue(d.update(drift=0.01))

    def test_slip_force_drop(self):
        d = force_control.SlipDetector(confirm=2)
        d.update(grip_force=15.0)                      # 建立基准
        self.assertFalse(d.update(grip_force=5.0))
        self.assertTrue(d.update(grip_force=5.0))

    def test_slip_reset(self):
        d = force_control.SlipDetector(confirm=2)
        d.update(drift=0.01)
        d.reset()
        self.assertFalse(d.update(drift=0.01))

    def test_force_target_explicit_override(self):
        sensor = SimpleNamespace(grip_force=mock.Mock(return_value=6.0))
        with mock.patch.object(dg, "_active_force_target", return_value=0.0), \
                mock.patch.object(dg, "_force_sensor", return_value=sensor):
            self.assertFalse(dg.force_target_reached(None, 1))
            self.assertTrue(dg.force_target_reached(None, 1, target_n=6.0))

    def test_force_target_optionally_requires_bilateral_contact(self):
        sensor = SimpleNamespace(grip_force=mock.Mock(return_value=6.0))
        backend = SimpleNamespace(
            is_real=False,
            contact_sides=mock.Mock(return_value=(1, 0, 6.0, 0.0)))
        with mock.patch.object(dg, "_force_sensor", return_value=sensor), \
                mock.patch.object(dg, "_backend_for", return_value=backend):
            self.assertFalse(dg.force_target_reached(
                None, 1, target_n=6.0, require_bilateral=True))
            backend.contact_sides.return_value = (1, 1, 6.0, 0.6)
            self.assertTrue(dg.force_target_reached(
                None, 1, target_n=6.0, require_bilateral=True))
            # 旧调用默认只检查目标力，保持既有接口行为。
            backend.contact_sides.return_value = (1, 0, 6.0, 0.0)
            self.assertTrue(dg.force_target_reached(None, 1, target_n=6.0))


class TestGraspLanguage(unittest.TestCase):
    """语言条件：解析"怎么抓" + 沿长轴重定位 + 质量图先验。"""

    def test_parse_middle(self):
        c = grasp_language.parse("抓取手术刀的中部")
        self.assertIsNotNone(c)
        self.assertAlmostEqual(c.along_target, 0.5)
        self.assertIsNone(c.force_n)

    def test_parse_avoid_tip(self):
        c = grasp_language.parse("抓起止血钳，避开刀尖")
        self.assertTrue(c.avoid_tip)
        self.assertAlmostEqual(c.along_target, 0.5)

    def test_parse_force(self):
        light = grasp_language.parse("轻轻夹住镊子")
        self.assertEqual(light.force_n, grasp_language.LIGHT_FORCE_N)
        strong = grasp_language.parse("夹紧手术刀别掉")
        self.assertEqual(strong.force_n, grasp_language.STRONG_FORCE_N)

    def test_plain_grasp_has_no_condition(self):
        self.assertIsNone(grasp_language.parse("抓取手术刀"))

    def test_vector(self):
        v0 = grasp_language.GraspConditioning().to_vector()
        self.assertEqual(v0.shape, (grasp_language.COND_DIM,))
        self.assertEqual(float(abs(v0).sum()), 0.0)
        v1 = grasp_language.parse("抓止血钳中部并轻轻夹").to_vector()
        self.assertEqual(v1[4], 1.0)          # has_region
        self.assertEqual(v1[5], 1.0)          # has_force
        self.assertGreater(v1[1], 0.0)        # span
        self.assertGreater(v1[3], 0.0)        # force/30

    def test_shift_toward_middle(self):
        cond = grasp_language.parse("抓中部")
        new = grasp_language.shift_toward(cond, (0.54, 0.5, 0.1), (0.5, 0.5),
                                          0.0, 0.12, 0.04)
        self.assertAlmostEqual(new[0], 0.5)
        self.assertAlmostEqual(new[1], 0.5)
        self.assertAlmostEqual(new[2], 0.1)

    def test_shift_clamped_by_half_safe(self):
        cond = grasp_language.parse("抓尾部")          # 目标 -0.0264m
        new = grasp_language.shift_toward(cond, (0.5, 0.5, 0.0), (0.5, 0.5),
                                          0.0, 0.12, 0.01)
        self.assertAlmostEqual(new[0], 0.49)           # 被 half_safe 截到 -0.01m

    def test_build_prior_centered(self):
        mask = np.zeros((perception.IMG_H, perception.IMG_W), bool)
        mask[200, 300:341] = True                      # 图像里沿 x 的一条器械
        pr = {"mask": mask}
        cond = grasp_language.parse("抓中部")
        prior = grasp_language.build_prior(cond, pr, gn.CROP_X0, gn.CROP_Y0)
        self.assertIsNotNone(prior)
        mid = float(prior(np.array([128.0]), np.array([88.0]))[0])
        end = float(prior(np.array([108.0]), np.array([88.0]))[0])
        self.assertGreater(mid, end)
        self.assertAlmostEqual(mid, 1.0, places=2)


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


class TestTruncationRecover(unittest.TestCase):
    """掩码单侧截断恢复纯函数 _truncation_recover_xy：方向=远离 netpick，
    幅度=缺失长×增益并 cap，PCA yaw 180° 翻转时世界位移不变。"""

    @staticmethod
    def _pr(cx, cy, yaw, length):
        return {"pos": np.array([cx, cy, 0.17]), "yaw": yaw, "length": length}

    def test_direction_away_from_netpick(self):
        # yaw=0 轴沿 +x；netpick 在质心 +x 侧（d>0）→ 向 -x 回补。
        pr = self._pr(0.500, 0.400, 0.0, 0.100)
        res = dg._truncation_recover_xy(pr, 0.140, (0.520, 0.400))
        self.assertIsNotNone(res)
        gx, gy, shift = res
        self.assertLess(shift, 0.0)
        self.assertAlmostEqual(gx, 0.500 + shift, places=6)
        expected = min(0.040 * dg.PERCEPTION_TRUNC_GAIN,
                       dg.PERCEPTION_TRUNC_MAX_SHIFT)
        self.assertAlmostEqual(abs(shift), expected, places=6)

    def test_yaw_flip_world_shift_invariant(self):
        # yaw 翻转 180° 后轴向量变号，d 与 sign 同时变号 → 世界位移相同。
        pr0 = self._pr(0.500, 0.400, 0.0, 0.100)
        pr1 = self._pr(0.500, 0.400, math.pi, 0.100)
        r0 = dg._truncation_recover_xy(pr0, 0.140, (0.520, 0.400))
        r1 = dg._truncation_recover_xy(pr1, 0.140, (0.520, 0.400))
        self.assertIsNotNone(r0)
        self.assertIsNotNone(r1)
        self.assertAlmostEqual(r0[0], r1[0], places=6)
        self.assertAlmostEqual(r0[1], r1[1], places=6)
        # signed_shift 是轴坐标系量，yaw 翻转时符号变号，但幅度（=世界位移
        # 长度）不变；调用方只用 gx/gy，_sh 仅用于日志。
        self.assertAlmostEqual(abs(r0[2]), abs(r1[2]), places=6)

    def test_netpick_inside_deadband_returns_none(self):
        # 偏距 < 死区（默认 5mm）→ 方向不可信，不猜。
        pr = self._pr(0.500, 0.400, 0.0, 0.100)
        off = dg.PERCEPTION_TRUNC_NETPICK_DEADBAND - 0.001
        self.assertIsNone(
            dg._truncation_recover_xy(pr, 0.140, (0.500 + off, 0.400)))
        # 偏距 > 死区 → 触发。
        off2 = dg.PERCEPTION_TRUNC_NETPICK_DEADBAND + 0.010
        self.assertIsNotNone(
            dg._truncation_recover_xy(pr, 0.140, (0.500 + off2, 0.400)))

    def test_small_missing_returns_none(self):
        # 缺失 < MIN_MISS（默认 15mm）→ 即使 netpick 偏也不动。
        miss = dg.PERCEPTION_TRUNC_MIN_MISS - 0.002
        pr = self._pr(0.500, 0.400, 0.0, 0.140 - miss)
        self.assertIsNone(dg._truncation_recover_xy(pr, 0.140, (0.530, 0.400)))

    def test_shift_capped_at_max(self):
        # 缺失很大 → 幅度被 cap 在上限。
        pr = self._pr(0.500, 0.400, 0.0, 0.050)
        res = dg._truncation_recover_xy(pr, 0.140, (0.530, 0.400))
        self.assertIsNotNone(res)
        self.assertAlmostEqual(abs(res[2]), dg.PERCEPTION_TRUNC_MAX_SHIFT,
                               places=6)

    def test_netpick_none_returns_none(self):
        pr = self._pr(0.500, 0.400, 0.0, 0.100)
        self.assertIsNone(dg._truncation_recover_xy(pr, 0.140, None))


class TestCalibrationChain(unittest.TestCase):
    """识别点→机械臂基座坐标 的端到端标定链（core.calibration_chain）。"""

    @staticmethod
    def _rt():
        R_wc = np.diag([1.0, -1.0, 1.0])         # 相机系左手约定 det=-1
        t_wc = np.array([0.68, 0.50, 1.08])
        R_wb = np.eye(3)
        t_wb = np.array([0.42, 0.51, 0.08])
        return R_wc, t_wc, R_wb, t_wb

    def _chain(self):
        R_wc, t_wc, R_wb, t_wb = self._rt()
        return cc.CalibrationChain(R_wc, t_wc, R_wb, t_wb,
                                   (600.0, 600.0, 320.0, 240.0))

    def test_roundtrip_base_recovery(self):
        # 链式 pixel_depth_to_base 应与手算"相机->世界->基座"两步一致。
        chain = self._chain()
        R_wc, t_wc, R_wb, t_wb = self._rt()
        cam = np.array([[0.10, 0.05, 1.20], [-0.20, 0.10, 0.90],
                        [0.00, -0.05, 1.50]])           # 均在相机前方 z>0
        fx, fy, cx, cy = 600.0, 600.0, 320.0, 240.0
        pixels = np.column_stack([fx * cam[:, 0] / cam[:, 2] + cx,
                                  -fy * cam[:, 1] / cam[:, 2] + cy])
        depth = cam[:, 2]
        base_est = chain.pixel_depth_to_base(pixels, depth)
        world = cc.apply_rigid(R_wc, t_wc, cam)
        R_bw, t_bw = cc.invert_rigid(R_wb, t_wb)
        base_ref = cc.apply_rigid(R_bw, t_bw, world)
        err = float(np.linalg.norm(base_est - base_ref, axis=1).max())
        self.assertLess(err, 1e-9)

    def test_camera_points_y_sign(self):
        intr = (100.0, 100.0, 50.0, 50.0)
        pt = cc.camera_points_from_pixels([[50, 50]], [2.0], intr)[0]
        self.assertAlmostEqual(pt[0], 0.0)
        self.assertAlmostEqual(pt[1], 0.0)
        self.assertAlmostEqual(pt[2], 2.0)
        # 像素向下(v 增大) → 相机系 y(上) 应为负
        pt2 = cc.camera_points_from_pixels([[60, 60]], [2.0], intr)[0]
        self.assertAlmostEqual(pt2[0], 0.2)
        self.assertAlmostEqual(pt2[1], -0.2)

    def test_unfilled_template_raises(self):
        # 使用明确的未标定 fixture，不依赖现场 calibration.json 的完成状态。
        template = {
            "_status": "unfilled",
            "camera_extrinsics": {"rotation": None, "translation": None},
            "base_alignment": {"rotation_world_from_base": None,
                               "translation_world_from_base": None},
        }
        with self.assertRaises(ValueError):
            cc.CalibrationChain.from_dict(template)

    def test_base_from_world_path_equivalent(self):
        # 只给 base_from_world（反变换）时，应与给 world_from_base 等价。
        R_wc, t_wc, R_wb, t_wb = self._rt()
        R_bw, t_bw = cc.invert_rigid(R_wb, t_wb)
        cal = {
            "camera_extrinsics": {
                "rotation": R_wc.tolist(), "translation": t_wc.tolist(),
                "intrinsics": {"fx": 600, "fy": 600, "cx": 320, "cy": 240},
            },
            "base_alignment": {
                "rotation_base_from_world": R_bw.tolist(),
                "translation_base_from_world": t_bw.tolist(),
            },
        }
        chain = cc.CalibrationChain.from_dict(cal)
        pixels = [[320.0, 240.0]]
        depth = [1.0]
        ref = self._chain().pixel_depth_to_base(pixels, depth)
        got = chain.pixel_depth_to_base(pixels, depth)
        self.assertLess(float(np.linalg.norm(ref - got)), 1e-9)

    def test_depth_nonpositive_raises(self):
        with self.assertRaises(ValueError):
            cc.camera_points_from_pixels([[50, 50]], [0.0],
                                         (100.0, 100.0, 50.0, 50.0))


class TestPiperSim(unittest.TestCase):
    """PiPER 迁移仿真验证（core.piper_sim，PyBullet DIRECT，不连真机）。"""

    @classmethod
    def setUpClass(cls):
        cls.sim = psim.PiperSim()

    def test_fk_physical_zero(self):
        zero = self.sim.ee_pos_at_physical_zero()
        expect = np.array([0.056128, 0.0, 0.213266])
        self.assertLess(float(np.linalg.norm(zero - expect)) * 1000.0, 0.01)

    def test_workspace_point_reachable(self):
        home = self.sim.base_pos + np.array([0.30, 0.0, 0.25])
        self.assertTrue(self.sim.retarget_reachable(
            home, [math.pi, math.pi / 2, 0.0]))

    def test_far_point_unreachable(self):
        far = self.sim.base_pos + np.array([2.0, 0.0, 0.25])
        self.assertFalse(self.sim.reachable(far, [math.pi, 0.0, 0.0]))

    def test_retarget_orn(self):
        orn = self.sim.retarget_grasp_orn([math.pi, math.pi / 2, 0.3])
        self.assertAlmostEqual(orn[0], math.pi)
        self.assertAlmostEqual(orn[1], 0.0)
        self.assertAlmostEqual(orn[2], 0.3)

    def test_ik_solution_within_physical_limits(self):
        # 带硬限位 IK 的输出必须落在手册物理限位内（PyBullet 原生 IK 不保证）。
        home = self.sim.base_pos + np.array([0.30, 0.0, 0.25])
        q, err, ok = self.sim.ik(home, [math.pi, 0.0, 0.0])
        self.assertTrue(ok)
        phys = self.sim.robot.urdf_q_to_physical(q)
        ok2, violated = self.sim.robot.check_physical_limits(phys)
        self.assertTrue(ok2, f"物理限位被违反: {violated}")


class TestSensorlessGrasp(unittest.TestCase):
    """无六维力传感器的抓取判定（core.sensorless_grasp）。"""

    def test_contact_not_established_when_free(self):
        c = sg.ContactFromOpening(tool_width=0.010, confirm=3)
        # 未接触：实际开度跟随命令
        for _ in range(5):
            self.assertFalse(c.update(0.020, 0.020))

    def test_contact_established_when_stalled_on_tool(self):
        c = sg.ContactFromOpening(tool_width=0.010, confirm=3)
        # 命令继续关小，实际被器械撑在 10mm
        results = [c.update(0.002, 0.010) for _ in range(3)]
        self.assertTrue(results[-1])
        self.assertTrue(c.contact)

    def test_no_contact_when_grip_empty(self):
        c = sg.ContactFromOpening(tool_width=0.010, confirm=3)
        # 抓空：能一直关到远小于器械宽度
        for _ in range(5):
            self.assertFalse(c.update(0.001, 0.001))

    def test_contact_single_frame_noise_rejected(self):
        c = sg.ContactFromOpening(tool_width=0.010, confirm=3)
        c.update(0.002, 0.010)              # 1 拍像接触
        self.assertFalse(c.update(0.020, 0.020))  # 随后恢复正常 -> 不确认

    def test_slip_by_drift(self):
        d = sg.SensorlessSlipDetector(drift_tol=0.006, confirm=3)
        self.assertFalse(d.update(drift=0.002))
        results = [d.update(drift=0.020) for _ in range(3)]
        self.assertTrue(results[-1])

    def test_slip_by_opening_drop(self):
        d = sg.SensorlessSlipDetector(drop_opening_ratio=0.6, confirm=3)
        d.update(opening=0.010)             # 建立夹持基准
        results = [d.update(opening=0.004) for _ in range(3)]  # 脱落闭拢
        self.assertTrue(results[-1])

    def test_slip_single_frame_noise_rejected(self):
        d = sg.SensorlessSlipDetector(drift_tol=0.006, confirm=3)
        d.update(drift=0.020)               # 1 拍大漂移
        self.assertFalse(d.update(drift=0.001))   # 随后恢复 -> 不确认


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

    def move_joints(self, target_deg, speed=None, hold=0.35, refresh=True,
                    verify=True):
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

    def test_repo_calibration_status_matches_validity(self):
        """标为 done 的现场标定必须过门禁；未标定模板仍须被拒绝。"""
        data = camera.load_calibration()
        self.assertIsNotNone(data)
        if str(data.get("_status", "")).strip().lower() == "done":
            from core import calibration_check
            report = calibration_check.check_calibration(data)
            self.assertTrue(report["ok"], report["errors"])
            cc.CalibrationChain.from_dict(data)
        else:
            with self.assertRaises(ValueError):
                cc.CalibrationChain.from_dict(data)


class TestOpenVocab(unittest.TestCase):
    """开放词汇定位：指代解析、属性打分、后端回退与感知接入。"""

    def test_rule_backend_always_available(self):
        self.assertTrue(open_vocab.RuleVocabBackend().available())

    def test_resolve_query_named_with_ring(self):
        key, attrs = open_vocab.resolve_query("那个带环的钳子")
        self.assertEqual(key, "hemostat")
        self.assertIn("ring", attrs)

    def test_resolve_query_attribute_only(self):
        key, attrs = open_vocab.resolve_query("左边那个细长的蓝色器械")
        self.assertIsNone(key)
        self.assertIn("long", attrs)
        self.assertIn("blue", attrs)

    def test_english_prompt_maps_chinese_reference(self):
        prompt = open_vocab.english_prompt("那个带环的钳子")
        self.assertIn("hemostat", prompt)
        self.assertIn("ring", prompt)
        self.assertIn("scalpel", open_vocab.english_prompt("抓手术刀"))

    @unittest.skipUnless(cv2 is not None, "需要 opencv-python")
    def test_count_holes_detects_ring(self):
        mask = np.zeros((80, 80), np.uint8)
        cv2.rectangle(mask, (10, 10), (70, 30), 255, -1)   # 钳杆
        cv2.circle(mask, (25, 55), 14, 255, -1)            # 指环
        cv2.circle(mask, (25, 55), 6, 0, -1)               # 环孔
        self.assertGreaterEqual(open_vocab.count_holes(mask > 0), 1)
        solid = np.zeros((80, 80), np.uint8)
        cv2.rectangle(solid, (10, 10), (70, 70), 255, -1)
        self.assertEqual(open_vocab.count_holes(solid > 0), 0)

    def test_ring_attribute_prefers_ringed_mask(self):
        hsv = np.zeros((80, 80, 3), np.float32)
        ring = np.zeros((80, 80), bool)
        ring[10:30, 10:70] = True
        ring[40:70, 10:40] = True
        ring[50:60, 20:30] = False                          # 孔洞
        solid = np.zeros((80, 80), bool)
        solid[10:30, 10:70] = True
        s_ring = open_vocab._score_candidate("hemostat", ring, None, {"ring"}, hsv, None)
        s_solid = open_vocab._score_candidate("hemostat", solid, None, {"ring"}, hsv, None)
        self.assertGreater(s_ring, s_solid)

    def test_named_tool_filters_other_classes(self):
        mask = np.ones((20, 20), bool)
        hsv = np.zeros((20, 20, 3), np.float32)
        self.assertEqual(
            open_vocab._score_candidate("scalpel", mask, "hemostat", set(), hsv, None),
            0.0)

    def test_rule_detect_uses_attributes(self):
        ring = np.zeros((60, 60), bool)
        ring[5:20, 5:55] = True
        ring[30:55, 5:30] = True
        ring[40:50, 12:22] = False
        solid = np.zeros((60, 60), bool)
        solid[5:20, 5:55] = True
        rgb = np.full((60, 60, 3), 120, np.uint8)
        depth = np.full((60, 60), 0.3, np.float32)
        with mock.patch.object(open_vocab, "_class_candidates",
                               return_value=[("hemostat", solid), ("forceps", ring)]):
            out = open_vocab.RuleVocabBackend().detect(rgb, depth, "那个带环的")
        self.assertEqual(out[0]["label"], "forceps")

    def test_unavailable_backend_returns_none(self):
        class _Dead(open_vocab.OpenVocabBackend):
            def available(self):
                return False

            def detect(self, *a, **kw):
                raise AssertionError("不可用后端不应被调用")

        with mock.patch.dict(open_vocab._BACKENDS, {"dead": _Dead}):
            open_vocab._INSTANCES.pop("dead", None)
            try:
                out = open_vocab.detect(
                    np.zeros((4, 4, 3), np.uint8),
                    np.zeros((4, 4), np.float32), "x", backend="dead")
            finally:
                open_vocab._INSTANCES.pop("dead", None)
        self.assertIsNone(out)

    def test_detect_tools_falls_back_when_backend_unavailable(self):
        rgb = np.zeros((perception.IMG_H, perception.IMG_W, 3), np.uint8)
        depth = np.zeros((perception.IMG_H, perception.IMG_W), np.float32)
        original = perception.SEG_SOURCE
        try:
            perception.SEG_SOURCE = "open-vocab"
            with mock.patch.object(perception, "capture", return_value=(rgb, depth)), \
                    mock.patch.object(open_vocab, "detect", return_value=None):
                out = perception.detect_tools()
        finally:
            perception.SEG_SOURCE = original
        self.assertEqual(out, {})

    def test_detect_tools_query_returns_open_vocab_label(self):
        rgb = np.zeros((perception.IMG_H, perception.IMG_W, 3), np.uint8)
        depth = np.full((perception.IMG_H, perception.IMG_W), 0.3, np.float32)
        mask = np.zeros((perception.IMG_H, perception.IMG_W), bool)
        mask[100:160, 100:160] = True
        pose = {"pos": np.array([0.5, 0.5, 0.2]), "yaw": 0.0,
                "length": 0.12, "width": 0.01, "pixels": 3600,
                "depth_ratio": 1.0}
        with mock.patch.object(perception, "capture", return_value=(rgb, depth)), \
                mock.patch.object(open_vocab, "detect",
                                  return_value=[{"label": "hemostat", "mask": mask,
                                                 "score": 1.4}]), \
                mock.patch.object(perception, "_pose_from_mask", return_value=dict(pose)):
            out = perception.detect_tools(query="那个带环的钳子")
        self.assertIn("hemostat", out)
        self.assertAlmostEqual(out["hemostat"]["score"], 1.4)


class TestImitation(unittest.TestCase):
    """示教学习：观测/动作接口、演示录制、数据集与 BC 策略。"""

    @staticmethod
    def _obs(q=None, grip=0.0):
        return policy.Observation(
            q=[0.0] * 6 if q is None else q,
            ee_pos=[0.5, 0.5, 0.2], ee_quat=[0.0, 0.0, 0.0, 1.0],
            gripper=grip, lang_vec=np.zeros(policy.LANG_DIM, np.float32))

    def test_observation_vector_dims_and_quat_canonical(self):
        o = policy.Observation(q=[0.1] * 6, ee_pos=[1, 2, 3],
                               ee_quat=[0, 0, 0, -1], gripper=0.5,
                               target_pos=[0.4, 0.6, 0.2])
        v = o.to_vector()
        self.assertEqual(v.shape, (policy.STATE_DIM,))
        self.assertEqual(v.dtype, np.float32)
        self.assertGreater(v[12], 0)          # w 已翻到正半球
        np.testing.assert_allclose(v[14:17], [0.4, 0.6, 0.2], atol=1e-6)

    def test_action_vector_roundtrip(self):
        q = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6], np.float32)
        a = policy.Action(target_q=q + 0.05, gripper=0.02)
        a2 = policy.Action.from_vector(a.to_vector(q), q)
        np.testing.assert_allclose(a2.target_q, a.target_q, atol=1e-6)
        self.assertAlmostEqual(a2.gripper, a.gripper)

    def test_action_chunk_roundtrip(self):
        q = np.zeros(6, np.float32)
        arr = np.zeros((4, policy.ACTION_DIM), np.float32)
        arr[:, 0] = [0.01, 0.02, 0.03, 0.04]
        chunk = policy.ActionChunk.from_array(arr, q)
        self.assertEqual(len(chunk), 4)
        self.assertEqual(chunk.horizon, 4)
        np.testing.assert_allclose(chunk.to_array(q), arr, atol=1e-6)

    def test_recorder_episode_roundtrip(self):
        rec = imitation.EpisodeRecorder(task="scalpel", text="抓中部")
        o = self._obs()
        rec.add(o, [0.1] * 6, 0.03)
        rec.add(o, [0.2] * 6, 0.01)
        ep = rec.finish(success=True, tag="PURE_PHYSICAL")
        self.assertEqual(len(ep), 2)
        with tempfile.TemporaryDirectory() as d:
            path = ep.save(d)
            loaded = imitation.load_episode(path)
        self.assertEqual(len(loaded), 2)
        np.testing.assert_allclose(loaded.obs, ep.obs, atol=1e-6)
        np.testing.assert_allclose(loaded.act, ep.act, atol=1e-6)
        self.assertTrue(loaded.meta["success"])
        self.assertEqual(loaded.meta["schema"], imitation.SCHEMA_VERSION)

    def test_episode_rejects_bad_schema(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "bad.npz")
            np.savez_compressed(
                path, obs=np.zeros((2, policy.STATE_DIM), np.float32),
                act=np.zeros((2, policy.ACTION_DIM), np.float32),
                q=np.zeros((2, 6), np.float32),
                meta=json.dumps({"schema": 999}))
            with self.assertRaises(ValueError):
                imitation.load_episode(path)

    def test_build_dataset_windows(self):
        rec = imitation.EpisodeRecorder()
        for i in range(5):
            rec.add(self._obs(), [0.01 * i] * 6, 0.0)
        ep = rec.finish(success=True)
        with tempfile.TemporaryDirectory() as d:
            path = ep.save(d)
            X, Y = imitation.build_dataset([path], horizon=3)
        self.assertEqual(X.shape, (5, policy.STATE_DIM + policy.ACTION_DIM))
        self.assertEqual(Y.shape, (5, 3 * policy.ACTION_DIM))
        # absolute=True: 第一行是绝对关节目标
        np.testing.assert_allclose(Y[0, :6], 0.0, atol=1e-6)
        np.testing.assert_allclose(Y[1, :6], 0.01, atol=1e-6)

    def test_recording_backend_delegates_and_records(self):
        class _FakeBackend(object):
            robot = object()
            is_real = False
            calls = []

            def joint_states(self):
                return [0.0] * 6

            def ee_pose(self):
                return [0.5, 0.5, 0.2], [0, 0, 0, 1]

            def snap_joints(self, target, grip):
                _FakeBackend.calls.append(("snap", list(target), grip))

            def hold_step(self, target, grip, force=3000, max_velocity=1.0):
                _FakeBackend.calls.append(("hold", list(target), grip))

            def set_gripper(self, grip, reset=True):
                _FakeBackend.calls.append(("grip", grip, reset))

        rec = imitation.EpisodeRecorder()
        proxy = imitation.RecordingBackend(_FakeBackend(), rec,
                                           target_fn=lambda: [0.3, 0.4, 0.2])
        proxy.snap_joints([0.1] * 6, 0.02)
        proxy.hold_step([0.2] * 6, 0.01)
        proxy.set_gripper(0.0, reset=False)
        self.assertEqual(len(rec), 3)
        self.assertEqual([c[0] for c in _FakeBackend.calls], ["snap", "hold", "grip"])
        self.assertAlmostEqual(rec.last_grip, 0.0)
        ep = rec.finish(success=True)
        np.testing.assert_allclose(ep.obs[0, 14:17], [0.3, 0.4, 0.2], atol=1e-6)

    def test_bc_train_save_load_predict(self):
        rng = np.random.RandomState(0)
        X = rng.randn(64, policy.STATE_DIM + policy.ACTION_DIM).astype(np.float32) * 0.2
        X[:, 9:13] = [0, 0, 0, 1]                    # 四元数合法
        Y = (X[:, :policy.ACTION_DIM] * 0.5).astype(np.float32)
        pol = imitation.train_bc(X, Y, horizon=1, hidden=32, epochs=30,
                                 batch_size=32, verbose=False)
        obs = self._obs(q=X[0, :6])
        chunk = pol.predict_chunk(obs)
        self.assertEqual(len(chunk), 1)
        self.assertEqual(chunk.first.target_q.shape, (6,))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "bc.pt")
            pol.save(path)
            pol2 = imitation.BCPolicy(path)
            self.assertTrue(pol2.available())
            chunk2 = pol2.predict_chunk(obs)
        self.assertEqual(len(chunk2), 1)

    def test_bc_missing_weights_unavailable(self):
        pol = imitation.BCPolicy("/no/such/policy.pt")
        self.assertFalse(pol.available())
        with self.assertRaises(RuntimeError):
            pol.predict(self._obs())

    def test_rule_policy_adapter(self):
        rp = policy.RulePolicy(lambda obs: policy.Action(obs.q + 0.01, 0.0))
        chunk = rp.predict_chunk(self._obs(), 3)
        self.assertEqual(len(chunk), 3)
        np.testing.assert_allclose(chunk.first.target_q, 0.01, atol=1e-6)


class TestContractAndSettings(unittest.TestCase):
    """机读输出契约与统一环境变量读取（core.contract / core.settings）。"""

    def test_contract_output_byte_identical(self):
        # eval_policy / diag_e2e / grasp_seed_sweep 按这些标签正则解析，
        # 收敛到 contract 后必须逐字节不变。
        from core import contract
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            contract.early_fail("视觉未识别/无抓取点")
            contract.safety_stop("关节速度")
            contract.aborted()
            contract.acceptance("PURE_PHYSICAL", "纯物理", True, False, False)
            contract.policy_result(True, 0.1234, True, "scalpel")
        self.assertEqual(
            buf.getvalue(),
            "[验收结果] FAIL (提前中止: 视觉未识别/无抓取点)\n"
            "  [验收结果] FAIL (安全停机: 关节速度)\n"
            "  [验收结果] ABORTED（用户中止，不计入抓取结果）\n"
            "  [验收结果] PURE_PHYSICAL (纯物理)  力闭合=True 打滑=False 约束=否\n"
            "  [策略验收] SUCCESS  lift=123mm 力闭合=True target=scalpel\n")

    def test_settings_env_helpers_and_validation(self):
        from core import settings
        with mock.patch.dict(os.environ, {
                "X_B": "0", "X_F": "2.5", "X_I": "7", "X_L": "a, b,,c"}):
            self.assertFalse(settings.env_bool("X_B", True))
            self.assertTrue(settings.env_bool("X_MISSING", True))
            self.assertEqual(settings.env_float("X_F", 0), 2.5)
            self.assertEqual(settings.env_int("X_I", 0), 7)
            self.assertEqual(settings.env_list("X_L"), ["a", "b", "c"])
        with mock.patch.dict(os.environ, {"X_BAD": "abc"}):
            with self.assertRaises(settings.ConfigError):
                settings.env_float("X_BAD", 0)
            with self.assertRaises(settings.ConfigError):
                settings.env_int("X_BAD", 0)


class TestRepositoryLayout(unittest.TestCase):
    """保守目录整理的路径与硬件安全契约。"""

    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def _path(self, relative):
        return os.path.join(self.ROOT, *relative.split("/"))

    def _read(self, relative):
        with open(self._path(relative), encoding="utf-8") as f:
            return f.read()

    def _load(self, name, relative):
        spec = importlib.util.spec_from_file_location(name, self._path(relative))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_approved_layout_paths(self):
        for relative in (
                "scripts/real/rs_viewer.py", "scripts/real/validate_piper_setup.py",
                "scripts/real/piper_home.py", "docs/forceps_fix/spec.md",
                "docs/forceps_fix/tasks.md",
                "docs/incidents/2026-11-25_piper_runtime_fault.md",
                "docs/handoffs/2026-11-25_piper_snapshot.md"):
            self.assertTrue(os.path.isfile(self._path(relative)), relative)
        for relative in ("real_data/rs_viewer.py", "real_data/validate_piper_setup.py",
                         "real_data/piper_home.py", "spec.md", "tasks.md",
                         "debug-piper-runtime-fault.md"):
            self.assertFalse(os.path.exists(self._path(relative)), relative)

    def test_launchers_use_current_paths_and_disable_gripper(self):
        setup = self._read("launch/start_setup_check.bat")
        self.assertIn('set "VALIDATE_GRIPPER=0"', setup)
        self.assertIn(r"scripts\real\validate_piper_setup.py", setup)
        self.assertIn(r"scripts\real\rs_viewer.py", self._read("launch/start_viewer.bat"))
        self.assertIn('cd /d "%~dp0"', self._read("run_demo.bat"))

    def test_launcher_hub_targets_exist(self):
        hub = self._load("launcher_hub_layout", "scripts/launcher_hub.py")
        for _group, apps in hub.APPS:
            for app in apps:
                self.assertTrue(os.path.isfile(self._path("launch/" + app["bat"])), app)

    def test_rs_viewer_import_does_not_load_realsense(self):
        with mock.patch.dict(sys.modules, {"pyrealsense2": None}):
            viewer = self._load("rs_viewer_layout", "scripts/real/rs_viewer.py")
        self.assertFalse(hasattr(viewer, "rs"))
        self.assertEqual(os.path.normpath(viewer.DATA_DIR),
                         os.path.normpath(self._path("real_data/camera")))

    def test_validate_import_does_not_construct_driver(self):
        with mock.patch.object(PiperDriver, "__init__",
                               side_effect=AssertionError("不得实例化真机驱动")) as ctor:
            self._load("validate_piper_layout", "scripts/real/validate_piper_setup.py")
        ctor.assert_not_called()

    def test_handoff_local_links_exist(self):
        text = self._read("HANDOFF.md")
        for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)", text):
            if "://" in target or target.startswith(("#", "mailto:")):
                continue
            target = target.split("#", 1)[0]
            self.assertTrue(os.path.exists(self._path(target)), target)


class TestOfflinePipelineIntegration(unittest.TestCase):
    """6D 候选与腕部可选 provider 接入；默认不改变原执行链。"""

    def test_pose6d_source_uses_registered_segments(self):
        pose = np.eye(4)
        pose[:3, 3] = [0.50, 0.50, 0.15]
        gp = dg.predict_grasp_params(
            None, "scalpel", source="pose6d",
            perceived={"scalpel": {"pose": pose}})
        self.assertEqual(gp.source, "pose6d")
        self.assertAlmostEqual(gp.z, 0.15)
        self.assertAlmostEqual(gp.width, dg.TOOL_SPECS["scalpel"]["width"])
        self.assertTrue(gp.alts)
        self.assertTrue(0.50 <= (gp.x - 0.50 + 0.058) / 0.170 <= 0.82)

    def test_pose6d_source_requires_pose(self):
        with self.assertRaisesRegex(RuntimeError, "6D 位姿"):
            dg.predict_grasp_params(None, "scalpel", source="pose6d",
                                    perceived={"scalpel": {}})

    def test_wrist_provider_threshold_and_limit(self):
        from core import grasp_pipeline as pipeline
        host = SimpleNamespace(SafetyStop=RuntimeError)
        host.WRIST_TARGET_PROVIDER = lambda _tool: [0.501, 0.500]
        with mock.patch.dict(os.environ, {"WRIST_REFINE_ENABLE": "1"}):
            self.assertTrue(np.allclose(
                pipeline._wrist_refine_offset(host, "scalpel", [0.5, 0.5]), 0.0))
            host.WRIST_TARGET_PROVIDER = lambda _tool: [0.540, 0.500]
            delta = pipeline._wrist_refine_offset(host, "scalpel", [0.5, 0.5])
        self.assertAlmostEqual(float(delta[0]), 0.015)
        self.assertAlmostEqual(float(delta[1]), 0.0)

    def test_wrist_enabled_without_provider_fails_closed(self):
        from core import grasp_pipeline as pipeline
        host = SimpleNamespace(SafetyStop=RuntimeError)
        with mock.patch.dict(os.environ, {"WRIST_REFINE_ENABLE": "1"}):
            with self.assertRaisesRegex(RuntimeError, "WRIST_TARGET_PROVIDER"):
                pipeline._wrist_refine_offset(host, "scalpel", [0.5, 0.5])

    def test_probe_revalidation_requires_bilateral_force(self):
        from core import grasp_pipeline as pipeline
        backend = SimpleNamespace(contact_sides=lambda _tool: (1, 1, 0.6, 0.7))
        self.assertTrue(pipeline._has_bilateral_contact(backend, 3, 0.5))
        for sides in (None, (0, 0, 0.0, 0.0), (1, 0, 2.0, 0.0),
                      (1, 1, 0.5, 2.0)):
            backend.contact_sides = lambda _tool, value=sides: value
            self.assertFalse(pipeline._has_bilateral_contact(backend, 3, 0.5))

    def test_collision_gate_does_not_merge_finger_aabbs(self):
        """两指之间空区里的邻近器械不能被合并后的大包围盒误判。"""
        from core import grasp_pipeline as pipeline
        link_boxes = {
            1: ((0.0, 0.0, 0.20), (0.10, 0.10, 0.30)),
            2: ((0.40, 0.0, 0.20), (0.50, 0.10, 0.30)),
        }
        obstacle = ((0.20, 0.0, 0.20), (0.30, 0.10, 0.30))

        def fake_aabb(body, link=None):
            return link_boxes[link] if body == 1 else obstacle

        with mock.patch.dict(os.environ, {"SAFETY_ENABLE": "1"}):
            monitor = safety.SafetyMonitor()
        host = SimpleNamespace(
            SAFETY=monitor,
            GRIPPER=SimpleNamespace(finger_links=(1, 2), base_link=-1),
            BACKEND=SimpleNamespace(is_real=False),
            TABLE_HEIGHT=0.15,
            SafetyStop=RuntimeError,
        )
        st = SimpleNamespace(tools={"scalpel": 10, "forceps": 11})
        with mock.patch.object(pipeline.p, "getAABB", side_effect=fake_aabb):
            pipeline._collision_gate(host, SimpleNamespace(id=1), st, 11,
                                     (0.25, 0.05, 0.20))


class TestRepoConsistency(unittest.TestCase):
    """防止"改动只改一半"的回归：默认开关、启动器、配置文档、注册表一致性。"""

    def _root(self, *parts):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(root, *parts)

    def test_bc_control_fixes_default_on_and_miss_retry_off(self):
        # 力控停止只在网络置信度足够且双侧接触时生效；抓空重试仍保持关闭。
        self.assertTrue(dg.BC_FORCE_CLOSE_STOP)
        self.assertFalse(dg.BC_MISS_RETRY)
        self.assertTrue(dg.BC_REACTIVE_T2)
        self.assertEqual(dg.POLICY_STALL_GUARD_BC_TOOLS,
                         {"scalpel", "hemostat", "forceps"})

    def test_perception_legacy_and_force_defaults(self):
        # 2026-11-29 perception 8 项回退修复：
        #   forceps 关力控（perception/network 均 20/20）；
        #   perception 源 + hemostat 跳过三项仿真真值启发式（13/20 → 19/20）；
        #   network/规则源必须保留力控与守卫，故不能全局关闭。
        self.assertEqual(dg.FORCE_TARGET_PER_TOOL.get("forceps"), 0.0)
        self.assertIn("hemostat", dg.PERCEPTION_LEGACY_TOOLS)
        self.assertTrue(dg._perception_legacy_target("hemostat", "perception"))
        self.assertFalse(dg._perception_legacy_target("hemostat", "network"))
        self.assertFalse(dg._perception_legacy_target("forceps", "perception"))
        old_tool, old_src = dg._CURRENT_GRASP_TOOL, dg._CURRENT_GRASP_SOURCE
        try:
            dg._set_current_grasp_tool("hemostat", "perception")
            self.assertEqual(dg._active_force_target(), 0.0)
            dg._set_current_grasp_tool("hemostat", "network")
            self.assertGreater(dg._active_force_target(), 0.0)
        finally:
            dg._CURRENT_GRASP_TOOL = old_tool
            dg._CURRENT_GRASP_SOURCE = old_src

    def test_main_has_no_undefined_registry_alias(self):
        """main 的 VLA 白名单必须走已导入的 _tr，不能再裸用 tool_registry。

        2026-11-29 修：循环里导入的是 `from core import tool_registry as _tr`，
        但两处 `_valid_keys` 写成裸 `tool_registry.REGISTRY...`，一旦走到 VLA 抓取
        意图就 NameError（headless 自动抓取回归覆盖不到该分支）。
        """
        with open(self._root("demo_grasp.py"), "r", encoding="utf-8") as f:
            tree = ast.parse(f.read())
        main = next(n for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name == "main")
        bare = [n for n in ast.walk(main)
                if isinstance(n, ast.Name) and n.id == "tool_registry"]
        self.assertEqual(bare, [])

    def test_launchers_have_no_personal_path(self):
        bats = [self._root("run_demo.bat")]
        launch_dir = self._root("launch")
        bats += [os.path.join(launch_dir, n) for n in sorted(os.listdir(launch_dir))
                 if n.endswith(".bat")]
        self.assertEqual(len(bats), 12)
        for path in bats:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            self.assertNotIn("C:\\Users\\", text, path)
            self.assertIn("PYTHON_EXE", text, path)

    def test_python_sources_have_no_personal_path(self):
        """除 tests/ 自身外，所有 .py 不得写死 C:\\Users\\ 个人路径。

        2026-11-29 修：monitor_app.py 曾默认写死 Desktop 下的 ArmRobotUA.exe，
        启动器测试只扫 .bat 漏掉了它；现改为 ARM_UA_EXE / ~/Desktop 默认。
        """
        files = [self._root("demo_grasp.py")]
        for sub in ("core", "scripts"):
            for dirpath, _dirs, names in os.walk(self._root(sub)):
                files += [os.path.join(dirpath, n) for n in names if n.endswith(".py")]
        for path in files:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                self.assertNotIn("C:\\Users\\", f.read(), path)

    def test_config_doc_covers_all_env_vars(self):
        with open(self._root("docs", "CONFIG.md"), "r", encoding="utf-8") as f:
            documented = set(re.findall(r"\b([A-Z][A-Z0-9_]{2,})\b", f.read()))
        files = [self._root("demo_grasp.py")]
        for sub in ("core", "scripts"):
            for dirpath, _dirs, names in os.walk(self._root(sub)):
                files += [os.path.join(dirpath, n) for n in names if n.endswith(".py")]
        used = set()
        for path in files:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                tree = ast.parse(f.read())
            for node in ast.walk(tree):
                if (isinstance(node, ast.Call) and
                        isinstance(node.func, ast.Attribute) and
                        node.func.attr == "get" and
                        isinstance(node.func.value, ast.Attribute) and
                        node.func.value.attr == "environ" and
                        node.args and isinstance(node.args[0], ast.Constant) and
                        isinstance(node.args[0].value, str)):
                    used.add(node.args[0].value)
        self.assertEqual(sorted(used - documented), [])

    def test_grasp_crop_is_centered(self):
        self.assertEqual(gn.CROP_X0, (perception.IMG_W - gn.NET_W) // 2)
        self.assertEqual(gn.CROP_Y0, (perception.IMG_H - gn.NET_H) // 2)

    def test_safe_zone_adjust_matches_refine(self):
        depth = np.full((perception.IMG_H, perception.IMG_W), 1.0, np.float32)
        pr = {"mask": np.ones(depth.shape, bool), "pos": (0.50, 0.50, 0.15),
              "yaw": 0.0, "length": 0.170}
        spec = dg.TOOL_SPECS["scalpel"]
        u, v = perception.IMG_W / 2.0, perception.IMG_H / 2.0
        with mock.patch.object(dg, "_calib_samples", return_value=[]):
            refined = dg._refine_network_candidate(u, v, 0.0, 0.01, depth, pr,
                                                   "scalpel", spec)
            raw = perception.backproject(np.array([u]), np.array([v]),
                                         np.array([1.0]))[0]
            expected, info = dg._safe_zone_adjust(
                raw, pr, spec, "scalpel", depth, 0.5 * 0.170 - 0.020)
        self.assertIsNotNone(refined)
        np.testing.assert_allclose(refined["pos"], expected)
        self.assertLessEqual(abs(expected[0] - 0.50), 0.5 * 0.170 - 0.020 + 1e-6)
        # 正、负两侧越界都必须朝质心回移，不能只覆盖默认相机碰巧落在正侧的情况。
        with mock.patch.object(dg, "_calib_samples", return_value=[]):
            for along in (-0.10, 0.10):
                clamped, limit_info = dg._safe_zone_adjust(
                    np.array([0.50 + along, 0.50, 0.15]), pr, spec,
                    "scalpel", depth, 0.5 * 0.170 - 0.020)
                self.assertAlmostEqual(
                    clamped[0], 0.50 + math.copysign(0.065, along))
                self.assertLess(limit_info["limit_mm"] * along, 0.0)

    def test_safe_zone_adjust_mirror_picks_narrow_side(self):
        depth = np.ones((12, 12), np.float32)
        pr = {"mask": np.ones((12, 12), bool), "pos": (0.50, 0.50, 0.15),
              "yaw": 0.0, "length": 0.179}
        spec = dg.TOOL_SPECS["hemostat"]
        samples = [(0.2, 1.0), (0.5, 0.2), (0.8, 1.0)]
        with mock.patch.object(dg, "_calib_samples", return_value=samples), \
                mock.patch.object(dg, "_mask_local_width", side_effect=[0.020, 0.005]):
            pos, info = dg._safe_zone_adjust(
                np.array([0.50, 0.50, 0.15]), pr, spec, "hemostat", depth, 0.0695)
        self.assertTrue(info["mirror"])
        self.assertLess(info["calib_mm"], 0)
        self.assertLess(pos[0], 0.50)

    def test_registry_prompts_and_geometry_match(self):
        from core import tool_registry
        reg = tool_registry.REGISTRY
        for c in reg.classes(True):
            key = c["key"]
            self.assertEqual(open_vocab._EN_PROMPTS[key],
                             c.get("prompt_en") or f"a surgical {key}")
        # 几何一致性对启用与 staged 类都要成立：注册表写错尺寸时不能只在
        # 启用后才暴露。staged 类（current: scissors）也必须与仿真几何一致。
        for c in reg.all_classes():
            key = c["key"]
            if key not in dg.TOOL_SPECS:
                continue
            for field in ("width", "height", "mass"):
                self.assertAlmostEqual(c["geometry"][field],
                                       dg.TOOL_SPECS[key][field], places=9)

    def test_staged_scissors_geometry_consistent(self):
        """手术剪几何已就绪但保持 disabled：3 类权重不能直接扩成 4 类。"""
        from core import tool_registry
        c = tool_registry.REGISTRY.by_key("scissors")
        self.assertIsNotNone(c)
        self.assertFalse(c["enabled"])
        self.assertIn("scissors", dg.TOOL_SPECS)
        spec = dg.TOOL_SPECS["scissors"]
        (x0, x1), _, _ = tool_model.tool_bounds(spec)
        self.assertAlmostEqual(x1 - x0, c["geometry"]["length"], places=9)
        # width 是"抓取段宽度"，不是含指环的总体横向跨度
        self.assertAlmostEqual(c["grasp"]["segments"][0]["width"],
                               spec["width"], places=9)

    def test_segnet_head_matches_enabled_class_count(self):
        """分割权重输出维度必须等于启用类别数，防止启用新类后权重静默错位。"""
        import torch
        for path in (seg_net.MODEL_PATH, seg_net.METAL_WEIGHT):
            if not os.path.exists(path):
                continue
            sd = torch.load(path, map_location="cpu")
            self.assertIn("head.weight", sd)
            self.assertEqual(int(sd["head.weight"].shape[0]), seg_net.N_CLASS,
                             f"{os.path.basename(path)} 输出类别数与注册表不一致；"
                             f"启用新器械前需重训该权重")

    def test_drape_color_is_cyan_blue(self):
        """仿真手术布必须是与现场一致的亮青蓝，而不是旧绿色。"""
        r, g, b = dg.CFG.DRAPE_RGB
        self.assertGreater(b, 0.5)
        self.assertGreater(b, r)
        self.assertGreater(g, r)

    def test_vla_parses_scissors(self):
        self.assertEqual(vla.match_tool("抓取手术剪"), "scissors")
        self.assertEqual(vla.match_tool("把剪刀拿起来"), "scissors")


if __name__ == "__main__":
    unittest.main(verbosity=2)
