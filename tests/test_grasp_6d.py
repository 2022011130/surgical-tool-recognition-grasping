# -*- coding: utf-8 -*-
"""P4 离线抓取候选、阈值修正与随臂手眼变换的合成测试。"""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import calibration_chain as cc
from core import grasp_6d as g6


def _rotation(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def _pose(R=None, t=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = t
    return T


def _tool_spec():
    # 局部 X 边界 [-0.06, 0.10]，避免把工具基座误当几何中点。
    return {
        "width": 0.010,
        "parts": [{"type": "box", "half": [0.08, 0.005, 0.002],
                   "pos": [0.02, 0.0, 0.0]}],
    }


def _flat_tool_pose():
    return _pose(_rotation([0.0, 0.0, 1.0], 0.4), [0.50, -0.10, 0.03])


class TestGraspCandidates(unittest.TestCase):
    def test_rotation_translation_and_segment_candidates(self):
        T = _flat_tool_pose()
        grasp = {"segments": [{"t0": 0.20, "t1": 0.80, "width": 0.010}]}
        candidates = g6.generate_grasp_candidates(
            T, _tool_spec(), grasp, max_opening=0.085, endpoint_inset=0.15)
        self.assertEqual(len(candidates), 3)
        self.assertEqual(candidates[0].score, 1.0)
        self.assertAlmostEqual(candidates[0].t, 0.50)
        self.assertEqual([c.segment_index for c in candidates], [0, 0, 0])
        for candidate in candidates:
            self.assertGreater(candidate.t, 0.20)
            self.assertLess(candidate.t, 0.80)
            x_local = -0.06 + candidate.t * 0.16
            expected = T @ np.array([x_local, 0.0, 0.0, 1.0])
            np.testing.assert_allclose(candidate.position, expected[:3], atol=1e-12)
            self.assertAlmostEqual(candidate.yaw, 0.4)
            self.assertAlmostEqual(candidate.width, 0.010)
        self.assertTrue(all(candidates[i].score >= candidates[i + 1].score
                            for i in range(len(candidates) - 1)))

    def test_grasp_param_conversion_uses_existing_alts_contract(self):
        candidates = g6.generate_grasp_candidates(
            _flat_tool_pose(), _tool_spec(),
            [{"t0": 0.2, "t1": 0.8, "width": 0.010}], max_opening=0.085)
        gp = g6.candidates_to_grasp_param(candidates, source="test-6d")
        self.assertEqual(gp.source, "test-6d")
        self.assertAlmostEqual(gp.x, candidates[0].position[0])
        self.assertAlmostEqual(gp.y, candidates[0].position[1])
        self.assertAlmostEqual(gp.z, candidates[0].position[2])
        self.assertAlmostEqual(gp.roll, math.pi)
        self.assertAlmostEqual(gp.pitch, math.pi / 2.0)
        self.assertAlmostEqual(gp.yaw, candidates[0].yaw)
        self.assertAlmostEqual(gp.width, candidates[0].width)
        self.assertEqual(len(gp.alts), 2)
        self.assertEqual(len(gp.alts[0]), 5)
        self.assertAlmostEqual(gp.alts[0][0], candidates[1].position[0])

    def test_overwide_segments_are_skipped(self):
        grasp = {"segments": [
            {"t0": 0.0, "t1": 0.2, "width": 0.090},
            {"t0": 0.3, "t1": 0.6, "width": 0.008},
        ]}
        candidates = g6.generate_grasp_candidates(
            _flat_tool_pose(), _tool_spec(), grasp, max_opening=0.085)
        self.assertEqual(len(candidates), 3)
        self.assertEqual({c.segment_index for c in candidates}, {1})
        self.assertTrue(all(c.width == 0.008 for c in candidates))
        self.assertEqual(g6.generate_grasp_candidates(
            _flat_tool_pose(), _tool_spec(), grasp["segments"][:1],
            max_opening=0.085), [])

    def test_tilted_tool_is_rejected(self):
        T = (_pose(_rotation([0.0, 0.0, 1.0], 0.4))
             @ _pose(_rotation([0.0, 1.0, 0.0], math.radians(31.0))))
        with self.assertRaisesRegex(ValueError, "近似平放"):
            g6.generate_grasp_candidates(
                T, _tool_spec(), [{"t0": 0.2, "t1": 0.8}],
                max_opening=0.085)

    def test_high_pose_uncertainty_is_rejected(self):
        for index, message in ((0, "平移标准差"), (4, "朝向标准差")):
            with self.subTest(index=index):
                cov = np.zeros((6, 6))
                cov[index, index] = (0.011 if index == 0
                                     else math.radians(11.0)) ** 2
                with self.assertRaisesRegex(ValueError, message):
                    g6.generate_grasp_candidates(
                        _flat_tool_pose(), _tool_spec(),
                        [{"t0": 0.2, "t1": 0.8}], max_opening=0.085,
                        pose_cov=cov)


class TestThresholdedOffset(unittest.TestCase):
    def test_small_residual_does_not_micro_adjust(self):
        correction = g6.thresholded_offset(
            [0.101, 0.201], [0.100, 0.200], threshold_m=0.003)
        np.testing.assert_array_equal(correction, np.zeros(2))

    def test_residual_is_limited_without_changing_direction(self):
        correction = g6.thresholded_offset(
            [0.120, 0.200], [0.100, 0.200], max_correction_m=0.015)
        np.testing.assert_allclose(correction, [0.015, 0.0], atol=1e-12)
        correction = g6.thresholded_offset(
            [0.106, 0.208], [0.100, 0.200], max_correction_m=0.015)
        np.testing.assert_allclose(correction, [0.006, 0.008], atol=1e-12)


class TestEyeInHand(unittest.TestCase):
    @staticmethod
    def _synthetic_samples():
        T_gripper_camera = _pose(
            _rotation([1.0, -2.0, 0.5], 0.6), [0.04, -0.025, 0.07])
        T_base_target = _pose(
            _rotation([0.2, 0.5, -0.1], -0.4), [0.40, 0.20, 0.10])
        arm_samples = [
            ([1.0, 0.0, 0.0], 25.0, [0.30, -0.10, 0.50]),
            ([0.0, 1.0, 0.0], -30.0, [0.36, 0.08, 0.46]),
            ([0.0, 0.0, 1.0], 40.0, [0.28, 0.16, 0.54]),
            ([1.0, 1.0, 0.0], -35.0, [0.42, -0.04, 0.58]),
            ([0.0, 1.0, 1.0], 55.0, [0.32, 0.20, 0.44]),
            ([1.0, -0.5, 1.0], 65.0, [0.45, 0.10, 0.52]),
        ]
        gripper_from_base = []
        camera_from_target = []
        for axis, angle_deg, translation in arm_samples:
            T_base_gripper = _pose(
                _rotation(axis, math.radians(angle_deg)), translation)
            T_gripper_base = np.linalg.inv(T_base_gripper)
            # 固定标定板：T_b_t = T_b_g T_g_c T_c_t。
            T_camera_target = (np.linalg.inv(T_gripper_camera)
                               @ T_gripper_base @ T_base_target)
            gripper_from_base.append(T_gripper_base)
            camera_from_target.append(T_camera_target)
        return T_gripper_camera, gripper_from_base, camera_from_target

    def test_synthetic_handeye_error(self):
        expected, gripper_from_base, camera_from_target = self._synthetic_samples()
        actual = cc.solve_eye_in_hand(gripper_from_base, camera_from_target)
        translation_error = float(np.linalg.norm(actual[:3, 3] - expected[:3, 3]))
        relative = actual[:3, :3] @ expected[:3, :3].T
        rotation_error = math.acos(min(1.0, max(
            -1.0, (float(np.trace(relative)) - 1.0) / 2.0)))
        self.assertLess(translation_error, 1e-6)
        self.assertLess(rotation_error, 1e-5)

    def test_handeye_rejects_insufficient_samples_and_rotation(self):
        _, gripper_from_base, camera_from_target = self._synthetic_samples()
        with self.assertRaisesRegex(ValueError, "至少需要 3"):
            cc.solve_eye_in_hand(gripper_from_base[:2], camera_from_target[:2])
        translated = [_pose(t=[0.1 * i, 0.0, 0.3]) for i in range(3)]
        with self.assertRaisesRegex(ValueError, "旋转变化不足"):
            cc.solve_eye_in_hand(translated, [np.eye(4)] * 3)

    def test_handeye_rejects_nonfinite_matrix(self):
        _, gripper_from_base, camera_from_target = self._synthetic_samples()
        gripper_from_base[0][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN/Inf"):
            cc.solve_eye_in_hand(gripper_from_base, camera_from_target)

    def test_wrist_pixels_to_base(self):
        T_gripper_camera = _pose(
            _rotation([0.2, 1.0, -0.3], 0.35), [0.03, -0.02, 0.05])
        T_base_gripper = _pose(
            _rotation([1.0, 0.3, 0.2], -0.5), [0.40, -0.10, 0.60])
        intrinsics = (600.0, 610.0, 320.0, 240.0)
        camera_points = np.array([[0.02, -0.01, 0.50],
                                  [-0.03, 0.04, 0.80]])
        fx, fy, cx, cy = intrinsics
        pixels = np.column_stack([
            fx * camera_points[:, 0] / camera_points[:, 2] + cx,
            -fy * camera_points[:, 1] / camera_points[:, 2] + cy,
        ])
        actual = cc.wrist_pixels_to_base(
            pixels, camera_points[:, 2], intrinsics,
            T_base_gripper, T_gripper_camera)
        gripper_points = cc.apply_rigid(
            T_gripper_camera[:3, :3], T_gripper_camera[:3, 3], camera_points)
        expected = cc.apply_rigid(
            T_base_gripper[:3, :3], T_base_gripper[:3, 3], gripper_points)
        np.testing.assert_allclose(actual, expected, atol=1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
