# -*- coding: utf-8 -*-
"""P2 分割栈：动态类别数、注册表 ID 与训练辅助函数回归测试。"""
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import perception
from core import seg_net as sg
from scripts.sim import collect_seg_data as cs
from scripts.sim import train_seg_net as ts


class TestSegNetDynamicClasses(unittest.TestCase):
    def test_forward_with_five_classes(self):
        model = sg.SegNet(width=4, n_class=5).eval()
        with torch.no_grad():
            out = model(torch.zeros(1, 4, 64, 64))
        self.assertEqual(tuple(out.shape), (1, 5, 64, 64))

    def test_load_model_infers_width_and_class_count(self):
        model = sg.SegNet(width=4, n_class=5)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "five_class.pt")
            torch.save(model.state_dict(), path)
            try:
                loaded = sg.load_model(path)
                self.assertEqual(loaded.width, 4)
                self.assertEqual(loaded.n_class, 5)
                self.assertEqual(loaded.head.out_channels, 5)
            finally:
                sg._MODEL_CACHE.pop(path, None)

    def test_ensemble_rejects_mismatched_class_counts(self):
        model_def = sg.SegNet(width=2, n_class=4)
        model_metal = sg.SegNet(width=2, n_class=5)
        rgb = np.zeros((perception.IMG_H, perception.IMG_W, 3), np.uint8)
        depth = np.ones((perception.IMG_H, perception.IMG_W), np.float32)
        with tempfile.TemporaryDirectory() as td:
            metal_path = os.path.join(td, "metal.pt")
            torch.save(model_metal.state_dict(), metal_path)
            with mock.patch.object(sg, "METAL_WEIGHT", metal_path), \
                    mock.patch.object(sg, "_cached_load",
                                      side_effect=lambda path: model_metal
                                      if path == metal_path else model_def):
                with self.assertRaisesRegex(ValueError, "输出类别数不一致"):
                    sg.infer_ensemble(rgb, depth)


class TestDynamicClassDataAndTraining(unittest.TestCase):
    def test_collect_classes_include_staged_scissors_id(self):
        classes = cs.resolve_classes("scalpel,hemostat,forceps,scissors")
        self.assertIn("scissors", classes)
        self.assertEqual(cs.CLS_ID["scissors"], 4)
        self.assertEqual(cs.n_class_for(classes), 5)
        self.assertNotIn("scissors", cs.resolve_classes())

    def test_dice_loss_supports_five_classes(self):
        logits = torch.zeros(2, 5, 4, 4, requires_grad=True)
        target = torch.zeros(2, 4, 4, dtype=torch.int64)
        target[:, 0, 0] = 4
        loss = ts.dice_loss(logits, target, n_class=5)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_class_weights_supports_scissors_id(self):
        mask = np.zeros((4, 4), np.uint8)
        mask[0, 0] = 4
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "sample.npz")
            np.savez_compressed(path, mask=mask)
            weights = ts.class_weights([path], [0], n_class=5, required_ids=[4])
        self.assertEqual(tuple(weights.shape), (5,))
        self.assertTrue(torch.isfinite(weights).all())
        self.assertGreater(float(weights[4]), 0.0)

    def test_class_weights_rejects_missing_required_class(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "sample.npz")
            np.savez_compressed(path, mask=np.zeros((4, 4), np.uint8))
            with self.assertRaisesRegex(ValueError, "没有前景像素"):
                ts.class_weights([path], [0], n_class=5, required_ids=[4])

    def test_class_weights_rejects_out_of_range_required_id(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "sample.npz")
            np.savez_compressed(path, mask=np.zeros((4, 4), np.uint8))
            with self.assertRaisesRegex(ValueError, "超出 n_class 范围"):
                ts.class_weights([path], [0], n_class=5, required_ids=[5])

    def test_evaluate_supports_five_classes(self):
        model = torch.nn.Conv2d(4, 5, 1)
        ds = [(torch.zeros(4, 4, 4), torch.full((4, 4), 4, dtype=torch.int64))]
        iou, acc, fg_iou = ts.evaluate(model, ds, n_class=5)
        self.assertEqual(iou.shape, (5,))
        self.assertGreaterEqual(acc, 0.0)
        self.assertLessEqual(acc, 1.0)
        self.assertGreaterEqual(fg_iou, 0.0)
        self.assertLessEqual(fg_iou, 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
