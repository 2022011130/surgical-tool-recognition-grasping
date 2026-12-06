# -*- coding: utf-8 -*-
"""6D 位姿离线评估；无输入时运行明确标注的合成数据，不加载模型或机器人。"""
import argparse
import copy
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core import grasp_6d  # noqa: E402


def _rotation_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def synthetic_data():
    """构造可手算的真值/估计位姿，包含一个 180 度 yaw 等效样本。"""
    points = [[0.0, 0.0, 0.0], [0.10, 0.0, 0.0],
              [0.0, 0.02, 0.0], [0.0, 0.0, 0.01]]
    gt = np.eye(4)
    gt[:3, :3] = _rotation_z(0.3)
    gt[:3, 3] = [0.40, -0.10, 0.03]

    exact = gt.copy()
    symmetric = gt @ np.block([
        [_rotation_z(math.pi), np.zeros((3, 1))],
        [np.zeros((1, 3)), np.ones((1, 1))],
    ])
    near = gt.copy()
    near[:3, :3] = gt[:3, :3] @ _rotation_z(math.radians(2.0))
    near[:3, 3] += [0.02, 0.0, 0.0]
    far = gt.copy()
    far[:3, :3] = gt[:3, :3] @ _rotation_z(math.radians(10.0))
    far[:3, 3] += [0.08, 0.0, 0.0]
    return {
        "model_points": points,
        "samples": [
            {"id": "exact", "T_gt": gt.tolist(), "T_est": exact.tolist()},
            {"id": "yaw_180_equivalent", "T_gt": gt.tolist(),
             "T_est": symmetric.tolist(), "symmetry": {"yaw_period_deg": 180.0}},
            {"id": "within_threshold", "T_gt": gt.tolist(), "T_est": near.tolist()},
            {"id": "outside_threshold", "T_gt": gt.tolist(), "T_est": far.tolist()},
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="ADD/ADD-S 与可配置 5cm/5deg 离线评估")
    parser.add_argument("--input", help="含 model_points/samples 的 JSON；缺省用合成数据")
    parser.add_argument("--output", help="可选报告输出 JSON，父目录须已存在")
    parser.add_argument("--translation-threshold-m", type=float, default=None)
    parser.add_argument("--rotation-threshold-deg", type=float, default=None)
    args = parser.parse_args(argv)

    if args.input:
        with open(args.input, "r", encoding="utf-8") as stream:
            data = json.load(stream)
        data_source = "input_json"
    else:
        data = synthetic_data()
        data_source = "synthetic"
    translation = args.translation_threshold_m
    if translation is None:
        translation = data.get("translation_threshold_m", 0.05)
    rotation = args.rotation_threshold_deg
    if rotation is None:
        rotation = data.get("rotation_threshold_deg", 5.0)
    report = grasp_6d.evaluate_pose6d(
        copy.deepcopy(data.get("samples")), data.get("model_points"),
        data.get("symmetry"), translation, rotation)
    report["data_source"] = data_source
    rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        output = os.path.abspath(args.output)
        if not os.path.isdir(os.path.dirname(output)):
            raise FileNotFoundError(f"报告输出目录不存在：{os.path.dirname(output)}")
        with open(output, "w", encoding="utf-8") as stream:
            stream.write(rendered + "\n")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
