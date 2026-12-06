# -*- coding: utf-8 -*-
"""实例级 YOLOv8-seg 评估：mask AP50/AP50:95、混淆矩阵与覆盖分层。"""
import argparse
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("YOLO_OFFLINE", "1")

import numpy as np

from core import instance_seg as ins
from core import training as tr


def _load_split_frames(data, split_manifest=None, split="test", load_image=True, split_index=None):
    if split_index:
        if split_manifest:
            raise ValueError("--split-index 与 --split-manifest 不能同时使用")
        if split == "test":
            raise ValueError("test 必须使用 --split-manifest 逐帧校验冻结 NPZ")
        with open(split_index, encoding="utf-8") as f:
            index = json.load(f)
        if index.get("sample_gate") != "passed":
            raise ValueError("split-index 未通过逐样本门禁")
        session_splits = {}
        for row in index.get("frames", []):
            owners = session_splits.setdefault(row["session_id"], set())
            owners.add(row["split"])
            if len(owners) > 1:
                raise ValueError(f"split-index 场次跨集合: {row['session_id']}")
        core_split = "val" if split == "validation" else split
        if core_split not in ("train", "val"):
            raise ValueError("split-index 仅支持 train/val/validation")
        rows = [row for row in index["frames"] if row["split"] == core_split]
        if not rows:
            raise ValueError(f"split-index 的 {core_split} 为空")
        return [ins.read_frame(row["source"], load_image=load_image) for row in rows]
    if not split_manifest:
        return ins.load_frames(data, load_image=load_image)
    if not os.path.isfile(split_manifest):
        raise FileNotFoundError(f"冻结 split 清单不存在: {split_manifest}")
    files = [os.path.abspath(f) for f in sorted(ins.list_npz(data))]
    result, _ = tr.formal_session_split(files, os.path.abspath(split_manifest))
    core_split = "validation" if split in ("val", "validation") else split
    if core_split not in ("train", "validation", "test"):
        raise ValueError("split 仅支持 train/val/validation/test")
    return [ins.read_frame(files[index], load_image=load_image) for index in result[core_split]]


def _predict_with_model(model_spec, frames, args):
    from ultralytics import YOLO
    from scripts.sim.train_yolo_seg import _model_spec, resolve_device

    device = resolve_device(args.device)
    model = YOLO(_model_spec(model_spec), task="segment")
    channels = int(model.model.yaml.get("channels", 3))
    if channels not in (3, 4):
        raise ValueError(f"仅支持 3/4 通道 YOLO 权重，实际 {channels}")
    predictions = []
    for frame in frames:
        if frame["rgb"] is None:
            raise ValueError(f"{frame['path']}: 模型评估需要 rgb")
        if channels == 4:
            if frame["depth"] is None:
                raise ValueError(f"{frame['path']}: 四通道模型需要 depth")
            source = ins.encode_bgrd(frame["rgb"], frame["depth"])
        else:
            source = np.ascontiguousarray(frame["rgb"][..., ::-1])
        result = model.predict(source=source, imgsz=args.imgsz, conf=args.conf, iou=args.nms_iou,
                               max_det=args.max_det, device=("cpu" if device.type == "cpu" else device.index),
                               verbose=False)[0]
        predictions.append(ins.ultralytics_result_instances(result, frame["shape"]))
    return predictions, channels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="GT 实例 NPZ 文件或目录")
    ap.add_argument("--split-manifest", default=None,
                    help="core.training 正式冻结清单；加载前校验集合一致性和 test SHA256")
    ap.add_argument("--split-index", default=None,
                    help="新版 split.json；仅用于 train/val 联合补充场次，test 必须使用冻结清单")
    ap.add_argument("--split", choices=["train", "val", "validation", "test"], default="test",
                    help="配合 --split-manifest 选择源 NPZ；val 映射 core validation")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="本地 YOLO seg pt 或内置 YAML（YAML 仅随机权重自检）")
    source.add_argument("--predictions", help="同 stem 的实例 NPZ 或 YOLO seg txt 文件/目录")
    ap.add_argument("--device", default="auto", help="auto/cpu/cuda/cuda:N")
    ap.add_argument("--imgsz", type=int, default=256)
    ap.add_argument("--conf", type=float, default=0.001,
                    help="AP 排序评估默认 0.001；部署过滤阈值应另行选择")
    ap.add_argument("--nms-iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--output", default=None, help="可选完整指标 JSON 输出路径")
    args = ap.parse_args()
    frames = _load_split_frames(args.data, args.split_manifest, args.split,
                                load_image=bool(args.model), split_index=args.split_index)
    if args.predictions:
        predictions = ins.load_predictions(args.predictions, frames)
        channels = None
        prediction_source = os.path.abspath(args.predictions)
    else:
        predictions, channels = _predict_with_model(args.model, frames, args)
        prediction_source = args.model
    metrics = ins.evaluate_instances(frames, predictions, stratify=True)
    metrics["prediction_source"] = prediction_source
    metrics["model_channels"] = channels
    metrics["evaluation_config"] = {"conf": args.conf, "nms_iou": args.nms_iou,
                                    "max_det": args.max_det, "imgsz": args.imgsz}
    if args.split_manifest:
        metrics["split_manifest"] = os.path.abspath(args.split_manifest)
        metrics["split"] = "val" if args.split == "validation" else args.split
    if args.split_index:
        metrics["split_index"] = os.path.abspath(args.split_index)
        metrics["split"] = "val" if args.split == "validation" else args.split
    text = json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        parent = os.path.dirname(os.path.abspath(args.output))
        os.makedirs(parent, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
