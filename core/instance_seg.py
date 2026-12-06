# -*- coding: utf-8 -*-
"""实例分割数据 IO、RGB-D 编码与实例级评估（不依赖 PyBullet/Torch）。"""
import json
import os
from dataclasses import dataclass

import cv2
import numpy as np

from core import tool_registry

IOU_THRESHOLDS = tuple(float(x) for x in np.round(np.arange(0.50, 0.951, 0.05), 2))
DEPTH_MIN_M = 0.85
DEPTH_MAX_M = 1.20


@dataclass
class Instance:
    class_id: int                 # 注册表 ID（1..4），不是 YOLO 的 0..3
    mask: np.ndarray
    score: float = 1.0
    instance_id: int = 0
    tool_key: str = ""


def fixed_class_map():
    """YOLO index = 注册表 class_id - 1；固定包含禁用/暂存类别。"""
    classes = sorted(tool_registry.REGISTRY.all_classes(), key=lambda c: c["id"])
    if [c["id"] for c in classes] != list(range(1, len(classes) + 1)):
        raise ValueError("实例分割要求注册表类别 ID 从 1 连续递增")
    return {c["key"]: int(c["id"]) for c in classes}


def class_names():
    mapping = fixed_class_map()
    return {cid - 1: tool_registry.REGISTRY.by_key(key)["name_cn"]
            for key, cid in mapping.items()}


def _meta_from_value(value):
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, np.ndarray):
        value = value.item() if value.ndim == 0 else value.tolist()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return json.loads(str(value)) if not isinstance(value, dict) else value


def _record_dict(record):
    if isinstance(record, dict):
        return record
    if isinstance(record, np.void) and record.dtype.names:
        return {name: record[name].item() if np.ndim(record[name]) == 0 else record[name].tolist()
                for name in record.dtype.names}
    raise ValueError("instances 必须是结构化数组或 JSON 记录列表")


def _instances_from_arrays(instance_mask, class_mask, records):
    records = [_record_dict(r) for r in records]
    by_id = {int(r["instance_id"]): r for r in records if r.get("instance_id") is not None}
    if len(by_id) != len(records):
        raise ValueError("instances.instance_id 必须唯一且完整")
    key_by_id = {v: k for k, v in fixed_class_map().items()}
    out = []
    for instance_id in sorted(int(x) for x in np.unique(instance_mask) if x > 0):
        pixels = instance_mask == instance_id
        record = by_id.get(instance_id, {})
        if "class_id" in record:
            class_id = int(record["class_id"])
        else:
            values = class_mask[pixels]
            values = values[values > 0]
            if not len(values):
                raise ValueError(f"实例 {instance_id} 缺少 class_id 且无法从旧 mask 推断")
            class_id = int(np.bincount(values).argmax())
        if class_id not in key_by_id:
            raise ValueError(f"未知注册表 class_id={class_id}")
        if class_mask is not None and class_mask.size:
            observed = class_mask[pixels]
            if np.any(observed != class_id):
                raise ValueError(f"实例 {instance_id} 与 mask 类别不一致")
        out.append(Instance(class_id=class_id, mask=pixels,
                            score=float(record.get("score", 1.0)), instance_id=instance_id,
                            tool_key=str(record.get("tool_key", key_by_id[class_id]))))
    return out


def read_frame(path, load_image=True):
    """读取新实例 NPZ；旧 NPZ 回退为每类一个实例，不用连通域拆并类别区域。"""
    path = os.fspath(path)
    meta = {}
    sidecar = os.path.splitext(path)[0] + ".json"
    with np.load(path, allow_pickle=False) as z:
        has_class_mask = "mask" in z
        class_mask = np.asarray(z["mask"], np.uint8) if has_class_mask else None
        records = []
        if "instances" in z:
            raw = z["instances"]
            if raw.dtype.names:
                records = list(raw)
            elif raw.size:
                records = _meta_from_value(raw)
        if "instance_mask" in z:
            instance_mask = np.asarray(z["instance_mask"])
            if instance_mask.ndim != 2 or instance_mask.dtype.kind not in "ui":
                raise ValueError(f"{path}: instance_mask 必须是二维无符号/整数数组")
            if class_mask is None:
                class_mask = np.zeros(instance_mask.shape, np.uint8)
            instances = _instances_from_arrays(instance_mask, class_mask if has_class_mask else None,
                                               records)
        else:
            if class_mask is None:
                raise ValueError(f"{path}: 缺少 mask/instance_mask")
            instance_mask = np.zeros(class_mask.shape, np.uint16)
            instances = []
            for class_id in sorted(int(x) for x in np.unique(class_mask) if x > 0):
                instance_id = len(instances) + 1
                pixels = class_mask == class_id
                instance_mask[pixels] = instance_id
                key = next(k for k, v in fixed_class_map().items() if v == class_id)
                instances.append(Instance(class_id, pixels, 1.0, instance_id, key))
        if "meta" in z:
            meta = _meta_from_value(z["meta"])
        rgb = np.asarray(z["rgb"]) if load_image and "rgb" in z else None
        depth = np.asarray(z["depth"], np.float32) if load_image and "depth" in z else None
    if os.path.isfile(sidecar):
        with open(sidecar, "r", encoding="utf-8") as f:
            meta = json.load(f)
    if rgb is not None and (rgb.ndim != 3 or rgb.shape[2] != 3):
        raise ValueError(f"{path}: rgb 必须为 HxWx3")
    if depth is not None and depth.shape != instance_mask.shape:
        raise ValueError(f"{path}: depth 与 instance_mask 尺寸不一致")
    return {"name": os.path.splitext(os.path.basename(path))[0], "path": path,
            "shape": instance_mask.shape, "instance_mask": instance_mask, "mask": class_mask,
            "instances": instances, "meta": meta, "rgb": rgb, "depth": depth}


def list_npz(path):
    path = os.fspath(path)
    files = ([path] if os.path.isfile(path) and path.lower().endswith(".npz") else
             sorted(os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(".npz"))
             if os.path.isdir(path) else [])
    if not files:
        raise FileNotFoundError(f"未找到 NPZ: {path}")
    return files


def load_frames(path, load_image=True):
    return [read_frame(f, load_image=load_image) for f in list_npz(path)]


def encode_depth_u8(depth, min_m=DEPTH_MIN_M, max_m=DEPTH_MAX_M):
    """真实深度通道的 8bit 编码：0=空洞，1..255 映射 min_m..max_m。"""
    if not max_m > min_m:
        raise ValueError("max_m 必须大于 min_m")
    depth = np.asarray(depth, np.float32)
    valid = np.isfinite(depth) & (depth > 0)
    scaled = np.rint((np.clip(depth, min_m, max_m) - min_m) * (254.0 / (max_m - min_m)))
    out = np.zeros(depth.shape, np.uint8)
    out[valid] = (1.0 + scaled[valid]).astype(np.uint8)
    return out


def decode_depth_u8(encoded, min_m=DEPTH_MIN_M, max_m=DEPTH_MAX_M):
    encoded = np.asarray(encoded, np.uint8)
    out = np.zeros(encoded.shape, np.float32)
    valid = encoded > 0
    out[valid] = min_m + (encoded[valid].astype(np.float32) - 1.0) * (max_m - min_m) / 254.0
    return out


def encode_bgrd(rgb, depth, min_m=DEPTH_MIN_M, max_m=DEPTH_MAX_M):
    """OpenCV/Ultralytics 真实四通道输入 B,G,R,D；不是把深度复制成伪 RGB。"""
    rgb = np.asarray(rgb, np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or np.asarray(depth).shape != rgb.shape[:2]:
        raise ValueError("RGB-D 尺寸不匹配")
    return np.concatenate([rgb[..., ::-1], encode_depth_u8(depth, min_m, max_m)[..., None]], axis=2)


def mask_iou(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if a.shape != b.shape:
        raise ValueError(f"mask 尺寸不一致: {a.shape} vs {b.shape}")
    union = int(np.logical_or(a, b).sum())
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def match_frame(predictions, ground_truth, threshold, same_class=True):
    """score 降序、每个预测贪心取当前最高 IoU 的未匹配 GT。"""
    order = sorted(range(len(predictions)), key=lambda i: (-predictions[i].score, i))
    used, matches = set(), []
    for pred_index in order:
        pred = predictions[pred_index]
        candidates = []
        for gt_index, gt in enumerate(ground_truth):
            if gt_index in used or (same_class and pred.class_id != gt.class_id):
                continue
            iou = mask_iou(pred.mask, gt.mask)
            if iou >= threshold:
                candidates.append((iou, gt_index))
        if candidates:
            iou, gt_index = max(candidates, key=lambda x: (x[0], -x[1]))
            used.add(gt_index)
            matches.append((pred_index, gt_index, iou))
    return matches


def _ap_for_class(frames, predictions, class_id, threshold):
    n_gt = sum(sum(gt.class_id == class_id for gt in frame["instances"]) for frame in frames)
    if n_gt == 0:
        return None, 0, 0
    ranked = []
    for frame_index, items in enumerate(predictions):
        ranked.extend((frame_index, pred_index, pred) for pred_index, pred in enumerate(items)
                      if pred.class_id == class_id)
    ranked.sort(key=lambda item: (-item[2].score, item[0], item[1]))
    matched = [set() for _ in frames]
    tp = np.zeros(len(ranked), np.float64)
    for rank, (frame_index, _, pred) in enumerate(ranked):
        candidates = []
        for gt_index, gt in enumerate(frames[frame_index]["instances"]):
            if gt.class_id != class_id or gt_index in matched[frame_index]:
                continue
            iou = mask_iou(pred.mask, gt.mask)
            if iou >= threshold:
                candidates.append((iou, gt_index))
        if candidates:
            _, gt_index = max(candidates, key=lambda x: (x[0], -x[1]))
            matched[frame_index].add(gt_index)
            tp[rank] = 1.0
    if not ranked:
        return 0.0, 0, 0
    fp = 1.0 - tp
    recall = np.cumsum(tp) / n_gt
    precision = np.cumsum(tp) / np.maximum(np.cumsum(tp + fp), 1e-12)
    ap = np.mean([precision[recall >= r].max() if np.any(recall >= r) else 0.0
                  for r in np.linspace(0.0, 1.0, 101)])
    return float(ap), int(tp.sum()), int(fp.sum())


def _mean_defined(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def _confusion(frames, predictions, n_class, threshold=0.50):
    """行=GT（含背景 FN），列=预测（含背景 FP）；分类混淆用任意类 IoU 匹配。"""
    matrix = np.zeros((n_class + 1, n_class + 1), np.int64)
    for frame, preds in zip(frames, predictions):
        gts = frame["instances"]
        matches = match_frame(preds, gts, threshold, same_class=False)
        pred_used = {p for p, _, _ in matches}
        gt_used = {g for _, g, _ in matches}
        for pred_index, gt_index, _ in matches:
            matrix[gts[gt_index].class_id, preds[pred_index].class_id] += 1
        for gt_index, gt in enumerate(gts):
            if gt_index not in gt_used:
                matrix[gt.class_id, 0] += 1
        for pred_index, pred in enumerate(preds):
            if pred_index not in pred_used:
                matrix[0, pred.class_id] += 1
    return matrix


def _coverage(frame, key):
    meta = frame.get("meta", {})
    flags = meta.get("coverage_flags", {})
    if key == "specular_highlight":
        return bool(flags.get(key, False) or meta.get("lighting", {}).get("specular_highlight", False))
    if key == "depth_holes":
        return bool(flags.get(key, False) or int(meta.get("depth_hole_pixels", 0)) > 0)
    return bool(flags.get(key, False))


def _evaluate_subset(frames, predictions, mapping):
    names = class_names()
    per_class = {}
    for key, class_id in mapping.items():
        by_threshold, aps = {}, []
        for threshold in IOU_THRESHOLDS:
            ap, tp, fp = _ap_for_class(frames, predictions, class_id, threshold)
            by_threshold[f"{threshold:.2f}"] = ap
            if ap is not None:
                aps.append(ap)
        per_class[key] = {
            "class_id": class_id,
            "yolo_index": class_id - 1,
            "name_cn": names[class_id - 1],
            "gt_instances": sum(sum(x.class_id == class_id for x in f["instances"]) for f in frames),
            "predictions": sum(sum(x.class_id == class_id for x in p) for p in predictions),
            "AP50": by_threshold["0.50"],
            "AP50_95": float(np.mean(aps)) if aps else None,
            "AP_by_iou": by_threshold,
        }
    matrix = _confusion(frames, predictions, len(mapping))
    return {
        "frames": len(frames),
        "gt_instances": sum(len(f["instances"]) for f in frames),
        "predictions": sum(len(p) for p in predictions),
        "mask_AP50": _mean_defined([v["AP50"] for v in per_class.values()]),
        "mask_AP50_95": _mean_defined([v["AP50_95"] for v in per_class.values()]),
        "per_class": per_class,
        "confusion_matrix_iou50": matrix.tolist(),
        "confusion_labels": ["background"] + list(mapping),
        "confusion_orientation": "rows=GT (background row=FP), columns=prediction (background column=FN)",
    }


def evaluate_instances(frames, predictions, stratify=True):
    """101 点插值 mask AP；无 GT 的类 AP=null，有 GT 但空预测 AP=0，mAP 忽略无 GT 类。"""
    if len(frames) != len(predictions):
        raise ValueError("预测帧数与 GT 帧数不一致")
    mapping = fixed_class_map()
    result = _evaluate_subset(frames, predictions, mapping)
    result["iou_thresholds"] = list(IOU_THRESHOLDS)
    result["empty_definition"] = ("class without GT: AP=null and excluded from mAP; "
                                  "class with GT but no predictions: AP=0; predictions on empty GT count as FP")
    if stratify:
        def multi_instance(frame):
            counts = {}
            for instance in frame["instances"]:
                counts[instance.class_id] = counts.get(instance.class_id, 0) + 1
            return any(count > 1 for count in counts.values())

        selectors = {
            "multi_instance": multi_instance,
            "single_instance": lambda f: not multi_instance(f),
            "contact": lambda f: _coverage(f, "contact"),
            "non_contact": lambda f: not _coverage(f, "contact"),
            "eight_instances": lambda f: len(f["instances"]) == 8,
            "specular_highlight": lambda f: _coverage(f, "specular_highlight"),
            "no_specular_highlight": lambda f: not _coverage(f, "specular_highlight"),
            "depth_holes": lambda f: _coverage(f, "depth_holes"),
            "no_depth_holes": lambda f: not _coverage(f, "depth_holes"),
        }
        result["strata"] = {}
        for name, selector in selectors.items():
            indices = [i for i, frame in enumerate(frames) if selector(frame)]
            result["strata"][name] = _evaluate_subset(
                [frames[i] for i in indices], [predictions[i] for i in indices], mapping)
    return result


def load_yolo_prediction_txt(path, shape):
    """读取 YOLO seg txt：class x1 y1 ... [confidence]，类别为 0 基、多边形坐标归一化。"""
    if not os.path.isfile(path):
        return []
    out = []
    key_by_id = {v: k for k, v in fixed_class_map().items()}
    h, w = shape
    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            values = line.split()
            if not values:
                continue
            if len(values) < 7:
                raise ValueError(f"{path}:{line_number}: 多边形至少需要 3 个点")
            score = float(values[-1]) if len(values) % 2 == 0 else 1.0
            coord_values = values[1:-1] if len(values) % 2 == 0 else values[1:]
            points = np.asarray(coord_values, np.float32).reshape(-1, 2)
            points[:, 0] *= w
            points[:, 1] *= h
            points = np.rint(points).astype(np.int32)
            points[:, 0] = np.clip(points[:, 0], 0, w - 1)
            points[:, 1] = np.clip(points[:, 1], 0, h - 1)
            mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(mask, [points], 1)
            class_id = int(float(values[0])) + 1
            if class_id not in key_by_id:
                raise ValueError(f"{path}:{line_number}: YOLO 类别超出固定映射")
            if mask.any():
                out.append(Instance(class_id, mask.astype(bool), score, len(out) + 1,
                                    key_by_id[class_id]))
    return out


def load_predictions(path, frames):
    """按 GT stem 对齐实例 NPZ 或 YOLO txt；缺失/空 txt 明确表示该帧空预测。"""
    path = os.fspath(path)
    out = []
    for frame in frames:
        if os.path.isfile(path):
            if len(frames) != 1:
                raise ValueError("单文件预测只能对应一个 GT 帧")
            pred_path = path
        elif os.path.isdir(path):
            npz = os.path.join(path, frame["name"] + ".npz")
            txt = os.path.join(path, frame["name"] + ".txt")
            pred_path = npz if os.path.isfile(npz) else txt
        else:
            raise FileNotFoundError(path)
        if pred_path.lower().endswith(".npz"):
            if not os.path.isfile(pred_path):
                raise FileNotFoundError(pred_path)
            out.append(read_frame(pred_path, load_image=False)["instances"])
        else:
            out.append(load_yolo_prediction_txt(pred_path, frame["shape"]))
    return out


def ultralytics_result_instances(result, shape):
    """将 Ultralytics Results 转为注册表类别 ID 与原图尺寸实例 mask。"""
    if result.masks is None or result.boxes is None:
        return []
    masks = result.masks.data.detach().cpu().numpy()
    classes = result.boxes.cls.detach().cpu().numpy()
    scores = result.boxes.conf.detach().cpu().numpy()
    key_by_id = {v: k for k, v in fixed_class_map().items()}
    out = []
    for mask, cls, score in zip(masks, classes, scores):
        if mask.shape != tuple(shape):
            mask = cv2.resize(mask.astype(np.float32), (shape[1], shape[0]),
                              interpolation=cv2.INTER_NEAREST)
        binary = mask > 0.5
        if not binary.any():
            continue
        class_id = int(cls) + 1
        if class_id not in key_by_id:
            raise ValueError(f"YOLO 输出类别 {int(cls)} 超出固定映射")
        out.append(Instance(class_id, binary, float(score), len(out) + 1, key_by_id[class_id]))
    return out
