# -*- coding: utf-8 -*-
"""将 collect_seg_data NPZ 转为 YOLOv8-seg RGB/RGB-D 数据集。"""
import argparse
import json
import math
import os
import shutil
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2
import numpy as np

from core import instance_seg as ins
from core import training as tr


def _write_png(path, image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"PNG 编码失败: {path}")
    with open(path, "wb") as f:
        f.write(encoded.tobytes())


def _mask_polygon(mask):
    """每个实例 ID 转成一条非凸轮廓链，并用零宽桥保留孔洞和分离部件。

    YOLO 每个实例只有一行多边形；简单凸包会填实剪刀指环等大孔洞。
    RETR_CCOMP 的外轮廓/孔洞方向相反，cv2.fillPoly 可沿重复桥接点还原二者。
    """
    mask = (np.asarray(mask) > 0).astype(np.uint8)
    if int(mask.sum()) < 3:
        raise ValueError(f"实例仅 {int(mask.sum())} 像素，无法生成 YOLO 多边形")
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        raise ValueError("实例没有可用轮廓")
    hierarchy = hierarchy[0]
    components = []
    for index, contour in enumerate(contours):
        if hierarchy[index][3] != -1:  # 孔洞随其外轮廓一起写入
            continue
        component = [contour]
        child = int(hierarchy[index][2])
        while child != -1:
            component.append(contours[child])
            child = int(hierarchy[child][0])
        components.append(component)
    components.sort(key=lambda c: (int(c[0][0, 0, 0]), int(c[0][0, 0, 1])))
    points = []
    for component in components:
        for contour in component:
            polygon = cv2.approxPolyDP(contour, 0.1, True).reshape(-1, 2)
            if len(polygon) < 3:
                polygon = contour.reshape(-1, 2)
            if len(polygon) < 3:
                continue
            if points:
                points.append(points[0])  # 回到链起点，形成零宽桥而不连接出面积
            points.extend(polygon)
            points.append(polygon[0])
    if len(points) < 3:
        raise ValueError("实例有效轮廓少于 3 点，无法生成 YOLO 多边形")
    h, w = mask.shape
    normalized = np.asarray(points, np.float32) / np.array([w, h], np.float32)
    return np.clip(normalized, 0.0, 1.0)


def _geometry(depth):
    """独立无损几何特征：float32 米制深度、有效位与相机坐标表面法向。"""
    depth = np.asarray(depth, np.float32)
    h, w = depth.shape
    camera_path = os.path.join(_ROOT, "config", "camera.json")
    fov_y, source_h = 55.0, h
    if os.path.isfile(camera_path):
        with open(camera_path, "r", encoding="utf-8") as f:
            camera = json.load(f)
        fov_y, source_h = float(camera.get("fov_y", fov_y)), int(camera.get("height", h))
    focal = (source_h / 2.0) / math.tan(math.radians(fov_y / 2.0))
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    points = np.zeros((h, w, 3), np.float32)
    valid = np.isfinite(depth) & (depth > 0)
    points[..., 2] = np.where(valid, depth, 0.0)
    points[..., 0] = (xx - (w - 1) / 2.0) * points[..., 2] / focal
    points[..., 1] = (yy - (h - 1) / 2.0) * points[..., 2] / focal
    if min(h, w) > 1:
        du = np.gradient(points, axis=1)
        dv = np.gradient(points, axis=0)
        normal = -np.cross(du, dv)
        norm = np.linalg.norm(normal, axis=2, keepdims=True)
        normal = np.divide(normal, norm, out=np.zeros_like(normal), where=norm > 1e-12)
        normal[~valid] = 0.0
    else:
        normal = np.zeros_like(points)
    return {"depth": depth.astype(np.float32), "normal": normal.astype(np.float32),
            "valid": valid.astype(np.uint8)}


def _manifest_assignments(files, manifest_path):
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    if isinstance(data, dict) and "train" in data:
        rows = [{"file": name, "split": split} for split in ("train", "val")
                for name in data.get(split, [])]
    elif isinstance(data, list):
        rows = data
    else:
        raise ValueError("split manifest 需为 [{file,split}] 或 {train:[],val:[]}")
    by_base = {os.path.basename(f): f for f in files}
    assigned = {}
    for row in rows:
        name = os.path.basename(str(row.get("file", row.get("npz", ""))))
        split = str(row.get("split", "")).lower()
        if name not in by_base or split not in ("train", "val"):
            raise ValueError(f"无效 split 记录: {row}")
        if name in assigned and assigned[name][1] != split:
            raise ValueError(f"{name} 同时出现在 train/val")
        assigned[name] = (by_base[name], split)
    if set(assigned) != set(by_base):
        missing = sorted(set(by_base) - set(assigned))
        raise ValueError(f"split manifest 未覆盖全部 NPZ: {missing[:5]}")
    return [assigned[os.path.basename(f)] for f in files]


def _split_files(files, val_ratio, seed, manifest=None):
    if manifest:
        return _manifest_assignments(files, manifest)
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio 必须在 [0,1) 内")
    groups = {}
    for path in files:
        meta = ins.read_frame(path, load_image=False)["meta"]
        session = str(meta.get("session_id", os.path.splitext(os.path.basename(path))[0]))
        groups.setdefault(session, []).append(path)
    sessions = sorted(groups)
    np.random.RandomState(seed).shuffle(sessions)
    n_val = int(round(len(sessions) * val_ratio))
    if val_ratio > 0 and len(sessions) > 1:
        n_val = min(len(sessions) - 1, max(1, n_val))
    val_sessions = set(sessions[:n_val])
    return [(path, "val" if session in val_sessions else "train")
            for session in sorted(groups) for path in sorted(groups[session])]


def _formal_assignments(files, manifest_path, val_ratio, test_ratio, seed):
    files = [os.path.abspath(f) for f in sorted(files)]
    result, manifest = tr.formal_session_split(
        files, manifest_path, seed=seed, val_fraction=val_ratio, test_fraction=test_ratio)
    split_names = {"train": "train", "validation": "val", "test": "test"}
    assignments = [(files[index], split_names[key])
                   for key in ("train", "validation", "test") for index in result[key]]
    return assignments, manifest


def _write_data_yaml(root, channels, include_test=False, split_manifest=None):
    mapping = ins.fixed_class_map()
    names = {cid - 1: key for key, cid in mapping.items()}
    lines = [
        "path: " + json.dumps(os.path.abspath(root)),
        "train: images/train",
        "val: images/val",
    ]
    if include_test:
        lines.append("test: images/test")
    lines += [
        "nc: " + str(len(mapping)),
        "names: " + json.dumps(names, ensure_ascii=True),
        "registry_class_ids: " + json.dumps(mapping, ensure_ascii=True),
        "class_index_rule: registry_class_id_minus_1",
        "channels: " + str(channels),
        "channel_order: " + ("BGRD" if channels == 4 else "BGR"),
        "depth_min_m: " + str(ins.DEPTH_MIN_M),
        "depth_max_m: " + str(ins.DEPTH_MAX_M),
        "depth_encoding: " + json.dumps(
            "D=0 invalid; D=1..255 maps linearly to clipped metric depth [depth_min_m,depth_max_m]"),
        "geometry_dir: geometry",
        "normal_convention: camera_xyz_unit_normal_zero_at_invalid_depth",
        "polygonization: retr_ccomp_nonconvex_contours_with_zero_width_hole_bridges",
    ]
    if split_manifest:
        lines += ["split_mode: session_stratified",
                  "split_manifest: " + json.dumps(os.path.abspath(split_manifest))]
    with open(os.path.join(root, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _sample_gate(frame):
    """逐帧核对实例 ID、类别、可见像素和覆盖证据，在写数据前拒绝坏样本。"""
    instances = frame["instances"]
    ids = sorted(instance.instance_id for instance in instances)
    if ids != list(range(1, len(instances) + 1)):
        raise ValueError(f"{frame['path']}: 可见实例 ID 不是连续的 1..N: {ids}")
    meta_records = frame["meta"].get("tool_instance")
    if isinstance(meta_records, list):
        if len(meta_records) != len(instances):
            raise ValueError(f"{frame['path']}: meta 实例数与可见 mask 不一致")
        by_id = {int(record["instance_id"]): record for record in meta_records}
        for instance in instances:
            record = by_id.get(instance.instance_id)
            if record is None or int(record["class_id"]) != instance.class_id:
                raise ValueError(f"{frame['path']}: meta 实例 ID/类别不一致")
            if int(record.get("visible_pixels", instance.mask.sum())) != int(instance.mask.sum()):
                raise ValueError(f"{frame['path']}: 实例 {instance.instance_id} 可见像素记录不一致")
    counts = {}
    for instance in instances:
        counts[instance.class_id] = counts.get(instance.class_id, 0) + 1
    multi = any(count > 1 for count in counts.values())
    flags = dict(frame["meta"].get("coverage_flags", {}))
    if flags.get("multi_instance") and not multi:
        raise ValueError(f"{frame['path']}: multi_instance 标志没有同类双实例证据")
    if flags.get("contact"):
        if not multi or int(frame["meta"].get("same_class_overlap_pixels", 0)) <= 0:
            raise ValueError(f"{frame['path']}: contact 标志缺少同类投影接触证据")
    flags["multi_instance"] = multi
    flags["contact"] = bool(flags.get("contact", False))
    return flags


def _coverage_stats(rows):
    sessions = {row["session_id"] for row in rows}
    return {"frames": len(rows),
            "instances": sum(row["instances"] for row in rows),
            "sessions": len(sessions),
            "multi_instance": sum(row["coverage_flags"]["multi_instance"] for row in rows),
            "contact": sum(row["coverage_flags"]["contact"] for row in rows),
            "eight_instances": sum(row["instances"] == 8 for row in rows)}


def _check_coverage(stats, minimums):
    metrics = {"multi": "multi_instance", "contact": "contact",
               "eight_instances": "eight_instances", "sessions": "sessions"}
    for key, minimum in (minimums or {}).items():
        split, name = key.split("_", 1)
        if split not in ("train", "val") or name not in metrics or int(minimum) < 0:
            raise ValueError(f"无效覆盖门禁: {key}={minimum}")
        actual = stats[split][metrics[name]]
        if actual < int(minimum):
            raise ValueError(f"{key} 覆盖不足: {actual} < {minimum}")


def _extra_files(sources):
    if not sources:
        return []
    if isinstance(sources, (str, os.PathLike)):
        sources = [sources]
    files = []
    for source in sources:
        files.extend(ins.list_npz(source))
    return [os.path.abspath(path) for path in files]


def _copy_frozen_test(source, out, manifest_path, manifest):
    """只复制已评审版本的 test 资产；不重新生成 test 图像、标签或几何。"""
    split_path = os.path.join(source, "split.json")
    if not os.path.isfile(split_path):
        raise FileNotFoundError(f"冻结 test 来源缺少 split.json: {source}")
    with open(split_path, encoding="utf-8") as f:
        source_split = json.load(f)
    source_manifest = os.path.abspath(source_split.get("manifest", ""))
    if source_manifest != os.path.abspath(manifest_path):
        raise ValueError("preserve_test_from 与当前 freeze_manifest 不一致")
    stems = {os.path.splitext(os.path.basename(item["path"]))[0]
             for item in manifest["splits"]["test"]}
    assets = []
    for kind, extension in (("images", ".png"), ("labels", ".txt"), ("geometry", ".npz")):
        source_dir = os.path.join(source, kind, "test")
        expected = {stem + extension for stem in stems}
        actual = {name for name in os.listdir(source_dir) if name.endswith(extension)}
        if actual != expected:
            raise ValueError(f"冻结 test {kind} 文件集合与 manifest 不一致")
        for name in sorted(expected):
            relative = f"{kind}/test/{name}"
            source_path = os.path.join(source_dir, name)
            target_path = os.path.join(out, kind, "test", name)
            source_hash = tr._file_sha256(source_path)
            shutil.copyfile(source_path, target_path)
            output_hash = tr._file_sha256(target_path)
            if source_hash != output_hash:
                raise IOError(f"冻结 test 复制校验失败: {relative}")
            assets.append({"path": relative, "sha256": output_hash})
    return {"manifest": os.path.abspath(manifest_path),
            "manifest_sha256": tr._file_sha256(manifest_path),
            "preserved_from": os.path.abspath(source), "assets": assets}


def convert_dataset(input_dir, out, channels=4, val_ratio=0.2, seed=42, split_manifest=None,
                    formal=False, test_ratio=0.1, freeze_manifest=None, extra_train=None,
                    extra_val=None, preserve_test_from=None, min_coverage=None):
    if channels not in (3, 4):
        raise ValueError("channels 仅支持 3 (BGR) 或 4 (BGRD)")
    if os.path.exists(out) and os.listdir(out):
        raise FileExistsError(f"输出目录非空，拒绝混写旧数据集: {out}")
    if formal and split_manifest:
        raise ValueError("正式模式使用 --freeze-manifest；--split-manifest 仅保留旧 train/val 格式")
    if freeze_manifest and not formal:
        raise ValueError("--freeze-manifest 需配合 --formal")
    extra_assignments = [(path, "train") for path in _extra_files(extra_train)]
    extra_assignments += [(path, "val") for path in _extra_files(extra_val)]
    if extra_assignments and not formal:
        raise ValueError("额外 train/val 数据仅支持 --formal")
    if extra_assignments and (not freeze_manifest or not os.path.isfile(freeze_manifest)):
        raise ValueError("额外数据必须复用已存在的冻结 manifest，禁止创建或扩展 test")
    if extra_assignments and not preserve_test_from:
        raise ValueError("额外数据必须指定 --preserve-test-from，逐字节保留原 test 资产")
    if preserve_test_from and not formal:
        raise ValueError("--preserve-test-from 需配合 --formal")

    files = ins.list_npz(input_dir)
    manifest_path = None
    manifest = None
    if formal:
        manifest_path = os.path.abspath(freeze_manifest or os.path.join(out, "formal_split.json"))
        assignments, manifest = _formal_assignments(files, manifest_path, val_ratio, test_ratio, seed)
    else:
        assignments = _split_files(files, val_ratio, seed, split_manifest)
    base_assignments = list(assignments)
    assignments += extra_assignments
    names = [os.path.basename(path) for path, _ in assignments]
    if len(names) != len(set(names)):
        raise ValueError("基础/额外数据存在同名 NPZ，拒绝覆盖图像和标签")
    if len({os.path.normcase(path) for path, _ in extra_assignments}) != len(extra_assignments):
        raise ValueError("额外数据不能同时或重复加入 train/val")
    frozen_hashes = {item["sha256"] for item in (manifest or {}).get("splits", {}).get("test", [])}
    for path, _ in extra_assignments:
        if tr._file_sha256(path) in frozen_hashes:
            raise ValueError(f"额外数据包含冻结 test 内容，拒绝加入: {path}")

    splits = ("train", "val", "test") if formal else ("train", "val")
    split_rows = []
    base_sessions = set()
    for path, split in assignments:
        frame = ins.read_frame(path, load_image=False)
        flags = _sample_gate(frame)
        session = str(frame["meta"].get("session_id") or frame["name"])
        if (path, split) in base_assignments:
            base_sessions.add(session)
        elif session in base_sessions:
            raise ValueError(f"额外数据复用基础场次 {session}，必须采集独立 session")
        split_rows.append({"file": os.path.basename(path), "source": os.path.abspath(path),
                           "image": f"images/{split}/{frame['name']}.png", "split": split,
                           "session_id": session, "instances": len(frame["instances"]),
                           "coverage_flags": flags})
    session_splits = {}
    for row in split_rows:
        owners = session_splits.setdefault(row["session_id"], set())
        owners.add(row["split"])
        if len(owners) > 1:
            raise ValueError(f"场次跨集合: {row['session_id']} -> {sorted(owners)}")
    stats = {split: _coverage_stats([row for row in split_rows if row["split"] == split])
             for split in splits}
    stats.update({"channels": channels, "channel_order": "BGRD" if channels == 4 else "BGR",
                  "sample_gate": "passed", "coverage_requirements": min_coverage or {}})
    if manifest_path:
        stats["split_manifest"] = manifest_path
    _check_coverage(stats, min_coverage)

    for split in splits:
        for kind in ("images", "labels", "geometry"):
            os.makedirs(os.path.join(out, kind, split), exist_ok=True)
    frozen_test = None
    for path, split in assignments:
        if split == "test" and preserve_test_from:
            continue
        frame = ins.read_frame(path, load_image=True)
        if frame["rgb"] is None or frame["depth"] is None:
            raise ValueError(f"{path}: 转换训练数据需要 rgb/depth")
        name = frame["name"]
        image = (ins.encode_bgrd(frame["rgb"], frame["depth"]) if channels == 4 else
                 np.ascontiguousarray(frame["rgb"][..., ::-1]))
        _write_png(os.path.join(out, "images", split, name + ".png"), image)
        lines = []
        for instance in frame["instances"]:
            polygon = _mask_polygon(instance.mask)
            coords = " ".join(f"{float(x):.6f}" for x in polygon.reshape(-1))
            lines.append(f"{instance.class_id - 1} {coords}")
        with open(os.path.join(out, "labels", split, name + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        np.savez_compressed(os.path.join(out, "geometry", split, name + ".npz"),
                            **_geometry(frame["depth"]))
    if preserve_test_from:
        frozen_test = _copy_frozen_test(preserve_test_from, out, manifest_path, manifest)
    _write_data_yaml(out, channels, include_test=formal, split_manifest=manifest_path)
    split_info = {"source": os.path.abspath(input_dir), "seed": seed,
                  "val_ratio": val_ratio, "frames": split_rows,
                  "sample_gate": "passed", "coverage_requirements": min_coverage or {},
                  "coverage": {split: stats[split] for split in splits}}
    if formal:
        split_info.update({"mode": "session_stratified", "test_ratio": test_ratio,
                           "manifest": manifest_path})
    if extra_assignments:
        split_info["extra_sources"] = {"train": [os.path.abspath(x) for x in _as_source_list(extra_train)],
                                       "val": [os.path.abspath(x) for x in _as_source_list(extra_val)]}
    if frozen_test:
        split_info["frozen_test"] = frozen_test
        stats["frozen_test_assets_verified"] = len(frozen_test["assets"])
    with open(os.path.join(out, "split.json"), "w", encoding="utf-8") as f:
        json.dump(split_info, f, ensure_ascii=False, indent=2)
    return stats


def _as_source_list(value):
    if not value:
        return []
    return [value] if isinstance(value, (str, os.PathLike)) else list(value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="采集 NPZ 文件或目录")
    ap.add_argument("--out", required=True, help="新数据集目录（非空目录拒绝写入）")
    ap.add_argument("--channels", type=int, choices=[3, 4], default=4,
                    help="4=真实 BGRD；3=BGR RGB 基线，原始深度仍另存 geometry NPZ")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-manifest", default=None,
                    help="旧 train/val 分组 JSON；提供后忽略 --val-ratio/--seed 的随机划分")
    ap.add_argument("--formal", action="store_true",
                    help="按 core.training 的 session/tool/lighting/pose/classes 分层生成 train/val/test")
    ap.add_argument("--test-ratio", type=float, default=0.1, help="正式模式 test 比例")
    ap.add_argument("--freeze-manifest", default=None,
                    help="正式清单路径；已存在则加载并校验 test SHA256，默认 OUT/formal_split.json")
    ap.add_argument("--extra-train", action="append", default=None,
                    help="独立 session 的补充训练 NPZ 目录；可重复，不得包含冻结 test")
    ap.add_argument("--extra-val", action="append", default=None,
                    help="独立 session 的补充验证 NPZ 目录；可重复，不得包含冻结 test")
    ap.add_argument("--preserve-test-from", default=None,
                    help="旧 YOLO 数据集目录；test 图像/标签/几何只能逐字节复制")
    for name in ("train-multi", "train-contact", "val-multi", "val-contact",
                 "val-eight-instances", "val-sessions"):
        ap.add_argument("--min-" + name, type=int, default=0)
    args = ap.parse_args()
    min_coverage = {key: getattr(args, "min_" + key) for key in
                    ("train_multi", "train_contact", "val_multi", "val_contact",
                     "val_eight_instances", "val_sessions")
                    if getattr(args, "min_" + key) > 0}
    stats = convert_dataset(args.input, args.out, channels=args.channels,
                            val_ratio=args.val_ratio, seed=args.seed,
                            split_manifest=args.split_manifest, formal=args.formal,
                            test_ratio=args.test_ratio, freeze_manifest=args.freeze_manifest,
                            extra_train=args.extra_train, extra_val=args.extra_val,
                            preserve_test_from=args.preserve_test_from, min_coverage=min_coverage)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("数据集:", os.path.join(os.path.abspath(args.out), "data.yaml"))


if __name__ == "__main__":
    sys.exit(main())
