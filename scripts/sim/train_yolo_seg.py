# -*- coding: utf-8 -*-
"""YOLOv8-seg 训练入口：离线权重门禁、多 seed、CPU/CUDA 与运行模型卡。"""
import argparse
import glob
import json
import math
import os
import sys
from datetime import datetime

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("YOLO_OFFLINE", "1")

import cv2
import torch
from ultralytics.utils import YAML

from core import instance_seg as ins
from core import training as tr


def resolve_device(request):
    request = request.lower()
    if request == "auto":
        request = "cuda:0" if torch.cuda.is_available() else "cpu"
    if request == "cpu":
        return torch.device("cpu")
    if request == "cuda":
        request = "cuda:0"
    if request.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError("请求了 CUDA，但当前 torch.cuda.is_available()=False")
        index = int(request.split(":", 1)[1])
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA 设备索引越界: {index}")
        return torch.device(request)
    raise ValueError("device 仅支持 auto/cpu/cuda/cuda:N")


def _model_spec(spec):
    lower = spec.lower()
    if lower.endswith((".pt", ".pth")):
        if not os.path.isfile(spec):
            raise FileNotFoundError(f"预训练权重必须是已存在的本地文件，拒绝自动下载: {spec}")
        return os.path.abspath(spec)
    if lower.endswith((".yaml", ".yml")):
        if os.path.isfile(spec):
            return os.path.abspath(spec)
        # 仅允许 ultralytics 包内的 YOLOv8-seg 结构名；不会触发权重下载。
        if spec in {f"yolov8{s}-seg.yaml" for s in "nsmlx"}:
            return spec
        raise FileNotFoundError(f"模型 YAML 不存在或不是内置 YOLOv8-seg 结构: {spec}")
    raise ValueError("--model 仅支持本地 .pt/.pth 或 YOLOv8-seg .yaml；不接受会自动下载的权重名/URL")


def _read_data(path):
    data = YAML.load(path)
    root = os.path.dirname(os.path.abspath(path))
    data["root"] = os.path.abspath(data.get("path") or root)
    expected = {cid - 1: key for key, cid in ins.fixed_class_map().items()}
    raw_names = data.get("names", {})
    names = ({int(k): str(v) for k, v in raw_names.items()} if isinstance(raw_names, dict)
             else dict(enumerate(raw_names)))
    if names != expected:
        raise ValueError(f"data.yaml 类别映射不固定: 期望 {expected}，实际 {names}")
    if data.get("channels") not in (3, 4):
        raise ValueError("data.yaml channels 必须为 3 或 4")
    return data


def _split_images(data, split):
    value = data.get(split)
    if not value:
        return []
    values = value if isinstance(value, list) else [value]
    files = []
    for item in values:
        path = item if os.path.isabs(item) else os.path.join(data["root"], item)
        files.extend(glob.glob(os.path.join(path, "**", "*.*"), recursive=True)
                     if os.path.isdir(path) else [path])
    return sorted(f for f in files if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")))


def _parser():
    ap = argparse.ArgumentParser(description="YOLOv8-seg：配置/CLI、真实步数门禁与多 seed")
    ap.add_argument("--config", default=None, help="YAML/JSON；命令行显式参数优先")
    ap.add_argument("--data", default=None, help="prepare_yolo_seg.py 生成的 data.yaml")
    ap.add_argument("--model", default=None,
                    help="内置结构 YAML（随机初始化）或已存在本地预训练 pt；不会联网下载")
    ap.add_argument("--out", default=None, help="运行根目录；每个 seed 的子目录必须不存在")
    ap.add_argument("--seeds", default=None, help="逗号分隔，多 seed 顺序独立训练")
    ap.add_argument("--device", default=None, help="auto/cpu/cuda/cuda:N")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--lr0", type=float, default=None)
    ap.add_argument("--optimizer", default=None, help="显式 auto/SGD/Adam/AdamW 等，避免 auto 静默忽略 lr0")
    ap.add_argument("--min-samples", type=int, default=None)
    ap.add_argument("--min-batch", type=int, default=None)
    ap.add_argument("--min-steps", type=int, default=None)
    ap.add_argument("--min-train-multi", type=int, default=None)
    ap.add_argument("--min-train-contact", type=int, default=None)
    ap.add_argument("--min-val-multi", type=int, default=None)
    ap.add_argument("--min-val-contact", type=int, default=None)
    ap.add_argument("--min-val-eight-instances", type=int, default=None)
    ap.add_argument("--min-val-sessions", type=int, default=None)
    ap.add_argument("--val", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--plots", action=argparse.BooleanOptionalAction, default=None)
    return ap


def _bool_option(value):
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("1", "true", "yes", "on"):
            return True
        if normalized in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"无法解析布尔配置: {value}")
    return bool(value)


def _resolve_options(args):
    cfg = tr.load_config(args.config)

    def value(name, section, key, default):
        cli = getattr(args, name)
        return tr.config_value(cfg, section, key, default) if cli is None else cli

    opt = argparse.Namespace(**vars(args))
    opt.data = value("data", "train", "data", None)
    if not opt.data:
        raise ValueError("--data 必须由命令行或配置提供")
    opt.model = value("model", "train", "model", "yolov8n-seg.yaml")
    opt.out = value("out", "output", "out", os.path.join(_ROOT, "runs", "yolo_seg"))
    opt.seeds = tr.parse_seeds(value("seeds", "train", "seeds", "0"))
    opt.device = value("device", "runtime", "device", "auto")
    opt.amp = _bool_option(value("amp", "runtime", "amp", True))
    opt.epochs = int(value("epochs", "train", "epochs", 100))
    opt.batch = int(value("batch", "train", "batch", 16))
    opt.imgsz = int(value("imgsz", "train", "imgsz", 256))
    opt.workers = int(value("workers", "train", "workers", 0))
    opt.lr0 = float(value("lr0", "train", "lr0", 0.01))
    opt.optimizer = str(value("optimizer", "train", "optimizer", "auto"))
    opt.min_samples = int(value("min_samples", "train", "min_samples", 2))
    opt.min_batch = int(value("min_batch", "train", "min_batch", 1))
    opt.min_steps = int(value("min_steps", "train", "min_steps", 1))
    for name in ("min_train_multi", "min_train_contact", "min_val_multi", "min_val_contact",
                 "min_val_eight_instances", "min_val_sessions"):
        setattr(opt, name, int(value(name, "train", name, 0)))
    opt.val = _bool_option(value("val", "train", "val", True))
    opt.plots = _bool_option(value("plots", "train", "plots", False))
    return opt


def parse_args(argv=None):
    return _resolve_options(_parser().parse_args(argv))


def _validate_dataset_index(data, train, val, minimums):
    """训练前重验场次隔离、覆盖门禁和已复制 test 资产，不读取 test 预测。"""
    index_path = os.path.join(data["root"], "split.json")
    required = any(int(value) > 0 for value in minimums.values())
    if not os.path.isfile(index_path):
        if required:
            raise ValueError("覆盖门禁需要 prepare_yolo_seg 生成的 split.json")
        return
    with open(index_path, encoding="utf-8") as f:
        index = json.load(f)
    frozen = index.get("frozen_test")
    if frozen:
        if tr._file_sha256(frozen["manifest"]) != frozen["manifest_sha256"]:
            raise ValueError("冻结 test manifest 已改变")
        for asset in frozen["assets"]:
            path = os.path.join(data["root"], asset["path"])
            if not os.path.isfile(path) or tr._file_sha256(path) != asset["sha256"]:
                raise ValueError(f"冻结 test 资产已改变: {asset['path']}")
        data["frozen_test_assets_verified"] = len(frozen["assets"])
    rows = index.get("frames", [])
    for split, images in (("train", train), ("val", val)):
        expected = {os.path.normcase(os.path.abspath(path)) for path in images}
        actual = {os.path.normcase(os.path.abspath(os.path.join(data["root"], row["image"])))
                  for row in rows if row.get("split") == split}
        if actual != expected:
            raise ValueError(f"split.json 与 {split} 图像集合不一致")
    session_splits = {}
    for row in rows:
        owners = session_splits.setdefault(str(row.get("session_id")), set())
        owners.add(row["split"])
        if len(owners) > 1:
            raise ValueError(f"场次跨集合: {row['session_id']} -> {sorted(owners)}")
    if not required:
        return
    if index.get("sample_gate") != "passed":
        raise ValueError("split.json 未通过逐样本门禁")
    stats = {}
    for split in ("train", "val"):
        selected = [row for row in rows if row["split"] == split]
        if any("coverage_flags" not in row for row in selected):
            raise ValueError("覆盖门禁需要新版 split.json 的 coverage_flags")
        stats[split] = {
            "multi": sum(bool(row["coverage_flags"].get("multi_instance")) for row in selected),
            "contact": sum(bool(row["coverage_flags"].get("contact")) for row in selected),
            "eight_instances": sum(int(row["instances"]) == 8 for row in selected),
            "sessions": len({row["session_id"] for row in selected}),
        }
    for key, minimum in minimums.items():
        split, metric = key.split("_", 1)
        if int(minimum) < 0 or stats[split][metric] < int(minimum):
            raise ValueError(f"{key} 覆盖不足: {stats[split][metric]} < {minimum}")
    data["coverage_actual"] = stats


def preflight(data_path, batch, epochs, min_samples, min_batch, min_steps, require_val=True,
              coverage=None):
    data = _read_data(data_path)
    train, val = _split_images(data, "train"), _split_images(data, "val")
    if len(train) < max(1, min_samples):
        raise ValueError(f"训练样本 {len(train)} < 最小门禁 {min_samples}")
    if batch < max(1, min_batch):
        raise ValueError(f"batch {batch} < 最小门禁 {min_batch}")
    if epochs < 1:
        raise ValueError("epochs 必须 >= 1")
    steps = epochs * int(math.ceil(len(train) / float(batch)))
    if steps < max(1, min_steps):
        raise ValueError(f"预计 optimizer steps {steps} < 最小门禁 {min_steps}")
    if require_val and not val:
        raise ValueError("验证集为空；请补数据或显式 --no-val（仅自检建议关闭）")
    image = cv2.imread(train[0], cv2.IMREAD_UNCHANGED)
    actual_channels = 1 if image.ndim == 2 else image.shape[2]
    if actual_channels != data["channels"]:
        raise ValueError(f"图像实际通道 {actual_channels} != data.yaml {data['channels']}")
    if data["channels"] == 4 and data.get("channel_order") != "BGRD":
        raise ValueError("四通道数据必须显式声明 channel_order: BGRD")
    _validate_dataset_index(data, train, val, coverage or {})
    return data, train, val, steps


def _install_step_counter(trainer, state):
    if getattr(trainer, "_yolo_step_counter_installed", False):
        return
    original_step = trainer.optimizer.step

    def counted_step(*args, **kwargs):
        result = original_step(*args, **kwargs)
        state["actual_steps"] += 1
        trainer._yolo_actual_optimizer_steps = state["actual_steps"]
        return result

    trainer.optimizer.step = counted_step
    trainer._yolo_step_counter_installed = True


def _require_actual_steps(save_dir, actual_steps, expected_steps, min_steps):
    actual_steps = int(actual_steps)
    threshold = max(1, int(min_steps))
    if actual_steps >= threshold:
        return
    reason = f"实际 optimizer steps {actual_steps} < 最小门禁 {threshold}；拒绝交付该运行权重"
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "FAILED.json"), "w", encoding="utf-8") as f:
        json.dump({"status": "failed", "deliverable": False, "reason": reason,
                   "expected_steps": int(expected_steps), "actual_steps": actual_steps,
                   "minimum_optimizer_steps": threshold}, f, ensure_ascii=False, indent=2)
    raise RuntimeError(reason)


def _model_card(save_dir, args, data, seed, expected_steps, actual_steps,
                train_count, val_count, device, amp, model):
    first = model.model.model[0]
    in_channels = int(first.conv.in_channels)
    if in_channels != data["channels"]:
        raise RuntimeError(f"训练后首层输入 {in_channels} 与数据通道 {data['channels']} 不一致")
    best = os.path.join(save_dir, "weights", "best.pt")
    last = os.path.join(save_dir, "weights", "last.pt")
    card = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "completed",
        "training_gate_passed": True,
        "task": "YOLOv8 instance segmentation",
        "model_spec": args.model,
        "initialization": "local_pretrained" if args.model.lower().endswith((".pt", ".pth")) else "random_yaml",
        "offline_weight_loading": True,
        "weight_download": False,
        "data_yaml": os.path.abspath(args.data),
        "class_mapping": ins.fixed_class_map(),
        "class_index_rule": "registry_class_id_minus_1",
        "input_channels": data["channels"],
        "channel_order": data.get("channel_order"),
        "first_conv_in_channels": in_channels,
        "depth_min_m": data.get("depth_min_m"),
        "depth_max_m": data.get("depth_max_m"),
        "depth_encoding": data.get("depth_encoding"),
        "seed": seed,
        "device": str(device),
        "amp": amp,
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "workers": args.workers,
        "optimizer_requested": args.optimizer,
        "lr0_requested": args.lr0,
        "optimizer_actual": type(model.trainer.optimizer).__name__,
        "initial_learning_rates": sorted({float(g.get("initial_lr", g["lr"]))
                                          for g in model.trainer.optimizer.param_groups}),
        "gradient_accumulation": int(model.trainer.accumulate),
        "nominal_batch_size": int(model.trainer.args.nbs),
        "train_samples": train_count,
        "val_samples": val_count,
        "minimum_gates": {"samples": args.min_samples, "batch": args.min_batch,
                          "optimizer_steps": args.min_steps, "expected_steps": expected_steps,
                          "actual_steps": actual_steps},
        "coverage_gates": {name: getattr(args, name) for name in
                           ("min_train_multi", "min_train_contact", "min_val_multi",
                            "min_val_contact", "min_val_eight_instances", "min_val_sessions")},
        "coverage_actual": data.get("coverage_actual"),
        "frozen_test_assets_verified": data.get("frozen_test_assets_verified", 0),
        "ultralytics": __import__("ultralytics").__version__,
        "torch": torch.__version__,
        "weights": {"best": best if os.path.isfile(best) else None,
                    "last": last if os.path.isfile(last) else None},
        "note": "Tiny/random-initialization runs are software checks, not formal AP claims.",
    }
    with open(os.path.join(save_dir, "model_card.json"), "w", encoding="utf-8") as f:
        json.dump(card, f, ensure_ascii=False, indent=2)


def main():
    args = parse_args()
    device = resolve_device(args.device)
    coverage = {name[4:]: getattr(args, name) for name in
                ("min_train_multi", "min_train_contact", "min_val_multi", "min_val_contact",
                 "min_val_eight_instances", "min_val_sessions")}
    data, train, val, expected_steps = preflight(
        args.data, args.batch, args.epochs, args.min_samples, args.min_batch, args.min_steps,
        args.val, coverage=coverage)
    amp = bool(args.amp and device.type == "cuda")
    if args.amp and not amp:
        print("AMP 仅在 CUDA 开启；当前 CPU 自检使用 FP32")
    from ultralytics import YOLO

    spec = _model_spec(args.model)
    for seed in args.seeds:
        name = f"seed_{seed}"
        target = os.path.join(os.path.abspath(args.out), name)
        if os.path.exists(target):
            raise FileExistsError(f"运行目录已存在，拒绝覆盖活跃权重: {target}")
        tr.set_seed(seed)
        model = YOLO(spec, task="segment")
        step_state = {"actual_steps": 0}
        model.add_callback("on_train_start", lambda trainer: _install_step_counter(trainer, step_state))
        print(f"开始 seed={seed}: device={device}, channels={data['channels']}, "
              f"train={len(train)}, val={len(val)}, expected_steps={expected_steps}", flush=True)
        model.train(data=os.path.abspath(args.data), model=spec, task="segment",
                    epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
                    device=("cpu" if device.type == "cpu" else device.index),
                    amp=amp, seed=seed, workers=args.workers, lr0=args.lr0, optimizer=args.optimizer,
                    project=os.path.abspath(args.out), name=name, exist_ok=False,
                    pretrained=spec.lower().endswith((".pt", ".pth")),
                    val=args.val, plots=args.plots, cache=False, verbose=True)
        save_dir = str(model.trainer.save_dir)
        actual_steps = int(getattr(model.trainer, "_yolo_actual_optimizer_steps",
                                   step_state["actual_steps"]))
        _require_actual_steps(save_dir, actual_steps, expected_steps, args.min_steps)
        _model_card(save_dir, args, data, seed, expected_steps, actual_steps,
                    len(train), len(val), device, amp, model)
        print(f"完成 seed={seed}: {save_dir}, actual_steps={actual_steps}", flush=True)


if __name__ == "__main__":
    main()
