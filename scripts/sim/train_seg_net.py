# -*- coding: utf-8 -*-
"""训练 RGB-D 器械语义分割网络（CPU/CUDA、可选 AMP）。

数据来自 collect_seg_data.py。正式实验用 --config 指定 YAML/JSON，
按 session 隔离并冻结测试集；旧的按帧随机 split 仅用于历史复现。

用法：
  python scripts/sim/train_seg_net.py --epochs 30 --device auto
  python scripts/sim/train_seg_net.py --config config/train_seg_4cls.yaml
  python scripts/sim/train_seg_net.py --config config/train_seg_4cls.yaml --seeds 0 --benchmark
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time

# --- 迁移后：确保项目根在 sys.path 内（直接运行 python scripts/xxx.py 时需要）
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import torch
import torch.nn.functional as F

from core import grasp_net as gn
from core import seg_net as sg
from core import training as tr
from scripts.sim import collect_seg_data as cs

torch.set_num_threads(1)


def to_input(rgb, depth):
    """已裁剪好的数据 -> (4,H,W) float32（不做二次裁剪）。"""
    r = np.asarray(rgb, np.float32).transpose(2, 0, 1) / 255.0
    d = gn.normalize_depth(np.asarray(depth, np.float32))
    return np.concatenate([r, d], 0).astype(np.float32)


class SegDataset(torch.utils.data.Dataset):
    """aug=True 时做光照/深度随机化（为真机 RealSense 的噪声与反光做域随机化）。"""

    def __init__(self, files, idx, aug=False, seed=0):
        self.files = files
        self.idx = idx
        self.aug = aug
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        z = np.load(self.files[self.idx[i]])
        rgb = np.asarray(z["rgb"], np.float32)
        dep = z["depth"].astype(np.float32)
        if self.aug:
            # 亮度/对比度抖动：模拟不同环境光与相机自动曝光
            rgb = np.clip(rgb * self.rng.uniform(0.75, 1.25) + self.rng.uniform(-15, 15), 0, 255)
            # 深度噪声 + 整体偏移：模拟结构光/ToF 的深度噪声与标定误差
            dep = dep + self.rng.normal(0.0, 0.004, dep.shape).astype(np.float32) \
                + self.rng.uniform(-0.004, 0.004)
        x = to_input(rgb, dep)
        y = z["mask"].astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)


def dice_loss(logits, y, n_class=None):
    """软 Dice（前景各类平均）：细长目标里背景像素占绝对多数，
    Dice 直接优化重叠率，比纯加权 CE 更贴合 IoU 指标。"""
    n_class = int(logits.shape[1]) if n_class is None else int(n_class)
    prob = torch.softmax(logits, 1)
    onehot = torch.nn.functional.one_hot(y, n_class).permute(0, 3, 1, 2).float()
    total = 0.0
    for c in range(1, n_class):
        p, t = prob[:, c], onehot[:, c]
        total = total + (2.0 * (p * t).sum() + 1.0) / (p.sum() + t.sum() + 1.0)
    return 1.0 - total / (n_class - 1)


def class_weights(files, idx, n_class=sg.N_CLASS, required_ids=None):
    """按像素频率的反比开方加权，抑制前景被背景淹没。

    required_ids 非空时，目标类零像素直接拒绝训练，防止“输出维度有五类、
    实际却从未见过手术剪”的伪四类权重。
    """
    cnt = np.zeros(n_class, np.int64)
    for i in idx:
        cnt += np.bincount(np.load(files[i])["mask"].ravel(), minlength=n_class)
    required = [int(c) for c in (required_ids or ())]
    if any(c < 0 or c >= n_class for c in required):
        raise ValueError("required_ids 超出 n_class 范围")
    missing = [c for c in required if cnt[c] == 0]
    if missing:
        raise ValueError(f"训练集中目标类别没有前景像素: {missing}；"
                         "请检查 collect_seg_data.py 的 --classes 与相机视角")
    freq = cnt / max(1, cnt.sum())
    w = np.sqrt(1.0 / np.maximum(freq, 1e-6))
    w /= w.min()
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def evaluate(model, ds, n_class=sg.N_CLASS, device=None):
    device = device or next(model.parameters()).device
    model.eval()
    inter = np.zeros(n_class, np.int64)
    union = np.zeros(n_class, np.int64)
    fg_i = fg_u = 0
    correct = total = 0
    for i in range(len(ds)):
        x, y = ds[i]
        pred = model(x[None].to(device)).argmax(1)[0].cpu().numpy()
        t = y.numpy()
        correct += int((pred == t).sum())
        total += t.size
        for c in range(n_class):
            inter[c] += int(((pred == c) & (t == c)).sum())
            union[c] += int(((pred == c) | (t == c)).sum())
        fg_i += int(((pred > 0) & (t > 0)).sum())      # 前景并集：detect_tools 实际用的就是它
        fg_u += int(((pred > 0) | (t > 0)).sum())
    model.train()
    iou = inter / np.maximum(union, 1)
    return iou, correct / max(1, total), fg_i / max(1, fg_u)


def _parser():
    ap = argparse.ArgumentParser(description="RGB-D SegNet：CPU/CUDA、AMP、正式划分与多 seed")
    ap.add_argument("--config", default=None, help="YAML/JSON；命令行显式参数优先")
    _tm = os.environ.get("TOOL_MODEL", "b").lower()
    default_data = os.path.join(_ROOT, "data", "seg_net_b" if _tm == "b" else "seg_net")
    ap.add_argument("--data", default=None, help=f"默认 {default_data}")
    ap.add_argument("--classes", default=None,
                    help="逗号分隔；默认启用类，可显式包含 staged scissors")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--extra", default=None)
    ap.add_argument("--init", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true", default=None)
    ap.add_argument("--device", default=None, help="auto/cpu/cuda/cuda:0")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seeds", default=None, help="多 seed，如 0,1,2；每个独立输出")
    ap.add_argument("--split-seed", type=int, default=None)
    ap.add_argument("--min-train", type=int, default=None)
    ap.add_argument("--min-val", type=int, default=None)
    ap.add_argument("--split-mode", choices=["random", "session_stratified"], default=None)
    ap.add_argument("--split-manifest", default=None)
    ap.add_argument("--val-fraction", type=float, default=None)
    ap.add_argument("--test-fraction", type=float, default=None)
    ap.add_argument("--benchmark", action="store_true", default=None,
                    help="只跑 1 epoch 并保存吞吐报告，不保存权重")
    return ap


def _resolve_options(args):
    cfg = tr.load_config(args.config)

    def value(name, section, key, default):
        cli = getattr(args, name)
        return tr.config_value(cfg, section, key, default) if cli is None else cli

    opt = argparse.Namespace(**vars(args))
    _tm = os.environ.get("TOOL_MODEL", "b").lower()
    opt.data = value("data", "data", "path",
                     os.path.join(_ROOT, "data", "seg_net_b" if _tm == "b" else "seg_net"))
    opt.classes = value("classes", "data", "classes", None)
    opt.epochs = int(value("epochs", "train", "epochs", 30))
    opt.batch = int(value("batch", "train", "batch", 8))
    opt.width = int(value("width", "model", "width", sg.DEFAULT_WIDTH))
    opt.lr = float(value("lr", "train", "lr", 1e-3))
    opt.extra = value("extra", "data", "extra", None)
    opt.init = value("init", "model", "init", None)
    opt.out = value("out", "output", "path", sg.MODEL_PATH)
    opt.force = bool(value("force", "output", "force", False))
    opt.device = value("device", "runtime", "device", "auto")
    opt.amp = bool(value("amp", "runtime", "amp", False))
    opt.workers = int(value("workers", "train", "workers", 0))
    opt.seed = int(value("seed", "train", "seed", 0))
    seed_values = args.seeds if args.seeds is not None else tr.config_value(cfg, "train", "seeds", None)
    opt.seeds = tr.parse_seeds(seed_values) if seed_values is not None else [opt.seed]
    opt.split_seed = int(value("split_seed", "split", "seed", 0))
    opt.min_train = int(value("min_train", "train", "min_train", 8))
    opt.min_val = int(value("min_val", "train", "min_val", 1))
    opt.split_mode = value("split_mode", "split", "mode", "random")
    opt.split_manifest = value("split_manifest", "split", "manifest", None)
    opt.val_fraction = float(value("val_fraction", "split", "validation_fraction", 0.1))
    opt.test_fraction = float(value("test_fraction", "split", "test_fraction", 0.1))
    opt.benchmark = bool(value("benchmark", "runtime", "benchmark", False))
    if opt.epochs <= 0:
        raise ValueError("epochs 必须大于 0")
    if opt.workers < 0:
        raise ValueError("workers 不能为负")
    if opt.benchmark:
        opt.epochs = 1
        if len(opt.seeds) != 1:
            raise ValueError("吞吐 benchmark 一次只运行一个 seed")
    opt.config_data = cfg
    return opt


def _backup_output(path, force):
    if not os.path.exists(path):
        return
    if not force:
        raise RuntimeError(f"输出权重已存在: {path}；确认覆盖请加 --force（先备份为 .bak）")
    shutil.copy2(path, path + ".bak")
    print(f"原权重已备份: {path}.bak")


def _metric_dict(iou, acc, union_iou, selected_ids, class_names):
    return {"pixel_accuracy": float(acc), "foreground_union_iou": float(union_iou),
            "selected_class_mean_iou": float(np.mean([iou[i] for i in selected_ids])),
            "per_class_iou": {class_names[i]: float(iou[i]) for i in selected_ids}}


def train_one(opt, seed, out, manifest_path, device, device_info):
    tr.set_seed(seed)
    classes = cs.resolve_classes(opt.classes)
    n_class = cs.n_class_for(classes)
    class_names = cs.class_name_map(classes)
    selected_ids = [cs.CLS_ID[k] for k in classes]
    if not opt.benchmark:
        _backup_output(out, opt.force)

    files = sorted(glob.glob(os.path.join(opt.data, "*.npz")))
    if opt.extra:
        files += sorted(glob.glob(os.path.join(opt.extra, "*.npz")))
    if not files:
        raise RuntimeError(f"{opt.data} 里没有数据，先运行 collect_seg_data.py")
    if opt.split_mode == "session_stratified":
        split, split_manifest = tr.formal_session_split(
            files, manifest_path, seed=opt.split_seed,
            val_fraction=opt.val_fraction, test_fraction=opt.test_fraction)
        train_idx = np.asarray(split["train"], dtype=np.int64)
        val_idx = np.asarray(split["validation"], dtype=np.int64)
        test_idx = np.asarray(split["test"], dtype=np.int64)
    else:
        rng = np.random.RandomState(opt.split_seed)
        perm = rng.permutation(len(files))
        n_val = max(1, int(round(len(files) * opt.val_fraction)))
        val_idx, train_idx = perm[:n_val], perm[n_val:]
        test_idx = np.asarray([], dtype=np.int64)
        split_manifest = {"mode": "legacy_random_by_frame",
                          "warning": "按帧随机划分不是论文正式划分"}
    tr.validate_training_gate(len(train_idx), len(val_idx), opt.batch,
                              min_train=opt.min_train, min_val=opt.min_val)
    ds_tr = SegDataset(files, train_idx, aug=True, seed=seed)
    ds_va = SegDataset(files, val_idx)
    print(f"数据: {len(files)} 场景（训练 {len(train_idx)} / 验证 {len(val_idx)} / "
          f"测试 {len(test_idx)}），split={opt.split_mode}")

    generator = torch.Generator().manual_seed(seed)
    dl = torch.utils.data.DataLoader(
        ds_tr, batch_size=opt.batch, shuffle=True, num_workers=opt.workers,
        drop_last=True, pin_memory=device.type == "cuda", generator=generator,
        persistent_workers=opt.workers > 0)
    model = sg.SegNet(opt.width, n_class=n_class)
    if opt.init:
        sd = torch.load(opt.init, map_location="cpu")
        init_n_class = sg._n_class_from_state(sd)
        if init_n_class != n_class:
            raise ValueError(f"初始化权重类别数不匹配: {opt.init} 输出 {init_n_class} 类，当前需要 {n_class} 类")
        model = sg.SegNet(sg._width_from_state(sd), n_class=n_class)
        model.load_state_dict(sd)
        print(f"从已有权重继续训练: {opt.init}")
    model.to(device)
    print(f"设备: {device}，AMP={opt.amp and device.type == 'cuda'}，"
          f"参数量={sum(p.numel() for p in model.parameters()) / 1e6:.3f}M")
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt.epochs)
    class_w = class_weights(files, train_idx, n_class=n_class,
                            required_ids=selected_ids).to(device)
    print("类别权重:", " ".join(f"{class_names[i]}={float(class_w[i]):.1f}"
                                for i in [0] + selected_ids))
    scaler = tr.make_grad_scaler(device, opt.amp)
    use_amp = opt.amp and device.type == "cuda"
    best = -1.0
    best_state = None
    best_metrics = None
    history = []
    optimizer_steps = 0
    for ep in range(1, opt.epochs + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        total_loss = 0.0
        samples = 0
        epoch_steps = 0
        model.train()
        for x, y in dl:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with tr.amp_context(device, use_amp):
                logits = model(x)
                loss = 0.5 * F.cross_entropy(logits, y, weight=class_w) + 0.5 * dice_loss(
                    logits, y, n_class=n_class)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach())
            samples += int(x.shape[0])
            epoch_steps += 1
            optimizer_steps += 1
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds = time.time() - t0
        scheduler.step()
        iou, acc, union_iou = evaluate(model, ds_va, n_class=n_class, device=device)
        metrics = _metric_dict(iou, acc, union_iou, selected_ids, class_names)
        record = {"epoch": ep, "loss": total_loss / max(1, epoch_steps),
                  "train_seconds": train_seconds, "steps": epoch_steps,
                  "samples_per_second": samples / max(train_seconds, 1e-9),
                  "steps_per_second": epoch_steps / max(train_seconds, 1e-9),
                  "validation": metrics}
        if device.type == "cuda":
            record["cuda_peak_memory_gb"] = torch.cuda.max_memory_allocated(device) / 1024 ** 3
        history.append(record)
        iou_text = " ".join(f"{class_names[i]}={iou[i]:.3f}" for i in selected_ids)
        print(f"  epoch {ep:2d}/{opt.epochs} loss={record['loss']:.4f} | "
              f"验证: 像素准确率={acc * 100:.2f}% 前景IoU={metrics['selected_class_mean_iou']:.3f} "
              f"并集IoU={union_iou:.3f} ({iou_text}) | "
              f"{samples / max(train_seconds, 1e-9):.1f}帧/s {train_seconds:.1f}s", flush=True)
        if union_iou > best:
            best = union_iou
            best_metrics = metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if optimizer_steps <= 0 or best_state is None:
        raise RuntimeError("没有完成任何有效优化 step，拒绝保存权重")
    if opt.benchmark:
        report = {"mode": "benchmark_no_weight_saved", "seed": seed,
                  "device": device_info, "optimizer_steps": optimizer_steps,
                  "history": history, "data": opt.data, "classes": list(classes)}
        report_path = out + ".benchmark.json"
        tr._write_json(report_path, report)
        print(f"吞吐基准完成（未保存权重）: {report_path}")
        return report

    model.load_state_dict(best_state)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    sg.save_model(model, out)
    test_metrics = None
    if len(test_idx):
        test_metrics = _metric_dict(*evaluate(model, SegDataset(files, test_idx),
                                              n_class=n_class, device=device),
                                    selected_ids, class_names)
    card = {"schema_version": 1, "model": "RGB-D SegNet", "seed": seed,
            "weight": os.path.basename(out), "classes": list(classes),
            "class_ids": {k: cs.CLS_ID[k] for k in classes}, "width": model.width,
            "data_domain": "synthetic/simulation; no real-robot validation",
            "data": opt.data, "extra_data": opt.extra, "split_manifest": os.path.abspath(manifest_path),
            "split": split_manifest.get("distribution", split_manifest),
            "optimizer_steps": optimizer_steps, "device": device_info,
            "config": {k: v for k, v in vars(opt).items() if k != "config_data"},
            "metrics": {"best_validation": best_metrics, "frozen_test": test_metrics},
            "history": history}
    tr.write_model_card(out, card)
    print(f"\n训练完成，最佳前景并集 IoU={best:.3f}，模型已保存: {out}")
    return {"weight": out, "seed": seed, "metrics": card["metrics"],
            "optimizer_steps": optimizer_steps, "device": device_info, "history": history}


def main():
    opt = _resolve_options(_parser().parse_args())
    device = tr.select_device(opt.device)
    device_info = tr.gpu_self_test(device)
    print("设备自检:", json.dumps(device_info, ensure_ascii=False))
    base_out = opt.out
    manifest_path = opt.split_manifest or base_out + ".split.json"
    results = []
    for seed in opt.seeds:
        out = tr.seeded_output(base_out, seed, len(opt.seeds) > 1)
        results.append(train_one(opt, seed, out, manifest_path, device, device_info))
    if len(results) > 1:
        summary_path = base_out + ".multiseed.json"
        tr._write_json(summary_path, {"seeds": opt.seeds, "runs": results})
        print(f"多 seed 汇总: {summary_path}")


if __name__ == "__main__":
    main()
