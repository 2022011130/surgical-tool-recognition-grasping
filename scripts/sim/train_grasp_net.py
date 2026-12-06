# -*- coding: utf-8 -*-
"""训练抓取参数网络（CPU/CUDA，可选 AMP）

数据来自 collect_grasp_data.py。损失：
  质量热图   全图 MSE（GG-CNN 做法）
  角度/宽度  只在工具区域（热图目标 > 0）做 MSE
验证指标：抓取点像素误差、图像角度误差、世界 yaw 误差、宽度误差。

用法：
  python scripts/sim/train_grasp_net.py --epochs 40
  python scripts/sim/train_grasp_net.py --epochs 10 --batch 4     # 更省内存
"""
import argparse
import glob
import json
import math
import os
import shutil
import sys
import time
import types

# --- 迁移后：确保项目根在 sys.path 内（直接运行 python scripts/xxx.py 时需要）
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import torch

from core import grasp_net as gn
from core import training as tr
from scripts.sim import collect_grasp_data as cg

torch.set_num_threads(1)   # 本机多线程 BLAS 不稳定，单线程训练


class GraspDataset(torch.utils.data.Dataset):
    def __init__(self, depths, labels):
        self.depths = depths      # list of (H,W) float16 米
        self.labels = labels      # list of (N,5) float32: u,v,phi,width,quality

    def __len__(self):
        return len(self.depths)

    def __getitem__(self, i):
        x = gn.normalize_depth(self.depths[i].astype(np.float32))          # (1,H,W)
        t = gn.encode_targets([tuple(r) for r in self.labels[i]])          # (4,H,W)
        return torch.from_numpy(x), torch.from_numpy(t)


def compute_loss(raw, target):
    q, c, s, w = gn.split_output(raw)
    tq, tc, ts, tw = target[:, 0:1], target[:, 1:2], target[:, 2:3], target[:, 3:4]
    # 质量热图里工具只占约 1% 像素，直接 MSE 会退化成"全预测 0"，
    # 因此对正样本区域加权（背景 1、峰值 31）
    loss_q = (((q - tq) ** 2) * (1.0 + 30.0 * tq)).mean()
    m = (tq > 0.05).float()
    denom = m.sum().clamp(min=1.0)
    loss_a = (((c - tc) ** 2 + (s - ts) ** 2) * m).sum() / denom
    loss_w = (((w - tw) ** 2) * m).sum() / denom / (gn.WIDTH_MAX ** 2)
    return loss_q + 0.5 * loss_a + loss_w, loss_q, loss_a, loss_w


def wrap_deg(a):
    return abs(math.degrees(math.atan2(math.sin(a), math.cos(a))))


@torch.no_grad()
def evaluate(model, ds, device=None):
    """逐图评估：取全图峰值 -> 是否落在"可行抓取区"（目标质量 q>0.5），
    与最近高质量可行点的距离，以及图像角度/宽度误差。"""
    model.eval()
    device = device or torch.device("cpu")
    pos_err, phi_err, w_err, quals, hits = [], [], [], [], []
    for i in range(len(ds)):
        x, _ = ds[i]
        q, c, s, w = gn.split_output(model(x[None].to(device)))
        qmap = q[0, 0].detach().cpu().numpy()
        v, u = np.unravel_index(int(np.argmax(qmap)), qmap.shape)
        lab = ds.labels[i]                                    # (N,5) u,v,phi,width,q
        tq = gn.encode_targets([tuple(r) for r in lab])[0]     # 目标质量图
        quals.append(float(tq[v, u]))
        hits.append(float(tq[v, u] >= 0.5))
        if len(lab) == 0:
            continue
        good = lab[lab[:, 4] >= 0.7 * float(lab[:, 4].max())]
        d = np.hypot(good[:, 0] - u, good[:, 1] - v)
        k = int(np.argmin(d))
        pos_err.append(float(d[k]))
        phi_p = 0.5 * math.atan2(float(s[0, 0, v, u]), float(c[0, 0, v, u]))
        dphi = wrap_deg(phi_p - good[k, 2])
        phi_err.append(min(dphi, 180 - dphi))
        w_err.append(abs(float(w[0, 0, v, u]) - good[k, 3]) * 1000)
    model.train()
    return {
        "pos": float(np.mean(pos_err)) if pos_err else 0.0,
        "pos_max": float(np.max(pos_err)) if pos_err else 0.0,
        "phi": float(np.mean(phi_err)) if phi_err else 0.0,
        "w": float(np.mean(w_err)) if w_err else 0.0,
        "qual": float(np.mean(quals)) if quals else 0.0,
        "hit": float(np.mean(hits)) * 100 if hits else 0.0,
    }


def load_quality_labels(raw, path):
    """统一成 (N,5) u,v,phi,width,quality。

    兼容两代数据：
      旧数据 4 列（无质量列）-> 补 1.0
      新数据 5 列（第 5 列是质量 0~1）
    若第 5 列出现 >1 的值，说明误用了分割数据集（它的第 5 列是类别号 1/2/3），
    直接报错，避免静默训出错误标签。
    """
    lab = np.asarray(raw, np.float32)
    if lab.size == 0:
        return lab.reshape(0, 5)
    if lab.ndim != 2 or lab.shape[1] not in (4, 5):
        raise SystemExit(f"{path}: 标签形状 {lab.shape}，应为 (N,4) 或 (N,5)")
    if lab.shape[1] == 4:
        lab = np.hstack([lab, np.ones((len(lab), 1), np.float32)])
    q_max = float(lab[:, 4].max())
    if q_max > 1.0 + 1e-6:
        raise SystemExit(
            f"{path}: 第 5 列最大值={q_max:.2f} > 1。这是分割数据集（第 5 列是类别号），"
            f"不能用于抓取训练；请用 collect_grasp_data.py 采的数据")
    return lab


def load_label_classes(raw, path, n_labels):
    """读取与 labels 逐行对齐的类别名；旧数据没有该字段时返回 None。"""
    if raw is None:
        return None
    classes = np.asarray(raw, dtype=np.str_)
    if classes.ndim != 1 or len(classes) != n_labels:
        raise SystemExit(f"{path}: label_classes 形状 {classes.shape}，应为 ({n_labels},)，"
                         "且必须与 labels 逐行对齐")
    unknown = sorted(set(classes) - set(cg.CLS_ID))
    if unknown:
        raise SystemExit(f"{path}: label_classes 含未注册类别: {', '.join(unknown)}")
    return classes


def class_counts(class_rows, required):
    return {key: int(sum(np.count_nonzero(rows == key) for rows in class_rows
                         if rows is not None))
            for key in required}


def audit_class_coverage(class_rows, required, context="训练"):
    """显式 --classes 必须在实际训练标签中逐类覆盖，旧无元信息数据不能冒充。"""
    if any(rows is None for rows in class_rows):
        raise ValueError(f"{context}类别覆盖审计失败：旧数据缺少 label_classes，"
                         "显式 --classes 训练请使用新版采集数据")
    counts = class_counts(class_rows, required)
    missing = [key for key, count in counts.items() if count < 1]
    if missing:
        raise ValueError(f"{context}类别覆盖门禁失败，没有实际标签: {', '.join(missing)}")
    return counts


def validate_training_split(n_samples, n_train, batch, total_labels):
    """保证训练/验证划分和 drop_last 后确有训练 batch。"""
    if n_samples < 2:
        raise ValueError(f"至少需要 2 个场景（训练/验证各至少 1 个），实际 {n_samples}")
    if total_labels < 1:
        raise ValueError("筛选类别后没有任何抓取标签，拒绝训练空数据")
    if batch < 1:
        raise ValueError("--batch 必须 >= 1")
    if n_train < 1:
        raise ValueError("训练场景为 0，请增加数据")
    if batch > n_train:
        raise ValueError(f"--batch={batch} 大于训练场景数 {n_train}，drop_last 后 optimizer step=0；"
                         f"请使用 --batch {n_train} 或更小，或增加数据")


def resolve_device(name):
    """兼容旧单参数接口，实际设备解析复用共享训练运行时。"""
    try:
        return tr.select_device(name)
    except RuntimeError as e:
        raise ValueError(str(e))


def make_grad_scaler(enabled, device=None):
    """兼容旧测试；CUDA scaler 由共享运行时创建，CPU 始终禁用 scaler。"""
    device = torch.device(device or ("cuda" if enabled else "cpu"))
    return tr.make_grad_scaler(device, enabled)


def amp_context(device, enabled):
    """保留已有 CPU bfloat16 AMP；CUDA/关闭路径复用共享实现。"""
    if enabled and device.type == "cpu":
        return torch.autocast(device_type="cpu", dtype=torch.bfloat16)
    return tr.amp_context(device, enabled)


def _default_output(classes):
    if tuple(classes) == cg.DEFAULT_CLASSES:
        return gn.MODEL_PATH
    stem, ext = os.path.splitext(gn.MODEL_PATH)
    return stem + "_" + "-".join(classes) + ext


def _parser():
    ap = argparse.ArgumentParser(description="GraspNet：CPU/CUDA、AMP、正式划分与多 seed")
    ap.add_argument("--config", default=None, help="YAML/JSON；命令行显式参数优先")
    ap.add_argument("--data", default=None, help="数据根目录；包含直接 NPZ 与一层 session 子目录")
    ap.add_argument("--classes", default=None,
                    help="逗号分隔；默认旧三类，显式选择时审计 label_classes 覆盖")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--device", default=None, help="cpu / cuda / cuda:N / auto（无配置默认 CPU）")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None,
                    help="CUDA=float16，CPU=bfloat16")
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seeds", default=None, help="多 seed，如 0,1,2；共享同一冻结划分")
    ap.add_argument("--split-seed", type=int, default=None)
    ap.add_argument("--split-mode", choices=["random", "session_stratified"], default=None)
    ap.add_argument("--split-manifest", default=None)
    ap.add_argument("--val-fraction", type=float, default=None)
    ap.add_argument("--test-fraction", type=float, default=None)
    ap.add_argument("--min-train", type=int, default=None)
    ap.add_argument("--min-val", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--benchmark", action=argparse.BooleanOptionalAction, default=None,
                    help="只跑 1 epoch 并保存吞吐 JSON，不保存权重")
    return ap


def _resolve_options(args):
    cfg = tr.load_config(args.config)

    def value(name, section, key, default):
        cli = getattr(args, name)
        return tr.config_value(cfg, section, key, default) if cli is None else cli

    opt = argparse.Namespace(**vars(args))
    opt.classes = value("classes", "data", "classes", None)
    classes = cg.resolve_classes(opt.classes)
    opt.data = value("data", "data", "path", cg.default_output_dir(classes))
    opt.epochs = int(value("epochs", "train", "epochs", 40))
    opt.batch = int(value("batch", "train", "batch", 8))
    opt.lr = float(value("lr", "train", "lr", 1e-3))
    opt.device = value("device", "runtime", "device", "cpu")
    opt.amp = bool(value("amp", "runtime", "amp", False))
    opt.out = value("out", "output", "path", _default_output(classes))
    opt.force = bool(value("force", "output", "force", False))
    opt.seed = int(value("seed", "train", "seed", 0))
    seed_values = args.seeds if args.seeds is not None else tr.config_value(cfg, "train", "seeds", None)
    opt.seeds = tr.parse_seeds(seed_values) if seed_values is not None else [opt.seed]
    opt.split_seed = int(value("split_seed", "split", "seed", 0))
    opt.split_mode = value("split_mode", "split", "mode", "random")
    opt.split_manifest = value("split_manifest", "split", "manifest", None)
    opt.val_fraction = float(value("val_fraction", "split", "validation_fraction", 0.1))
    opt.test_fraction = float(value("test_fraction", "split", "test_fraction", 0.1))
    opt.min_train = int(value("min_train", "train", "min_train", 1))
    opt.min_val = int(value("min_val", "train", "min_val", 1))
    opt.workers = int(value("workers", "train", "workers", 0))
    opt.benchmark = bool(value("benchmark", "runtime", "benchmark", False))
    if opt.epochs < 1 or opt.lr <= 0:
        raise ValueError("epochs 必须 >= 1，lr 必须 > 0")
    if opt.workers < 0 or opt.min_train < 1 or opt.min_val < 1:
        raise ValueError("workers 不能为负，min_train/min_val 必须 >= 1")
    if opt.split_mode not in ("random", "session_stratified"):
        raise ValueError("split.mode 仅支持 random/session_stratified")
    if not 0 < opt.val_fraction < 1:
        raise ValueError("val_fraction 必须在 (0,1) 内")
    if opt.benchmark:
        opt.epochs = 1
        if len(opt.seeds) != 1:
            raise ValueError("吞吐 benchmark 一次只运行一个 seed")
    opt.config_data = cfg
    return opt


def discover_data_files(root):
    """递归发现后仅接受根目录与一层 session 目录，忽略更深的无关数据。"""
    candidates = sorted(glob.glob(os.path.join(root, "**", "*.npz"), recursive=True))
    files, skipped = [], []
    for path in candidates:
        rel = os.path.normpath(os.path.relpath(path, root))
        if len(rel.split(os.sep)) <= 2:
            files.append(path)
        else:
            skipped.append(path)
    direct = sum(os.path.dirname(path) == os.path.normpath(root) for path in files)
    print(f"数据glob: recursive=True root={os.path.abspath(root)} 直接文件={direct} "
          f"session文件={len(files) - direct} 忽略更深层文件={len(skipped)}")
    if skipped:
        print("忽略嵌套样例: " + ", ".join(os.path.relpath(path, root) for path in skipped[:3]))
    return files


def load_data(files, classes, explicit_classes):
    depths, labels, label_classes = [], [], []
    n_legacy = 0
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            depth = z["depth"]
            raw_labels = z["labels"]
            raw_classes = z["label_classes"] if "label_classes" in z.files else None
        if raw_labels.ndim == 2 and raw_labels.shape[1] == 4:
            n_legacy += 1
        lab = load_quality_labels(raw_labels, path)
        cls = load_label_classes(raw_classes, path, len(lab))
        if cls is None and explicit_classes:
            raise ValueError(f"{path}: 显式 --classes 需要 label_classes 做覆盖审计；"
                             "旧数据不能证明各类别有实际标签")
        if cls is not None:
            keep = np.isin(cls, classes)
            lab = lab[keep]
            cls = cls[keep]
        depths.append(depth)
        labels.append(lab)
        label_classes.append(cls)
    if n_legacy:
        print(f"注意: {n_legacy}/{len(files)} 个场景是旧 4 列标签，已补质量=1.0")
    return depths, labels, label_classes


def split_dataset(files, opt):
    """旧 random 按帧划分保持原算法；正式模式复用共享 session 冻结划分。"""
    if opt.split_mode == "session_stratified":
        split, manifest = tr.formal_session_split(
            files, opt.split_manifest, seed=opt.split_seed,
            val_fraction=opt.val_fraction, test_fraction=opt.test_fraction)
        return {key: np.asarray(split[key], dtype=np.int64)
                for key in ("train", "validation", "test")}, manifest
    rng = np.random.RandomState(opt.split_seed)
    idx = rng.permutation(len(files))
    n_val = max(1, int(round(len(files) * opt.val_fraction)))
    split = {"train": idx[n_val:], "validation": idx[:n_val],
             "test": np.asarray([], dtype=np.int64)}
    manifest = {"mode": "legacy_random_by_frame",
                "warning": "按帧随机划分不是论文正式划分",
                "distribution": {key: {"frames": len(split[key])}
                                 for key in ("train", "validation", "test")}}
    return split, manifest


def _backup_output(path, force):
    if not os.path.exists(path):
        return
    if not force:
        raise SystemExit(f"输出权重已存在: {path}\n确认覆盖请加 --force（原文件会先备份为 .bak）")
    try:
        shutil.copy2(path, path + ".bak")
        print(f"原权重已备份: {path}.bak")
    except OSError as e:
        print(f"[警告] 备份失败({e})，继续覆盖")


def _install_step_counter(optimizer, state):
    """只统计实际进入 optimizer.step 的调用；GradScaler 跳步不会计数。"""
    original_step = optimizer.step

    def counted_step(_optimizer, *args, **kwargs):
        result = original_step(*args, **kwargs)
        state["actual_steps"] += 1
        return result

    # 保留 bound-method 结构，兼容 PyTorch LR scheduler 对 optimizer.step 的包装。
    optimizer.step = types.MethodType(counted_step, optimizer)


def train_one(opt, seed, out, manifest_path, device, device_info):
    tr.set_seed(seed)
    classes = cg.resolve_classes(opt.classes)
    explicit_classes = opt.classes is not None
    opt.split_manifest = manifest_path
    files = discover_data_files(opt.data)
    if not files:
        raise SystemExit(f"{opt.data} 里没有数据，先运行 collect_grasp_data.py")
    try:
        depths, labels, label_classes = load_data(files, classes, explicit_classes)
        total_labels = sum(len(lab) for lab in labels)
        print(f"数据: {len(files)} 个场景, {total_labels} 条标签；类别={','.join(classes)}")
        has_class_meta = any(rows is not None for rows in label_classes)
        data_coverage = class_counts(label_classes, classes) if has_class_meta else None
        if explicit_classes:
            data_coverage = audit_class_coverage(label_classes, classes, context="数据")
            print(f"数据类别覆盖: {data_coverage}")
        elif data_coverage is not None:
            print(f"数据类别标签数: {data_coverage}")

        split, split_manifest = split_dataset(files, opt)
        tr_idx = split["train"]
        va_idx = split["validation"]
        test_idx = split["test"]
        # 先跑旧门禁以保留错误语义，再应用共享 min_train/min_val 门禁。
        validate_training_split(len(files), len(tr_idx), opt.batch, total_labels)
        tr.validate_training_gate(len(tr_idx), len(va_idx), opt.batch,
                                  min_train=opt.min_train, min_val=opt.min_val)
        train_coverage = None
        if explicit_classes:
            train_rows = [label_classes[i] for i in tr_idx]
            train_coverage = audit_class_coverage(train_rows, classes, context="训练集")
            print(f"训练集类别覆盖: {train_coverage}")
        elif has_class_meta:
            train_coverage = class_counts([label_classes[i] for i in tr_idx], classes)
    except ValueError as e:
        raise SystemExit(str(e))

    ds_tr = GraspDataset([depths[i] for i in tr_idx], [labels[i] for i in tr_idx])
    ds_va = GraspDataset([depths[i] for i in va_idx], [labels[i] for i in va_idx])
    print(f"训练场景={len(ds_tr)} 验证场景={len(ds_va)} 冻结测试场景={len(test_idx)} "
          f"split={opt.split_mode} seed={seed}")
    generator = torch.Generator().manual_seed(seed)
    dl = torch.utils.data.DataLoader(
        ds_tr, batch_size=opt.batch, shuffle=True, num_workers=opt.workers,
        drop_last=True, pin_memory=device.type == "cuda", generator=generator,
        persistent_workers=opt.workers > 0)
    if len(dl) < 1:
        raise SystemExit("batch 门禁失败：DataLoader 没有训练 batch，拒绝保存模型")
    if not opt.benchmark:
        _backup_output(out, opt.force)

    model = gn.GraspNet().to(device)
    print(f"参数量={sum(p.numel() for p in model.parameters()) / 1e6:.3f}M  "
          f"device={device} AMP={'on' if opt.amp else 'off'} workers={opt.workers}")
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)
    step_state = {"actual_steps": 0}
    _install_step_counter(optimizer, step_state)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt.epochs)
    cuda_amp = opt.amp and device.type == "cuda"
    scaler = make_grad_scaler(opt.amp, device=device)

    best, best_m, best_state = -1.0, None, None
    history = []
    for ep in range(1, opt.epochs + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        tot, tq, ta, tw = 0.0, 0.0, 0.0, 0.0
        epoch_start_steps = step_state["actual_steps"]
        samples = 0
        model.train()
        for x, t in dl:
            x = x.to(device, non_blocking=True)
            t = t.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with amp_context(device, opt.amp):
                raw = model(x)
                loss, lq, la, lw = compute_loss(raw, t)
            if cuda_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            samples += int(x.shape[0])
            tot += float(loss.detach())
            tq += float(lq.detach())
            ta += float(la.detach())
            tw += float(lw.detach())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds = time.perf_counter() - t0
        epoch_steps = step_state["actual_steps"] - epoch_start_steps
        scheduler.step()
        nb = max(1, epoch_steps)
        metrics = evaluate(model, ds_va, device=device)
        record = {"epoch": ep, "loss": tot / nb, "loss_q": tq / nb,
                  "loss_angle": ta / nb, "loss_width": tw / nb,
                  "train_seconds": train_seconds, "steps": epoch_steps, "frames": samples,
                  "frames_per_second": samples / max(train_seconds, 1e-9),
                  "steps_per_second": epoch_steps / max(train_seconds, 1e-9),
                  "validation": metrics}
        if device.type == "cuda":
            record["cuda_peak_memory_gb"] = torch.cuda.max_memory_allocated(device) / 1024 ** 3
        history.append(record)
        print(f"  epoch {ep:2d}/{opt.epochs} loss={record['loss']:.4f} "
              f"(q={record['loss_q']:.4f} a={record['loss_angle']:.4f} "
              f"w={record['loss_width']:.4f}) | 验证: 命中可行区={metrics['hit']:.0f}% "
              f"质量={metrics['qual']:.2f} 距高质量点={metrics['pos']:.1f}px "
              f"图像角={metrics['phi']:.1f}° 宽度={metrics['w']:.2f}mm | "
              f"steps={epoch_steps} {record['frames_per_second']:.2f}帧/s "
              f"{train_seconds:.1f}s", flush=True)
        score = metrics["hit"] + 100.0 * metrics["qual"]
        if epoch_steps > 0 and score > best:
            best, best_m = score, metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    optimizer_steps = step_state["actual_steps"]
    if optimizer_steps < 1 or best_state is None or best_m is None:
        raise SystemExit("训练没有产生有效 optimizer step，未保存模型")
    if opt.benchmark:
        train_seconds = sum(item["train_seconds"] for item in history)
        frames = sum(item["frames"] for item in history)
        report = {"mode": "benchmark_no_weight_saved", "seed": seed,
                  "epochs": 1, "optimizer_steps": optimizer_steps,
                  "frames_per_second": frames / max(train_seconds, 1e-9),
                  "steps_per_second": optimizer_steps / max(train_seconds, 1e-9),
                  "device": device_info, "data": os.path.abspath(opt.data),
                  "classes": list(classes), "split": split_manifest.get("distribution", split_manifest),
                  "history": history}
        if device.type == "cuda":
            report["cuda_peak_memory_gb"] = max(item["cuda_peak_memory_gb"] for item in history)
        report_path = out + ".benchmark.json"
        tr._write_json(report_path, report)
        print(f"吞吐基准完成（未保存权重）: {report_path}")
        return report

    model.load_state_dict(best_state)
    gn.save_model(model, out)
    test_metrics = None
    if len(test_idx):
        ds_test = GraspDataset([depths[i] for i in test_idx], [labels[i] for i in test_idx])
        test_metrics = evaluate(model, ds_test, device=device)
    card = {"schema_version": 1, "model": "GG-CNN style GraspNet", "seed": seed,
            "weight": os.path.basename(out), "classes": list(classes),
            "class_ids": {key: cg.CLS_ID[key] for key in classes},
            "data_domain": "synthetic/simulation depth-only; no real-robot validation",
            "data": os.path.abspath(opt.data), "file_count": len(files),
            "split_mode": opt.split_mode,
            "split_manifest": os.path.abspath(manifest_path)
            if opt.split_mode == "session_stratified" else None,
            "split": split_manifest.get("distribution", split_manifest),
            "class_coverage": {"all": data_coverage, "train": train_coverage},
            "optimizer_steps": optimizer_steps, "device": device_info,
            "config": {k: v for k, v in vars(opt).items() if k != "config_data"},
            "metrics": {"best_validation": best_m, "frozen_test": test_metrics},
            "history": history}
    tr.write_model_card(out, card)
    print(f"\n训练完成，最佳命中可行区={best_m['hit']:.0f}% 质量={best_m['qual']:.2f}，"
          f"optimizer steps={optimizer_steps}，模型已保存: {out}")
    return {"weight": out, "model_card": out + ".model_card.json", "seed": seed,
            "metrics": card["metrics"], "optimizer_steps": optimizer_steps,
            "device": device_info, "history": history}


def main():
    try:
        opt = _resolve_options(_parser().parse_args())
        device = resolve_device(opt.device)
        device_info = tr.gpu_self_test(device)
    except (ValueError, RuntimeError) as e:
        raise SystemExit(str(e))
    print("设备自检:", json.dumps(device_info, ensure_ascii=False))
    base_out = opt.out
    manifest_path = opt.split_manifest or base_out + ".split.json"
    results = []
    for seed in opt.seeds:
        out = tr.seeded_output(base_out, seed, len(opt.seeds) > 1)
        results.append(train_one(opt, seed, out, manifest_path, device, device_info))
    if len(results) > 1:
        summary_path = base_out + ".multiseed.json"
        tr._write_json(summary_path, {"seeds": opt.seeds, "runs": results,
                                      "split_manifest": os.path.abspath(manifest_path)})
        print(f"多 seed 汇总: {summary_path}")
    return results


if __name__ == "__main__":
    main()
