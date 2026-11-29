# -*- coding: utf-8 -*-
"""训练器械分割网络（CPU）

数据来自 collect_seg_data.py（颜色已随机化，网络只能靠形状/深度识别）。
损失：加权交叉熵（前景像素只占约 2.4%）。
验证指标：逐类 IoU、总像素准确率。

用法：
  python scripts/sim/train_seg_net.py --epochs 30
"""
import argparse
import glob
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

torch.set_num_threads(1)


def to_input(rgb, depth):
    """已裁剪好的数据 -> (4,H,W) float32（不做二次裁剪）。"""
    r = np.asarray(rgb, np.float32).transpose(2, 0, 1) / 255.0
    d = gn.normalize_depth(np.asarray(depth, np.float32))
    return np.concatenate([r, d], 0).astype(np.float32)


class SegDataset(torch.utils.data.Dataset):
    """aug=True 时做光照/深度随机化（为真机 RealSense 的噪声与反光做域随机化）。"""

    def __init__(self, files, idx, aug=False):
        self.files = files
        self.idx = idx
        self.aug = aug
        self.rng = np.random.RandomState(0)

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


def dice_loss(logits, y):
    """软 Dice（前景 3 类平均）：细长目标里背景像素占绝对多数，
    Dice 直接优化重叠率，比纯加权 CE 更贴合 IoU 指标。"""
    prob = torch.softmax(logits, 1)
    onehot = torch.nn.functional.one_hot(y, sg.N_CLASS).permute(0, 3, 1, 2).float()
    total = 0.0
    for c in range(1, sg.N_CLASS):
        p, t = prob[:, c], onehot[:, c]
        total = total + (2.0 * (p * t).sum() + 1.0) / (p.sum() + t.sum() + 1.0)
    return 1.0 - total / (sg.N_CLASS - 1)


def class_weights(files, idx):
    """按像素频率的反比开方加权，抑制前景被背景淹没。"""
    cnt = np.zeros(sg.N_CLASS, np.int64)
    for i in idx:
        cnt += np.bincount(np.load(files[i])["mask"].ravel(), minlength=sg.N_CLASS)
    freq = cnt / max(1, cnt.sum())
    w = np.sqrt(1.0 / np.maximum(freq, 1e-6))
    w /= w.min()
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def evaluate(model, ds):
    model.eval()
    inter = np.zeros(sg.N_CLASS, np.int64)
    union = np.zeros(sg.N_CLASS, np.int64)
    fg_i = fg_u = 0
    correct = total = 0
    for i in range(len(ds)):
        x, y = ds[i]
        pred = model(x[None]).argmax(1)[0].numpy()
        t = y.numpy()
        correct += int((pred == t).sum())
        total += t.size
        for c in range(sg.N_CLASS):
            inter[c] += int(((pred == c) & (t == c)).sum())
            union[c] += int(((pred == c) | (t == c)).sum())
        fg_i += int(((pred > 0) & (t > 0)).sum())      # 前景并集：detect_tools 实际用的就是它
        fg_u += int(((pred > 0) | (t > 0)).sum())
    model.train()
    iou = inter / np.maximum(union, 1)
    return iou, correct / max(1, total), fg_i / max(1, fg_u)


def main():
    ap = argparse.ArgumentParser()
    # 数据目录随 TOOL_MODEL 走，避免"A 档数据训练出 B 档权重路径"的覆盖事故
    _tm = os.environ.get("TOOL_MODEL", "b").lower()
    _default_data = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                                 "seg_net_b" if _tm == "b" else "seg_net")
    ap.add_argument("--data", default=_default_data)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--width", type=int, default=sg.DEFAULT_WIDTH,
                    help="网络首层通道数（默认 16；32 = 容量翻倍）")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--extra", default=None, help="额外数据目录，与本目录合并训练（域自适应）")
    ap.add_argument("--init", default=None, help="从已有权重继续训练")
    ap.add_argument("--out", default=sg.MODEL_PATH)
    ap.add_argument("--force", action="store_true",
                    help="覆盖已存在的权重（默认拒绝，避免误覆盖 data 下的活跃权重）")
    args = ap.parse_args()

    if os.path.exists(args.out):
        if not args.force:
            raise SystemExit(f"输出权重已存在: {args.out}\n"
                             f"确认覆盖请加 --force（原文件会先备份为 .bak）")
        bak = args.out + ".bak"
        try:
            shutil.copy2(args.out, bak)
            print(f"原权重已备份: {bak}")
        except OSError as e:
            print(f"[警告] 备份失败({e})，继续覆盖")

    files = sorted(glob.glob(os.path.join(args.data, "*.npz")))
    if args.extra:
        files += sorted(glob.glob(os.path.join(args.extra, "*.npz")))
    if not files:
        raise SystemExit(f"{args.data} 里没有数据，先运行 collect_seg_data.py")
    n = len(files)
    rng = np.random.RandomState(0)
    perm = rng.permutation(n)
    n_val = max(1, int(round(n * 0.1)))
    va, tr = perm[:n_val], perm[n_val:]
    ds_tr, ds_va = SegDataset(files, tr, aug=True), SegDataset(files, va)
    print(f"数据: {n} 场景（训练 {len(tr)} / 验证 {len(va)}）")

    dl = torch.utils.data.DataLoader(ds_tr, batch_size=args.batch, shuffle=True,
                                     num_workers=0, drop_last=True)
    model = sg.SegNet(args.width)
    if args.init:
        sd = torch.load(args.init, map_location="cpu")
        model = sg.SegNet(sg._width_from_state(sd))
        model.load_state_dict(sd)
        print(f"从已有权重继续训练: {args.init}")
    print(f"参数量={sum(p.numel() for p in model.parameters()) / 1e6:.3f}M")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    w = class_weights(files, tr)
    print("类别权重:", " ".join(f"{sg.CLASS_NAMES[i]}={float(w[i]):.1f}" for i in range(sg.N_CLASS)))

    best = -1.0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tot = 0.0
        for x, y in dl:
            opt.zero_grad()
            logits = model(x)
            # 加权 CE 保类别分辨，Dice 保细长目标的边界重叠
            loss = 0.5 * F.cross_entropy(logits, y, weight=w) + 0.5 * dice_loss(logits, y)
            loss.backward()
            opt.step()
            tot += float(loss.detach())
        sched.step()
        iou, acc, uni_iou = evaluate(model, ds_va)
        fg_iou = float(iou[1:].mean())
        print(f"  epoch {ep:2d}/{args.epochs} loss={tot / max(1, len(dl)):.4f} | "
              f"验证: 像素准确率={acc * 100:.2f}% 前景IoU={fg_iou:.3f} 并集IoU={uni_iou:.3f} "
              f"(刀={iou[1]:.3f} 钳={iou[2]:.3f} 镊={iou[3]:.3f}) | {time.time() - t0:.1f}s",
              flush=True)
        if uni_iou > best:
            best = uni_iou
            sg.save_model(model, args.out)
    print(f"\n训练完成，最佳前景并集 IoU={best:.3f}，模型已保存: {args.out}")


if __name__ == "__main__":
    main()
