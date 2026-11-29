# -*- coding: utf-8 -*-
"""训练抓取参数网络（CPU）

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
import math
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

from core import grasp_net as gn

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
def evaluate(model, ds):
    """逐图评估：取全图峰值 -> 是否落在"可行抓取区"（目标质量 q>0.5），
    与最近高质量可行点的距离，以及图像角度/宽度误差。"""
    model.eval()
    pos_err, phi_err, w_err, quals, hits = [], [], [], [], []
    for i in range(len(ds)):
        x, _ = ds[i]
        q, c, s, w = gn.split_output(model(x[None]))
        qmap = q[0, 0].numpy()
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


def main():
    ap = argparse.ArgumentParser()
    # 数据目录随 TOOL_MODEL 走，避免"A 档数据训练出 B 档权重路径"的覆盖事故
    _tm = os.environ.get("TOOL_MODEL", "b").lower()
    _default_data = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                                 "grasp_net_region_b" if _tm == "b" else "grasp_net_region")
    ap.add_argument("--data", default=_default_data)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=gn.MODEL_PATH)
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
    if not files:
        raise SystemExit(f"{args.data} 里没有数据，先运行 collect_grasp_data.py")
    depths, labels = [], []
    n_legacy = 0
    for f in files:
        z = np.load(f)
        depths.append(z["depth"])
        if z["labels"].ndim == 2 and z["labels"].shape[1] == 4:
            n_legacy += 1
        labels.append(load_quality_labels(z["labels"], f))
    n = len(depths)
    if n_legacy:
        print(f"注意: {n_legacy}/{n} 个场景是旧 4 列标签，已补质量=1.0")
    print(f"数据: {n} 个场景, {sum(len(l) for l in labels)} 条标签")

    # 按场景划分，避免同一场景的样本同时出现在训练/验证
    rng = np.random.RandomState(0)
    idx = rng.permutation(n)
    n_val = max(1, int(round(n * 0.1)))
    tr_idx, va_idx = idx[n_val:], idx[:n_val]      # 打乱后前 10% 当验证（避免最后采集的分布偏差）
    ds_tr = GraspDataset([depths[i] for i in tr_idx], [labels[i] for i in tr_idx])
    ds_va = GraspDataset([depths[i] for i in va_idx], [labels[i] for i in va_idx])
    print(f"训练场景={len(ds_tr)} 验证场景={len(ds_va)}")

    dl = torch.utils.data.DataLoader(ds_tr, batch_size=args.batch, shuffle=True,
                                     num_workers=0, drop_last=True)
    model = gn.GraspNet()
    print(f"参数量={sum(p.numel() for p in model.parameters()) / 1e6:.3f}M")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best, best_m = -1.0, None
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tot, tq, ta, tw = 0.0, 0.0, 0.0, 0.0
        for x, t in dl:
            opt.zero_grad()
            raw = model(x)
            loss, lq, la, lw = compute_loss(raw, t)
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            tq += float(lq.detach())
            ta += float(la.detach())
            tw += float(lw.detach())
        sched.step()
        nb = max(1, len(dl))
        m = evaluate(model, ds_va)
        print(f"  epoch {ep:2d}/{args.epochs} loss={tot / nb:.4f} "
              f"(q={tq / nb:.4f} a={ta / nb:.4f} w={tw / nb:.4f}) | "
              f"验证: 命中可行区={m['hit']:.0f}% 质量={m['qual']:.2f} "
              f"距高质量点={m['pos']:.1f}px(最差{m['pos_max']:.0f}) "
              f"图像角={m['phi']:.1f}° 宽度={m['w']:.2f}mm | {time.time() - t0:.1f}s", flush=True)
        score = m["hit"] + 100.0 * m["qual"]
        if score > best:
            best, best_m = score, m
            gn.save_model(model, args.out)
    print(f"\n训练完成，最佳命中可行区={best_m['hit']:.0f}% 质量={best_m['qual']:.2f}，"
          f"模型已保存: {args.out}")


if __name__ == "__main__":
    main()
