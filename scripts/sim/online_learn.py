# -*- coding: utf-8 -*-
"""失败样本回流 + 增量微调（在线学习的轻量版）

流程：
  1. demo_grasp 抓取失败/打滑时调用 record_failure()，把那一帧的深度图裁剪、
     掩码、抓取点（网络像素）与失败原因存到 data/fail_buffer/。
  2. 累积若干条后运行 `python scripts/sim/online_learn.py --fine-tune`：
     以当前模型自己的输出为蒸馏目标，只把失败点附近的质量 q 压到 0，
     不动其它区域。argmax 随即避开该位置（改抓同一条器械上的其它可行点），
     因此不需要奖励设计，也不会破坏已学会的抓取参数。
  3. 微调后的权重覆盖当前模型（原权重自动备份为 *.bak）。

用法：
  python scripts/sim/online_learn.py --list
  python scripts/sim/online_learn.py --fine-tune --epochs 8 --lr 2e-4
"""
import argparse
import glob
import os
import sys
import time

# --- 迁移后：确保项目根在 sys.path 内（直接运行 python scripts/xxx.py 时需要）
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import torch

from core import grasp_net as gn

torch.set_num_threads(1)

BUFFER_DIR = os.path.join(_ROOT, "data", "fail_buffer")
NEG_RADIUS = 9.0     # 网络像素：失败点周围压低的半径
NEG_WEIGHT = 60.0    # 失败点区域的损失权重


def record_failure(frame, tool_type, reason):
    """保存一条失败样本。frame = (depth_full, mask_full, u, v, yaw, width)。"""
    if frame is None:
        return count_samples()
    depth, mask, u, v, yaw, width = frame
    os.makedirs(BUFFER_DIR, exist_ok=True)
    crop = np.asarray(depth, np.float32)[gn.CROP_Y0:gn.CROP_Y0 + gn.NET_H,
                                         gn.CROP_X0:gn.CROP_X0 + gn.NET_W]
    mcrop = np.asarray(mask, bool)[gn.CROP_Y0:gn.CROP_Y0 + gn.NET_H,
                                   gn.CROP_X0:gn.CROP_X0 + gn.NET_W]
    un, vn = gn.to_net_pixel(float(u), float(v))
    name = f"{time.strftime('%Y%m%d_%H%M%S')}_{tool_type}_{reason}.npz"
    np.savez_compressed(os.path.join(BUFFER_DIR, name),
                        depth=crop.astype(np.float16), mask=mcrop,
                        uv=np.array([un, vn], np.float32),
                        yaw=np.float32(yaw), width=np.float32(width),
                        reason=str(reason))
    return count_samples()


def count_samples():
    return len(glob.glob(os.path.join(BUFFER_DIR, "*.npz")))


def _augment(x):
    """轻微光照无关的深度抖动，避免微调时过拟合单帧。"""
    return x + float(np.random.uniform(-0.003, 0.003))


def fine_tune(epochs=8, lr=2e-4, model_path=gn.MODEL_PATH, out_path=None, verbose=True):
    files = sorted(glob.glob(os.path.join(BUFFER_DIR, "*.npz")))
    if not files:
        raise SystemExit(f"{BUFFER_DIR} 里没有失败样本；先在 GUI 里抓取失败几次，或检查 ONLINE_LEARN 是否被关闭")
    out_path = out_path or model_path

    model = gn.load_model(model_path)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    samples = []
    for f in files:
        z = np.load(f)
        x = gn.normalize_depth(z["depth"].astype(np.float32))          # (1,H,W)
        uv = z["uv"].astype(np.float32)
        samples.append((torch.from_numpy(x), uv, str(z["reason"])))

    ys, xs = np.mgrid[0:gn.NET_H, 0:gn.NET_W]
    losses = []
    for ep in range(1, epochs + 1):
        tot = 0.0
        for x, uv, _ in samples:
            xin = torch.from_numpy(_augment(x.numpy()))
            with torch.no_grad():
                q0 = gn.split_output(model(xin[None]))[0][0, 0]          # 当前模型的 q（蒸馏目标）
            disk = (((xs - uv[0]) ** 2 + (ys - uv[1]) ** 2) <= NEG_RADIUS ** 2)
            tq = q0.clone()
            tq[disk] = 0.0                                                # 失败点：压低质量
            w = torch.ones_like(tq)
            w[disk] = NEG_WEIGHT
            opt.zero_grad()
            q = gn.split_output(model(xin[None]))[0][0, 0]
            loss = (w * (q - tq) ** 2).mean()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
        losses.append(tot / len(samples))
        if verbose:
            print(f"  微调 epoch {ep:2d}/{epochs} loss={losses[-1]:.6f}", flush=True)

    # 备份原权重后再覆盖
    if os.path.exists(out_path):
        bak = out_path + ".bak"
        try:
            os.replace(out_path, bak)
            if verbose:
                print(f"  原权重已备份: {bak}")
        except OSError:
            pass
    gn.save_model(model, out_path)
    if verbose:
        print(f"  微调完成（{len(samples)} 条失败样本，{epochs} 轮），权重已更新: {out_path}")
    return len(samples), losses[-1] if losses else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--fine-tune", action="store_true")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--model", default=gn.MODEL_PATH)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.list or not args.fine_tune:
        files = sorted(glob.glob(os.path.join(BUFFER_DIR, "*.npz")))
        print(f"失败样本目录: {BUFFER_DIR}")
        print(f"累计 {len(files)} 条")
        for f in files:
            z = np.load(f)
            print(f"  {os.path.basename(f)}  抓取点=({z['uv'][0]:.0f},{z['uv'][1]:.0f})"
                  f"  宽={float(z['width']) * 1000:.1f}mm")
        if not args.fine_tune:
            print("（运行 --fine-tune 做增量微调）")
            return
    fine_tune(args.epochs, args.lr, args.model, args.out)


if __name__ == "__main__":
    main()
