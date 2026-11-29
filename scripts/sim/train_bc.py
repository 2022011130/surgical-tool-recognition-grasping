# -*- coding: utf-8 -*-
"""行为克隆（BC）基线训练：data/demos/*.npz → data/policies/bc_policy.pt。

这是"让动作由模型生成"的最小闭环：
  1) collect_demos.py 用规则策略采成功抓取轨迹
  2) 本脚本学习 状态(22维) → 动作(关节增量6 + 夹爪1)
  3) 输出可直接被 core.imitation.BCPolicy / POLICY_PATH 加载

用法：
  python scripts/sim/train_bc.py
  python scripts/sim/train_bc.py --horizon 8 --epochs 300
  python scripts/sim/train_bc.py --data data/demos --out data/policies/bc_policy.pt
"""
import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core import imitation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(_ROOT, "data", "demos"))
    ap.add_argument("--out", default=os.path.join(_ROOT, "data", "policies", "bc_policy.pt"))
    ap.add_argument("--horizon", type=int, default=1, help="动作块长度（1=单步行为克隆）")
    ap.add_argument("--action-space", choices=("absolute", "relative", "task", "grasp"),
                    default="absolute",
                    help="动作标签：absolute=绝对关节目标；relative=关节增量；"
                         "task=任务空间 [dpos(3), dyaw, gripper]（推荐做闭环）；"
                         "grasp=混合方案：绝对 EE 位置(3) + 夹爪二分类（规则接近+策略抓取相位）")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--noise", type=float, default=0.0,
                    help="训练时对观测加高斯噪声的标准差（标准化空间）；"
                         "0.3~0.5 可显著缓解闭环漂移，0=关闭")
    ap.add_argument("--skip-hold", action="store_true",
                    help="跳过示教中的静止帧（关节不动且夹爪命令不变），"
                         "避免单步 BC 学成'到悬停点就停'")
    ap.add_argument("--action-stride", type=int, default=1,
                    help="任务空间动作跨度（帧）：label=未来 N 帧的 EE 位姿差分。"
                         "示教逐帧位移只有毫米级，N=8~12 可放大为厘米级，"
                         "避免闭环里策略学成'爬行'")
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    paths = imitation.list_episodes(args.data)
    if not paths:
        print(f"未找到演示数据：{args.data}\n先运行 python scripts/sim/collect_demos.py")
        return 2
    steps = sum(len(imitation.load_episode(p)) for p in paths)
    is_task = args.action_space == "task"
    is_grasp = args.action_space == "grasp"
    horizon = 1 if (is_task or is_grasp) else args.horizon
    print(f"演示 {len(paths)} 幕 / {steps} 步，horizon={horizon}  action_space={args.action_space}")

    if is_grasp:
        from core.config import CFG
        Xp, Yp, Xc, Yc, gmeta = imitation.build_grasp_dataset(
            paths, stride=args.action_stride,
            approach_height=CFG.APPROACH_HEIGHT)
        if len(Xp) == 0:
            print("抓取相位数据集为空（演示缺少闭合/抬升）")
            return 2
        Xtr, Ytr, Xval, Yval = imitation.split_dataset(
            Xp, Yp, val_ratio=args.val_ratio, seed=args.seed)
        Ctr, Gtr, Cval, Gval = imitation.split_dataset(
            Xc, Yc.reshape(-1, 1), val_ratio=args.val_ratio, seed=args.seed)
        print(f"抓取相位 {gmeta['episodes']} 幕  位置样本 {len(Xp)}  夹爪样本 {len(Xc)}  "
              f"(闭合占比 {gmeta['close_ratio']:.2f})  路点位移 p95={gmeta['pose_p95']*1000:.1f}mm")
        pol = imitation.train_grasp_bc(
            Xtr, Ytr, Ctr, Gtr.reshape(-1), hidden=args.hidden,
            epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
            seed=args.seed, noise=args.noise, action_stride=args.action_stride,
            meta=gmeta)
        val = imitation.evaluate_grasp(pol, Xval, Yval, Cval, Gval.reshape(-1))
        tr = imitation.evaluate_grasp(pol, Xtr, Ytr, Ctr, Gtr.reshape(-1))
        path = pol.save(args.out)
        print(f"\n训练完成：train={tr}  val={val}")
        print(f"权重已保存 → {path}")
        print(f"加载方式：$env:POLICY_PATH=\"{path}\"")
        return 0

    if is_task:
        # 任务空间只用单步动作；静止帧必须剔除，否则会学成"到悬停点就停"
        X, Y = imitation.build_task_dataset(
            paths, skip_holds=True, stride=args.action_stride)
    else:
        X, Y = imitation.build_dataset(
            paths, horizon=horizon, absolute=(args.action_space == "absolute"),
            skip_holds=args.skip_hold)
    if len(X) == 0:
        print("数据集为空（演示太短或 horizon 过大）")
        return 2
    Xtr, Ytr, Xval, Yval = imitation.split_dataset(
        X, Y, val_ratio=args.val_ratio, seed=args.seed)
    print(f"样本 {len(X)}  训练 {len(Xtr)}  验证 {len(Xval)}  输入 {X.shape[1]} 维  "
          f"输出 {Y.shape[1]} 维")

    pol = imitation.train_bc(
        Xtr, Ytr, horizon=horizon, hidden=args.hidden, epochs=args.epochs,
        lr=args.lr, batch_size=args.batch_size, seed=args.seed,
        action_space=args.action_space, noise=args.noise,
        action_stride=args.action_stride)
    val_mse = imitation.evaluate(pol, Xval, Yval)
    train_mse = imitation.evaluate(pol, Xtr, Ytr)
    path = pol.save(args.out)
    print(f"\n训练完成：train MSE={train_mse:.6f}  val MSE={val_mse:.6f}")
    print(f"权重已保存 → {path}")
    print(f"加载方式：$env:POLICY_PATH=\"{path}\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())
