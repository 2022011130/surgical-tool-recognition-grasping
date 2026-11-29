# -*- coding: utf-8 -*-
"""DAgger：用规则专家给 BC 访问过的状态重新标注，缓解闭环协变量偏移。

每轮：
  1) 对每个 (seed, tool) 跑规则专家（成功轨迹，缓存）+ 当前 BC 策略 rollout
     （失败也保存，DEMO_RECORD_ALL=1），得到「专家轨迹」和「BC 访问过的状态」。
  2) 对 BC 访问过的每一帧，在同 key 专家轨迹里按 EE 位置最近邻找对应帧，
     用专家在该帧起未来 action_stride 帧的任务空间动作 [dpos, dyaw, gripper]
     作为标签（与示教重采样保持同一动作尺度）。
  3) 聚合：原始示教 + 各 key 专家轨迹 + 重标注后的访问状态，重训任务空间 BC。
  4) 用新策略进入下一轮。

用法：
  python scripts/sim/dagger.py --policy data/policies/bc_task_s10.pt --rounds 2
  python scripts/sim/dagger.py --seeds 200,201 --tools scalpel,hemostat,forceps
"""
import argparse
import glob
import os
import subprocess
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core import imitation as im  # noqa: E402

_DEMO = os.path.join(_ROOT, "demo_grasp.py")


def _clean_env(extra):
    env = os.environ.copy()
    # 清掉可能从父 shell 泄漏的策略/录制变量，避免串扰
    for k in ("POLICY_SOURCE", "POLICY_PATH", "POLICY_ROLLOUT",
              "POLICY_ROLLOUT_STEPS", "POLICY_TASK_DPOS_MAX",
              "POLICY_TASK_STEPS_PER_ACTION", "POLICY_TASK_FIX_ORIENT",
              "DEMO_RECORD", "DEMO_RECORD_ALL", "DEMO_RECORD_DIR",
              "GRASP_SEED", "TARGET_TOOL", "GRASP_ALLOW_CONSTRAINT",
              "POLICY_DEBUG", "POLICY_GRIP_GATE"):
        env.pop(k, None)
    env.update(extra)
    return env


def _run(extra, timeout=600):
    try:
        cp = subprocess.run([sys.executable, _DEMO], cwd=_ROOT,
                            env=_clean_env(extra), capture_output=True,
                            text=True, timeout=timeout)
        return cp.stdout or ""
    except subprocess.TimeoutExpired:
        return "[timeout]"


def _key(seed, tool):
    return f"s{seed}_{tool}"


def collect_expert(seed, tool, expert_root, timeout=600):
    """规则专家轨迹（确定性，每个 key 只采一次并缓存）。"""
    key = _key(seed, tool)
    d = os.path.join(expert_root, key)
    os.makedirs(d, exist_ok=True)
    if glob.glob(os.path.join(d, "*.npz")):
        return  # 已缓存
    out = _run({
        "AUTO_GRASP": "1", "DEMO_DIRECT": "1",
        "DEMO_RECORD": "1", "DEMO_RECORD_DIR": d,
        "GRASP_SEED": str(seed), "TARGET_TOOL": tool,
        "GRASP_ALLOW_CONSTRAINT": "0",
    }, timeout=timeout)
    ok = "PURE_PHYSICAL" in out or "CONSTRAINT_RESCUE" in out
    print(f"  [dagger] expert {key}: {'OK' if ok else 'FAIL'}", flush=True)


def collect_visited(seed, tool, policy_path, visited_root, steps=3000, timeout=600):
    """当前 BC 策略 rollout 访问过的状态（失败也保存）。"""
    key = _key(seed, tool)
    d = os.path.join(visited_root, key)
    os.makedirs(d, exist_ok=True)
    for f in glob.glob(os.path.join(d, "*.npz")):
        os.remove(f)
    out = _run({
        "AUTO_GRASP": "1", "DEMO_DIRECT": "1",
        "DEMO_RECORD": "1", "DEMO_RECORD_ALL": "1", "DEMO_RECORD_DIR": d,
        "GRASP_SEED": str(seed), "TARGET_TOOL": tool,
        "GRASP_ALLOW_CONSTRAINT": "0",
        "POLICY_SOURCE": "bc", "POLICY_ROLLOUT": "1",
        "POLICY_PATH": policy_path,
        "POLICY_ROLLOUT_STEPS": str(steps),
        "POLICY_TASK_FIX_ORIENT": "1",
    }, timeout=timeout)
    n = len(glob.glob(os.path.join(d, "*.npz")))
    lifted = "策略验收] SUCCESS" in out
    print(f"  [dagger] visited {key}: saved={n} success={lifted}", flush=True)


def relabel_visited(visited_ep, expert_ep, stride=1):
    """访问状态 → 专家最近邻帧的任务空间动作标签（跨度 stride 帧）。"""
    stride = max(1, int(stride))
    ve = visited_ep.obs[:, 6:9]
    ee = expert_ep.obs[:, 6:9]
    eT = len(expert_ep)
    eyaw = np.array([im._quat_yaw(expert_ep.obs[t, 9:13]) for t in range(eT)],
                    np.float32)
    edpos = np.zeros((eT, 3), np.float32)
    edyaw = np.zeros(eT, np.float32)
    for t in range(eT):
        tn = min(t + stride, eT - 1)
        edpos[t] = ee[tn] - ee[t]
        edyaw[t] = im._wrap_angle(eyaw[tn] - eyaw[t])
    egrip = expert_ep.act[:, 6].astype(np.float32)
    d2 = ((ve[:, None, :] - ee[None, :, :]) ** 2).sum(-1)
    nn = d2.argmin(1)
    X = visited_ep.obs.astype(np.float32)
    Y = np.concatenate(
        [edpos[nn], edyaw[nn, None], egrip[nn, None]], axis=1).astype(np.float32)
    return X, Y


def build_aggregate(orig_demos, expert_root, visited_root, keys, stride=1):
    X, Y = im.build_task_dataset(im.list_episodes(orig_demos), skip_holds=True,
                                 stride=stride)
    parts_x, parts_y = [X], [Y]
    for seed, tool in keys:
        key = _key(seed, tool)
        ef = glob.glob(os.path.join(expert_root, key, "*.npz"))
        vf = glob.glob(os.path.join(visited_root, key, "*.npz"))
        if ef:
            Xe, Ye = im.build_task_dataset(ef, skip_holds=True, stride=stride)
            parts_x.append(Xe)
            parts_y.append(Ye)
            print(f"  [dagger] {key}: expert 样本 +{len(Xe)}", flush=True)
        if ef and vf:
            Xv, Yv = relabel_visited(im.load_episode(vf[0]),
                                     im.load_episode(ef[0]), stride=stride)
            parts_x.append(Xv)
            parts_y.append(Yv)
            print(f"  [dagger] {key}: 重标注访问样本 +{len(Xv)}", flush=True)
    return np.concatenate(parts_x, 0), np.concatenate(parts_y, 0)


def train_round(X, Y, out, epochs=200, noise=0.5, seed=0, action_stride=1):
    Xtr, Ytr, Xval, Yval = im.split_dataset(X, Y, val_ratio=0.1, seed=seed)
    pol = im.train_bc(Xtr, Ytr, horizon=1, hidden=256, epochs=epochs,
                      batch_size=512, seed=seed, action_space="task",
                      noise=noise, action_stride=action_stride)
    tr = im.evaluate(pol, Xtr, Ytr)
    val = im.evaluate(pol, Xval, Yval)
    path = pol.save(out)
    print(f"  [dagger] 训练完成 train MSE={tr:.6f} val MSE={val:.6f} → {path}",
          flush=True)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=os.path.join(_ROOT, "data", "policies",
                                                     "bc_task.pt"))
    ap.add_argument("--orig-demos", default=os.path.join(_ROOT, "data", "demos"))
    ap.add_argument("--expert-dir",
                    default=os.path.join(_ROOT, "data", "demos_dagger", "expert"))
    ap.add_argument("--visited-dir",
                    default=os.path.join(_ROOT, "data", "demos_dagger", "visited"))
    ap.add_argument("--out-dir",
                    default=os.path.join(_ROOT, "data", "policies"))
    ap.add_argument("--out-name", default="bc_task_dagger.pt")
    ap.add_argument("--seeds", default="200,201")
    ap.add_argument("--tools", default="scalpel,hemostat,forceps")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--timeout", type=int, default=600,
                    help="单个子进程（专家/策略 rollout）超时秒数；超时会丢失该幕录制数据")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--noise", type=float, default=0.5)
    ap.add_argument("--action-stride", type=int, default=10,
                    help="任务空间动作跨度（帧）：label=未来 N 帧 EE 位姿差分，"
                         "必须与训练/执行一致")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    tools = [t.strip() for t in args.tools.split(",") if t.strip()]
    keys = [(s, t) for s in seeds for t in tools]
    os.makedirs(args.expert_dir, exist_ok=True)
    os.makedirs(args.visited_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    policy = args.policy
    last = policy
    for r in range(args.rounds):
        print(f"\n===== DAgger round {r + 1}/{args.rounds}  policy={policy} =====",
              flush=True)
        for s, t in keys:
            collect_expert(s, t, args.expert_dir, timeout=args.timeout)
        for s, t in keys:
            collect_visited(s, t, policy, args.visited_dir, steps=args.steps,
                            timeout=args.timeout)
        X, Y = build_aggregate(args.orig_demos, args.expert_dir,
                               args.visited_dir, keys, stride=args.action_stride)
        print(f"  [dagger] 聚合样本 X={X.shape} Y={Y.shape}", flush=True)
        out = os.path.join(args.out_dir, f"bc_task_d{r + 1}.pt")
        policy = train_round(X, Y, out, epochs=args.epochs, noise=args.noise,
                             seed=args.seed + r,
                             action_stride=args.action_stride)
        last = policy

    # 最后一轮另存为目标名
    if last and os.path.abspath(last) != os.path.abspath(
            os.path.join(args.out_dir, args.out_name)):
        import shutil
        shutil.copyfile(last, os.path.join(args.out_dir, args.out_name))
        print(f"  [dagger] 最终策略 → {os.path.join(args.out_dir, args.out_name)}",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
