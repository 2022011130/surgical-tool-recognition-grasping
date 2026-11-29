# -*- coding: utf-8 -*-
"""示教学习：演示数据录制 + 行为克隆（BC）基线。

数据格式（每幕一个 .npz，schema=1）：
    obs   float32 [T, 22]   状态向量（见 core/policy.py）
    act   float32 [T, 7]    [关节增量(6), 夹爪命令(1)]
    q     float32 [T, 6]    录制时的关节角（用于从增量还原绝对 target_q）
    meta  JSON 字符串        task / text / success / tag / schema / dims / 时间

用法（仿真，无需真机）：
    $env:DEMO_RECORD="1"; $env:AUTO_GRASP="1"; $env:GRASP_SEED="7"
    python demo_grasp.py                      # 每次抓取自动落一幕演示
    python scripts/sim/collect_demos.py       # 批量采多幕
    python scripts/sim/train_bc.py            # 训练 BC 策略并保存权重

ACT / Diffusion Policy 可直接复用本格式：把 act 换成动作块即可，
策略侧实现 core.policy.Policy.predict_chunk 就能接入。
"""
import glob
import json
import math
import os
import time

import numpy as np

from core import policy as policy_mod

SCHEMA_VERSION = 3   # v3: 状态加入目标抓取点 + 朝向(sin/cos) + 宽度，STATE_DIM 28
ACTION_DIM = policy_mod.ACTION_DIM
TASK_ACTION_DIM = policy_mod.TASK_ACTION_DIM
STATE_DIM = policy_mod.STATE_DIM
# 混合抓取相位策略：动作 = 绝对 EE 位置(3) + 夹爪二分类概率(1)
GRASP_POSE_DIM = 3
GRASP_OUT_DIM = GRASP_POSE_DIM + 1


def _quat_yaw(q):
    """xyzw 四元数 → 绕 z 轴的偏航角（弧度），与 PyBullet getEulerFromQuaternion()[2] 一致。"""
    x, y, z, w = (float(v) for v in np.asarray(q).reshape(-1)[:4])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap_angle(a):
    return (float(a) + math.pi) % (2.0 * math.pi) - math.pi


# ---------------------------------------------------------------------------
# 演示数据
# ---------------------------------------------------------------------------
class Episode(object):
    """一幕演示：T 个 (obs, act) 对 + 元信息。"""

    def __init__(self, obs, act, q, meta=None):
        self.obs = np.asarray(obs, np.float32).reshape(-1, STATE_DIM)
        self.act = np.asarray(act, np.float32).reshape(-1, ACTION_DIM)
        self.q = np.asarray(q, np.float32).reshape(-1, policy_mod.ARM_DIM)
        if not (len(self.obs) == len(self.act) == len(self.q)):
            raise ValueError("obs/act/q 长度不一致")
        self.meta = dict(meta or {})

    def __len__(self):
        return len(self.obs)

    def save(self, directory):
        os.makedirs(directory, exist_ok=True)
        meta = dict(self.meta)
        meta.update(schema=SCHEMA_VERSION, obs_dim=STATE_DIM, act_dim=ACTION_DIM,
                    length=len(self), created=time.strftime("%Y-%m-%d %H:%M:%S"))
        name = (f"ep_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}_"
                f"{len(self):04d}.npz")
        path = os.path.join(directory, name)
        np.savez_compressed(path, obs=self.obs, act=self.act, q=self.q,
                            meta=json.dumps(meta, ensure_ascii=False))
        self.meta = meta
        return path


def load_episode(path):
    """读取并校验一幕演示。"""
    with np.load(path, allow_pickle=False) as z:
        obs = np.asarray(z["obs"], np.float32)
        act = np.asarray(z["act"], np.float32)
        q = np.asarray(z["q"], np.float32)
        meta = json.loads(str(z["meta"])) if "meta" in z else {}
    schema = int(meta.get("schema", 0))
    if schema != SCHEMA_VERSION:
        raise ValueError(f"{path}: 不支持的 schema={schema}（期望 {SCHEMA_VERSION}）")
    if not (np.isfinite(obs).all() and np.isfinite(act).all() and np.isfinite(q).all()):
        raise ValueError(f"{path}: 含 NaN/Inf")
    ep = Episode(obs, act, q, meta)
    if len(ep) == 0:
        raise ValueError(f"{path}: 空演示")
    return ep


def list_episodes(directory):
    return sorted(glob.glob(os.path.join(directory, "*.npz")))


class EpisodeRecorder(object):
    """按执行步累积 (obs, action)。RecordingBackend 会自动调用 add()。"""

    def __init__(self, task="", text="", lang_vec=None, initial_grip=0.0):
        self.task = task
        self.text = text
        self.lang_vec = (np.zeros(policy_mod.LANG_DIM, np.float32)
                         if lang_vec is None else np.asarray(lang_vec, np.float32))
        self.last_grip = float(initial_grip)
        self._obs, self._act, self._q = [], [], []

    def __len__(self):
        return len(self._obs)

    def add(self, obs, target_q, gripper_cmd):
        target_q = np.asarray(target_q, np.float32).reshape(-1)
        if target_q.size != policy_mod.ARM_DIM:
            return
        dq = target_q - obs.q
        self._obs.append(obs.to_vector())
        self._act.append(np.concatenate([dq, [float(gripper_cmd)]]).astype(np.float32))
        self._q.append(obs.q.copy())
        self.last_grip = float(gripper_cmd)

    def finish(self, success=False, tag=""):
        meta = dict(task=self.task, text=self.text, success=bool(success),
                    tag=str(tag))
        return Episode(self._obs, self._act, self._q, meta)


class RecordingBackend(object):
    """执行层代理：每个动作下发前抓一帧观测并记录，其余调用原样透传。"""

    def __init__(self, backend, recorder, target_fn=None):
        object.__setattr__(self, "_backend", backend)
        object.__setattr__(self, "_recorder", recorder)
        object.__setattr__(self, "_target_fn", target_fn)

    def __getattr__(self, name):
        return getattr(self._backend, name)

    def __setattr__(self, name, value):
        if name in ("_backend", "_recorder", "_target_fn"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._backend, name, value)

    def _obs(self):
        rec = self._recorder
        target = None
        if self._target_fn is not None:
            try:
                target = self._target_fn()
            except Exception:
                target = None
        kw = {}
        if target is not None:
            t = list(np.asarray(target, dtype=float).reshape(-1))
            kw["target_pos"] = t[:3]
            if len(t) >= 5:
                kw["target_yaw"] = float(t[3])
                kw["target_width"] = float(t[4])
        return policy_mod.Observation.from_backend(
            self._backend, gripper=rec.last_grip, lang_vec=rec.lang_vec,
            text=rec.text, **kw)

    def _record(self, target_q, gripper_cmd):
        try:
            self._recorder.add(self._obs(), target_q, gripper_cmd)
        except Exception as exc:   # 录制失败不能打断抓取
            print(f"  [示教] 记录失败，跳过本帧: {exc}", flush=True)

    def snap_joints(self, target_joints, gripper_cmd):
        self._record(target_joints, gripper_cmd)
        return self._backend.snap_joints(target_joints, gripper_cmd)

    def move_joints(self, target_joints, gripper_cmd, interp_steps=80,
                    settle_steps=40):
        # 关键：不把整段插值记成一个大动作，而是用后端提供的 on_step 逐步采样，
        # 这样数据集才是真正的逐步轨迹，而不是"跳一下 + 长时间静止"。
        return self._backend.move_joints(
            target_joints, gripper_cmd, interp_steps=interp_steps,
            settle_steps=settle_steps,
            on_step=lambda cur, grip: self._record(cur, grip))

    def hold_step(self, target_joints, gripper_cmd, force=3000, max_velocity=1.0):
        self._record(target_joints, gripper_cmd)
        return self._backend.hold_step(target_joints, gripper_cmd,
                                       force=force, max_velocity=max_velocity)

    def set_gripper(self, gripper_cmd, reset=True):
        self._record(self._backend.joint_states(), gripper_cmd)
        return self._backend.set_gripper(gripper_cmd, reset=reset)


# ---------------------------------------------------------------------------
# 数据集
# ---------------------------------------------------------------------------
def build_dataset(paths, horizon=1, absolute=True, skip_holds=False):
    """把多幕演示拼成 (X, Y)。

    absolute=True 时 Y 每行是绝对关节目标 + 夹爪命令，便于动作块开环执行；
    absolute=False 时保持录制时的关节增量。
    skip_holds=True 时跳过"关节不动且夹爪命令不变"的静止帧：示教里这类帧占多数
    （缓停/闭合等待），会让单步 BC 学成"到最近的悬停点就停"，闭环无法继续推进。
    """
    horizon = max(1, int(horizon))
    xs, ys = [], []
    for path in paths:
        ep = load_episode(path)
        if absolute:
            seq = np.concatenate([ep.q + ep.act[:, :policy_mod.ARM_DIM],
                                  ep.act[:, policy_mod.ARM_DIM:]], axis=1)
        else:
            seq = ep.act
        T = len(ep)
        for t in range(T):
            a = ep.act[t]
            if skip_holds:
                still = float(np.abs(a[:policy_mod.ARM_DIM]).max()) < 1e-4
                same_grip = abs(float(a[policy_mod.ARM_DIM]) - float(ep.obs[t][13])) < 1e-4
                if still and same_grip:
                    continue
            rows = [seq[min(t + k, T - 1)] for k in range(horizon)]
            x = ep.obs[t].copy()
            # 策略输入 = 状态向量 + 上一步动作（给无记忆 MLP 一点时序信息）
            prev = ep.act[t - 1] if t > 0 else np.zeros(ACTION_DIM, np.float32)
            xs.append(np.concatenate([x, prev]))
            ys.append(np.concatenate(rows))
    if not xs:
        return (np.zeros((0, STATE_DIM + ACTION_DIM), np.float32),
                np.zeros((0, horizon * ACTION_DIM), np.float32))
    return np.asarray(xs, np.float32), np.asarray(ys, np.float32)


def build_task_dataset(paths, skip_holds=True, stride=1):
    """任务空间动作数据集：Y = [dpos(3), dyaw, gripper]，X 为 28 维状态向量。

    dpos/dyaw 由相邻帧的 EE 位姿差分得到（标签是"下一步末端该怎么动"），
    与关节无关 → 消除关节空间里"同一状态在不同阶段对应不同动作"的相位歧义：
    策略只要根据 (ee_pos, target_pos, gripper) 决定朝哪动即可。
    skip_holds 默认开启：示教静止帧（缓停/等待）会让单步 BC 学成"停在最近悬停点"。
    stride>1 时用未来 stride 帧的位姿差分作为标签，把示教里毫米级的逐帧位移
    放大到厘米级；否则策略在闭环里只会以极慢速度"爬行"（实测 0.4mm/步）。
    """
    stride = max(1, int(stride))
    xs, ys = [], []
    for path in paths:
        ep = load_episode(path)
        obs = ep.obs
        act = ep.act
        T = len(ep)
        if T <= stride:
            continue
        ee = obs[:, 6:9]
        yaw = np.array([_quat_yaw(obs[t, 9:13]) for t in range(T)], np.float32)
        # stride>1 时按步长重采样，避免大量重叠窗口把"静止/蠕动"样本重复放大
        step = stride if stride > 1 else 1
        for t in range(0, T - stride, step):
            tn = t + stride
            dpos = ee[tn] - ee[t]
            dyaw = _wrap_angle(yaw[tn] - yaw[t])
            grip = float(act[t, policy_mod.ARM_DIM])
            if skip_holds:
                if stride == 1:
                    still = float(np.abs(act[t, :policy_mod.ARM_DIM]).max()) < 1e-4
                else:
                    # 平均每帧位移 <0.2mm 视为静止窗口（保留慢速精调的样本）
                    still = (float(np.linalg.norm(dpos)) < 2e-4 * stride
                             and abs(float(dyaw)) < 1e-3)
                same_grip = abs(grip - float(obs[t, 13])) < 1e-4
                if still and same_grip:
                    continue
            xs.append(obs[t].copy())
            ys.append(np.concatenate(
                [dpos, [dyaw], [grip]]).astype(np.float32))
    if not xs:
        return (np.zeros((0, STATE_DIM), np.float32),
                np.zeros((0, TASK_ACTION_DIM), np.float32))
    X = np.asarray(xs, np.float32)
    # 任务空间动作是笛卡尔增量，与关节配置无关；IK 在同一 EE 位姿下存在冗余解，
    # q 无法在闭环里复现（实测 0.08rad 差异会让策略外推到米级动作），置零屏蔽。
    X[:, :policy_mod.ARM_DIM] = 0.0
    return X, np.asarray(ys, np.float32)


def _grasp_state(obs_t):
    """抓取相位策略的状态：q 与朝向相关维度清零。

    抓取相位只有"往下走/往上抬"的竖直运动，末端姿态由规则接近固定；但示教里
    ee_quat / target_yaw 与器械摆放强相关。保留它们会让 MLP 学到"某个摆放角度
    才下降"的伪相关，换一个 yaw 就停在抓取点上方（实测镊子 seed201 卡在 +27mm）。
    """
    x = obs_t.copy()
    x[:policy_mod.ARM_DIM] = 0.0
    x[9:13] = 0.0      # ee_quat
    x[17:19] = 0.0     # target_yaw(sin,cos)
    return x


def _grasp_phase_bounds(obs, act, approach_height):
    """从一幕示教里切出"抓取相位"，返回 (start, close_idx, preshape)。

    示教结构固定：开夹爪趋近到 APPROACH_HEIGHT 正上方 → 预张开 → 下降到抓取点
    → 闭合（夹爪命令逐帧下降）→ 抬升。规则负责前两段，策略只学下降/闭合/抬升：
      * start      —— 下降开始（approach_height 以下 8mm）前 5 帧，覆盖"从接近位起步"的状态
      * close_idx  —— 预张开值开始下降的第一帧（= 该闭合的时刻）
      * preshape   —— 下降期间的开度命令（闭合的负类基准）
    没有闭合或没有下降的幕（失败/异常示教）返回 None。
    """
    ee = obs[:, 6:9]
    g = act[:, policy_mod.ARM_DIM]
    T = len(obs)
    # 预张开：首个明显低于初始全开的帧（相对值，避免依赖具体夹爪型号的毫米数）
    drop = None
    for t in range(T):
        if g[t] < g[0] - 1e-3:
            drop = t
            break
    if drop is None:
        return None
    preshape = float(g[drop])
    close = None
    for t in range(drop + 1, T):
        if g[t] < preshape - 1e-4:
            close = t
            break
    if close is None:
        return None
    start = None
    for t in range(drop, T):
        if ee[t, 2] < approach_height - 0.008:
            start = t
            break
    if start is None or start >= close:
        return None
    return max(drop, start - 5), close, preshape


def build_grasp_dataset(paths, stride=10, approach_height=0.55,
                        close_extra_frames=90, close_step=5):
    """混合方案数据集：绝对抓取相位路点 + 夹爪二分类。

    返回 (Xp, Yp, Xc, Yc, meta)：
      * Xp [N, STATE_DIM] —— 下降/抬升阶段的运动状态（q 置零，同任务空间策略）
      * Yp [N, 3]         —— 未来 stride 帧的绝对 EE 路点（相对目标抓取点的偏移，
                             推理时加回 target_pos 即为世界坐标）
      * Xc [M, STATE_DIM] —— 闭合决策状态：下降段（负）到闭合后 90 帧（正）
      * Yc [M]            —— 1=应闭合
    绝对位置标签消除了增量策略的漂移累积：同一状态永远对应同一个世界路点；
    夹爪单独二分类，避免"把开度当回归目标"学成提前/延后闭合。
    """
    stride = max(1, int(stride))
    Xp, Yp, Xc, Yc = [], [], [], []
    dists = []
    n_ep = 0
    for path in paths:
        ep = load_episode(path)
        obs, act = ep.obs, ep.act
        T = len(ep)
        bounds = _grasp_phase_bounds(obs, act, approach_height)
        if bounds is None:
            continue
        start, close_idx, _preshape = bounds
        n_ep += 1
        ee = obs[:, 6:9]
        tgt = obs[:, 14:17]
        # 绝对路点：跳过静止窗口（闭合/保持段，占了示教一半以上帧），
        # 但保留闭合起点后 60 帧的静止样本：给下降终点一个"停住"的锚点。
        # 闭合后（已夹紧、夹爪=最终开度）的静止帧必须排除，否则
        # "闭合保持"与"抬升起步"状态完全相同、标签却一个不动一个向上，
        # 模型会二选一，部分器械上直接学成"闭合后原地不动"。
        for t in range(start, T - stride, stride):
            dpos = ee[t + stride] - ee[t]
            if float(np.linalg.norm(dpos)) < 2e-4 * stride:
                if t > close_idx + 60:
                    continue
            x = _grasp_state(obs[t])
            Xp.append(x)
            # 标签用"绝对路点相对目标抓取点的偏移"：目标点是本次抓取的固定锚点
            # （不是会漂移的当前 EE），重建后仍是绝对世界坐标路点，但网络只需
            # 学一个窄区间映射，避免绝对坐标跨场景插值时产生几十毫米偏差。
            Yp.append((ee[t + stride] - tgt[t]).astype(np.float32))
            dists.append(float(np.linalg.norm(dpos)))
        # 二分类：下降段为负，闭合起点以后（含闭合/抬升前期）为正
        end = min(T, close_idx + max(0, int(close_extra_frames)))
        for t in range(start, end, max(1, int(close_step))):
            x = _grasp_state(obs[t])
            Xc.append(x)
            Yc.append(1.0 if t >= close_idx else 0.0)
    if not Xp:
        return (np.zeros((0, STATE_DIM), np.float32),
                np.zeros((0, GRASP_POSE_DIM), np.float32),
                np.zeros((0, STATE_DIM), np.float32),
                np.zeros((0,), np.float32), {})
    meta = dict(action_stride=stride, episodes=int(n_ep),
                pose_p95=float(np.percentile(dists, 95)) if dists else 0.0,
                n_pose=len(Xp), n_cls=len(Xc),
                close_ratio=float(np.mean(Yc)) if len(Yc) else 0.0,
                approach_height=float(approach_height))
    return (np.asarray(Xp, np.float32), np.asarray(Yp, np.float32),
            np.asarray(Xc, np.float32), np.asarray(Yc, np.float32), meta)


def split_dataset(X, Y, val_ratio=0.1, seed=0):
    """随机划分训练/验证集。"""
    n = len(X)
    if n == 0:
        return (X, Y, X, Y)
    idx = np.random.RandomState(seed).permutation(n)
    n_val = int(round(n * val_ratio))
    val, train = idx[:n_val], idx[n_val:]
    if len(train) == 0:
        train, val = idx, idx[:0]
    return X[train], Y[train], X[val], Y[val]


# ---------------------------------------------------------------------------
# 行为克隆策略
# ---------------------------------------------------------------------------
def _build_mlp(in_dim, out_dim, hidden):
    import torch.nn as nn
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(inplace=True),
        nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
        nn.Linear(hidden, out_dim),
    )


class BCPolicy(policy_mod.Policy):
    """行为克隆策略：state(22) -> 动作块 H×7。

    默认 H=1（单步）；H>1 时为开环动作块，供 ACT/DP 风格的实验使用。
    """

    name = "bc"

    def __init__(self, path=None):
        self.path = path or os.environ.get("POLICY_PATH") or ""
        self._model = None
        self._cls_model = None
        self._meta = None

    # ---- 生命周期 ----
    def available(self):
        if not self.path or not os.path.exists(self.path):
            return False
        try:
            import torch  # noqa: F401
        except Exception:
            return False
        return True

    def reset(self):
        pass

    def _ensure(self):
        if self._model is not None:
            return True
        if not self.available():
            return False
        import torch
        ckpt = torch.load(self.path, map_location="cpu")
        meta = ckpt["meta"]
        if str(meta.get("action_space", "")) == "grasp":
            # 混合方案：位置回归头 + 夹爪二分类头，各自独立权重
            model = _build_mlp(ckpt["in_dim"], GRASP_POSE_DIM, ckpt["hidden"])
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self._model = model
            self._cls_model = None
            if ckpt.get("cls_state_dict") is not None:
                cls = _build_mlp(ckpt["in_dim"], 1, ckpt["hidden"])
                cls.load_state_dict(ckpt["cls_state_dict"])
                cls.eval()
                self._cls_model = cls
            self._meta = meta
            return True
        model = _build_mlp(ckpt["in_dim"], ckpt["out_dim"], ckpt["hidden"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        self._model = model
        self._meta = meta
        return True

    def _stats(self):
        m = self._meta
        return (np.asarray(m["x_mean"], np.float32), np.asarray(m["x_std"], np.float32),
                np.asarray(m["y_mean"], np.float32), np.asarray(m["y_std"], np.float32))

    def _input_vector(self, obs):
        in_dim = int(self._meta.get("in_dim", STATE_DIM + ACTION_DIM))
        x = obs.to_vector()
        if x.size < in_dim:
            x = np.concatenate([x, obs.prev_action[: in_dim - x.size]])
        if self._meta.get("zero_q"):
            # 与 build_task_dataset / build_grasp_dataset 一致：
            # 任务空间与抓取相位策略都不依赖关节配置（IK 冗余解不可复现）
            x = x.copy()
            x[:policy_mod.ARM_DIM] = 0.0
        if self._meta.get("zero_grasp_extra"):
            # 抓取相位：朝向/摆放角与竖直下降无关，清零避免伪相关
            x = x.copy()
            x[9:13] = 0.0
            x[17:19] = 0.0
        return x

    def _predict_array(self, obs):
        if not self._ensure():
            raise RuntimeError(f"BC 策略不可用（权重缺失或 torch 未安装）: {self.path!r}")
        import torch
        x_mean, x_std = self._stats()[:2]
        x = self._input_vector(obs)
        xn = (x - x_mean) / x_std
        with torch.no_grad():
            if self.action_space == "grasp":
                pose = self._model(torch.from_numpy(xn[None])).numpy()[0]
                pose = (pose * np.asarray(self._meta["y_std"], np.float32)
                        + np.asarray(self._meta["y_mean"], np.float32))
                if self._cls_model is not None:
                    logit = self._cls_model(torch.from_numpy(xn[None])).numpy()[0, 0]
                    prob = 1.0 / (1.0 + math.exp(-float(logit)))
                else:
                    prob = 0.0
                return np.concatenate([pose, [prob]]).reshape(1, -1)
            y = self._model(torch.from_numpy(xn[None])).numpy()[0]
        out_row = int(self._meta.get("out_row", ACTION_DIM))
        y_mean, y_std = self._stats()[2:]
        return (y * y_std + y_mean).reshape(-1, out_row)

    # ---- 推理 ----
    @property
    def action_space(self):
        if not self._ensure():
            return "absolute"
        return str(self._meta.get("action_space", "absolute"))

    @property
    def horizon(self):
        if not self._ensure():
            return 1
        return int(self._meta.get("horizon", 1))

    @property
    def action_stride(self):
        """任务空间动作覆盖的帧数（训练时记录）；未知返回 None。"""
        if not self._ensure():
            return None
        v = int(self._meta.get("action_stride", 0) or 0)
        return v or None

    @property
    def task_dpos_scale(self):
        """训练集 dpos 的 95 分位（米），用于 rollout 自动设置单步位移上限。"""
        if not self._ensure():
            return 0.0
        return float(self._meta.get("task_dpos_p95", 0.0) or 0.0)

    @property
    def pose_p95(self):
        """抓取相位策略：绝对路点相对当前 EE 位移的 95 分位（米）。"""
        if not self._ensure():
            return 0.0
        return float(self._meta.get("pose_p95", 0.0) or 0.0)

    def predict_grasp(self, obs):
        """混合方案单步：返回 (绝对 EE 位置(3), 夹爪闭合概率)。"""
        if not self._ensure():
            raise RuntimeError(f"BC 策略不可用（权重缺失或 torch 未安装）: {self.path!r}")
        arr = self._predict_array(obs)[0]
        pose = np.asarray(arr[:GRASP_POSE_DIM], np.float32)
        if self._meta.get("pose_frame", "target") == "target":
            # 训练标签 = 路点 - 目标抓取点；加回固定锚点即为绝对世界路点
            pose = pose + np.asarray(obs.target_pos, np.float32)
        return pose, float(arr[GRASP_POSE_DIM])

    def predict_chunk(self, obs, horizon=None):
        arr = self._predict_array(obs)
        if horizon is not None:
            horizon = max(1, int(horizon))
            if horizon != arr.shape[0]:
                arr = arr[:horizon] if horizon <= arr.shape[0] else \
                    np.concatenate([arr, np.repeat(arr[-1:], horizon - arr.shape[0], 0)])
        if self.action_space == "grasp":
            # 位置进 info，夹爪概率进 info；target_q 留空由 rollout 经 IK 生成
            _tp = np.asarray(obs.target_pos, np.float32)
            _rel = self._meta.get("pose_frame", "target") == "target"
            acts = [policy_mod.Action(
                target_q=obs.q.copy(), gripper=0.0,
                info={"grasp_pos": (np.asarray(row[:GRASP_POSE_DIM], np.float32) + _tp
                                    if _rel else np.asarray(row[:GRASP_POSE_DIM], np.float32)),
                      "close_prob": float(row[GRASP_POSE_DIM])}) for row in arr]
            return policy_mod.ActionChunk.from_actions(acts)
        if self.action_space == "task":
            # target_q 留空（= 当前关节），任务空间增量放在 info["task"]，
            # 由 rollout 经 IK 转成关节目标。
            acts = [policy_mod.Action(
                target_q=obs.q.copy(), gripper=float(row[4]),
                info={"task": np.asarray(row[:4], np.float32)}) for row in arr]
            return policy_mod.ActionChunk.from_actions(acts)
        if self._meta.get("action_space", "absolute") == "relative":
            return policy_mod.ActionChunk.from_array(arr, obs.q)
        acts = [policy_mod.Action(target_q=row[:policy_mod.ARM_DIM],
                                  gripper=float(row[policy_mod.ARM_DIM]))
                for row in arr]
        return policy_mod.ActionChunk.from_actions(acts)

    def predict(self, obs):
        return self.predict_chunk(obs, 1).first

    # ---- 训练/保存 ----
    def save(self, path=None):
        if self._model is None or self._meta is None:
            raise RuntimeError("没有可保存的 BC 模型")
        import torch
        path = path or self.path
        if not path:
            raise ValueError("save() 需要路径或 POLICY_PATH")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        ckpt = {
            "state_dict": self._model.state_dict(),
            "in_dim": self._meta["in_dim"],
            "out_dim": self._meta["out_dim"],
            "hidden": self._meta["hidden"],
            "meta": self._meta,
        }
        if self._cls_model is not None:
            ckpt["cls_state_dict"] = self._cls_model.state_dict()
        else:
            ckpt["cls_state_dict"] = None
        torch.save(ckpt, path)
        self.path = path
        return path


def train_bc(X, Y, horizon=1, hidden=256, epochs=200, lr=1e-3,
             batch_size=256, seed=0, verbose=True, action_space="absolute",
             noise=0.0, action_stride=1):
    """在 (X, Y) 上训练一个 BC 策略，返回未保存的 BCPolicy。

    noise>0 时对标准化后的观测加高斯噪声（模拟闭环执行时的状态漂移），
    让策略学会从"略微偏离示范轨迹"的状态里修正回来，显著缓解
    单步 BC 在闭环迭代中的协变量偏移/发散。
    """
    import torch
    import torch.nn as nn

    X = np.asarray(X, np.float32)
    Y = np.asarray(Y, np.float32)
    if len(X) == 0:
        raise ValueError("训练集为空：先运行 collect_demos.py 采集演示")
    out_dim = Y.shape[1]
    is_task = str(action_space).lower() == "task"
    out_row = TASK_ACTION_DIM if is_task else ACTION_DIM
    if out_dim % out_row != 0:
        raise ValueError(f"动作维度 {out_dim} 不是 {out_row}（{action_space}）的整数倍")
    horizon = out_dim // out_row
    if is_task:
        horizon = 1   # 任务空间只用单步预测，动作块无意义
        out_dim = TASK_ACTION_DIM
    in_dim = X.shape[1]

    x_mean = X.mean(0)
    x_std = np.maximum(X.std(0), 1e-6)
    y_mean = Y.mean(0)
    y_std = np.maximum(Y.std(0), 1e-6)

    Xn = torch.from_numpy((X - x_mean) / x_std)
    Yn = torch.from_numpy((Y - y_mean) / y_std)
    torch.manual_seed(int(seed))
    model = _build_mlp(in_dim, out_dim, int(hidden))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    n = len(Xn)
    bs = max(1, min(int(batch_size), n))
    g = torch.Generator().manual_seed(int(seed))
    last = 0.0
    for epoch in range(int(epochs)):
        perm = torch.randperm(n, generator=g)
        total = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb = Xn[idx]
            if noise > 0:
                xb = xb + torch.randn_like(xb) * float(noise)
            opt.zero_grad()
            loss = loss_fn(model(xb), Yn[idx])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        last = total / n
        if verbose and (epoch + 1) % max(1, epochs // 10) == 0:
            print(f"    epoch {epoch + 1}/{epochs}  MSE={last:.6f}", flush=True)
    model.eval()

    pol = BCPolicy()
    pol._model = model
    dpos_p95 = (float(np.percentile(np.linalg.norm(Y[:, :3], axis=1), 95))
                if is_task else 0.0)
    pol._meta = dict(
        schema=SCHEMA_VERSION, in_dim=int(in_dim), out_dim=int(out_dim),
        hidden=int(hidden), horizon=int(horizon), epochs=int(epochs),
        lr=float(lr), seed=int(seed), train_mse=float(last),
        x_mean=x_mean.tolist(), x_std=x_std.tolist(),
        y_mean=y_mean.tolist(), y_std=y_std.tolist(),
        state_dim=int(STATE_DIM), action_dim=int(ACTION_DIM),
        state_features=list(policy_mod.STATE_FEATURES),
        action_features=(list(policy_mod.TASK_ACTION_FEATURES) if is_task
                         else list(policy_mod.ACTION_FEATURES)),
        action_space=str(action_space), out_row=int(out_row), noise=float(noise),
        action_stride=(max(1, int(action_stride)) if is_task else 1),
        task_dpos_p95=dpos_p95, zero_q=bool(is_task),
    )
    return pol


def evaluate(pol, X, Y):
    """返回标准化动作空间的 MSE（越小越好）。"""
    if len(X) == 0:
        return float("nan")
    import torch
    if not pol._ensure():
        raise RuntimeError("BC 策略不可用")
    x_mean, x_std, y_mean, y_std = pol._stats()
    Xn = torch.from_numpy((np.asarray(X, np.float32) - x_mean) / x_std)
    Yn = (np.asarray(Y, np.float32) - y_mean) / y_std
    with torch.no_grad():
        pred = pol._model(Xn).numpy()
    return float(np.mean((pred - Yn) ** 2))


def train_grasp_bc(Xp, Yp, Xc, Yc, hidden=256, epochs=200, lr=1e-3,
                   batch_size=256, seed=0, noise=0.0, action_stride=10,
                   verbose=True, meta=None):
    """训练混合抓取相位策略：绝对位置回归 + 夹爪二分类（返回未保存的 BCPolicy）。

    位置头用 MSE；夹爪头用 BCEWithLogits，并自动按正负样本数配平
    （闭合后/抬升段的正样本远多于下降段负样本，不配平会学成"一直闭合"）。
    noise>0 时对观测加高斯噪声，缓解闭环协变量偏移。
    """
    import torch
    import torch.nn as nn

    Xp = np.asarray(Xp, np.float32)
    Yp = np.asarray(Yp, np.float32)
    if len(Xp) == 0:
        raise ValueError("抓取相位数据集为空：先采集含闭合/抬升的示教")
    in_dim = Xp.shape[1]
    x_mean = Xp.mean(0)
    x_std = np.maximum(Xp.std(0), 1e-6)
    y_mean = Yp.mean(0)
    y_std = np.maximum(Yp.std(0), 1e-6)

    def _epochs(model, opt, xb_all, yb_all, loss_fn, n_ep, tag):
        n = len(xb_all)
        bs = max(1, min(int(batch_size), n))
        g = torch.Generator().manual_seed(int(seed))
        last = 0.0
        for epoch in range(int(n_ep)):
            perm = torch.randperm(n, generator=g)
            total = 0.0
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                xb = xb_all[idx]
                if noise > 0:
                    xb = xb + torch.randn_like(xb) * float(noise)
                opt.zero_grad()
                loss = loss_fn(model(xb), yb_all[idx])
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(idx)
            last = total / n
            if verbose and (epoch + 1) % max(1, n_ep // 10) == 0:
                print(f"    [{tag}] epoch {epoch + 1}/{n_ep}  loss={last:.6f}",
                      flush=True)
        return last

    torch.manual_seed(int(seed))
    Xn = torch.from_numpy((Xp - x_mean) / x_std)
    Yn = torch.from_numpy((Yp - y_mean) / y_std)
    pose_model = _build_mlp(in_dim, GRASP_POSE_DIM, int(hidden))
    pose_opt = torch.optim.Adam(pose_model.parameters(), lr=lr)
    pose_mse = _epochs(pose_model, pose_opt, Xn, Yn, nn.MSELoss(), epochs, "pose")
    pose_model.eval()

    cls_model = None
    cls_bce = float("nan")
    cls_acc = float("nan")
    pos_weight = 1.0
    if len(Xc):
        Xc = np.asarray(Xc, np.float32)
        Yc = np.asarray(Yc, np.float32).reshape(-1)
        Xcn = torch.from_numpy((Xc - x_mean) / x_std)
        Ycn = torch.from_numpy(Yc)
        n_pos = float(Yc.sum())
        n_neg = float(len(Yc) - n_pos)
        pos_weight = float(min(1.0, max(0.02, n_neg / max(1.0, n_pos))))
        torch.manual_seed(int(seed) + 1)
        cls_model = _build_mlp(in_dim, 1, int(hidden))
        cls_opt = torch.optim.Adam(cls_model.parameters(), lr=lr)
        bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
        cls_bce = _epochs(cls_model, cls_opt, Xcn, Ycn.reshape(-1, 1), bce,
                          epochs, "grip")
        cls_model.eval()
        with torch.no_grad():
            prob = torch.sigmoid(cls_model(Xcn)).numpy().reshape(-1)
        cls_acc = float(np.mean((prob >= 0.5) == (Yc >= 0.5)))

    pol = BCPolicy()
    pol._model = pose_model
    pol._cls_model = cls_model
    base = dict(meta or {})
    base.update(
        schema=SCHEMA_VERSION, in_dim=int(in_dim), out_dim=int(GRASP_POSE_DIM),
        hidden=int(hidden), horizon=1, epochs=int(epochs), lr=float(lr),
        seed=int(seed), train_mse=float(pose_mse),
        x_mean=x_mean.tolist(), x_std=x_std.tolist(),
        y_mean=y_mean.tolist(), y_std=y_std.tolist(),
        state_dim=int(STATE_DIM), action_dim=int(ACTION_DIM),
        state_features=list(policy_mod.STATE_FEATURES),
        action_features=["ee_pos(3)", "close_prob(1)"],
        action_space="grasp", out_row=int(GRASP_OUT_DIM), noise=float(noise),
        action_stride=max(1, int(action_stride)), zero_q=True,
        zero_grasp_extra=True,
        pose_frame="target",
        close_pos_weight=pos_weight, cls_bce=float(cls_bce),
        cls_acc=float(cls_acc),
    )
    pol._meta = base
    return pol


def evaluate_grasp(pol, Xp, Yp, Xc=None, Yc=None):
    """返回 (位置 MSE（米²）, 夹爪准确率)。"""
    if not pol._ensure():
        raise RuntimeError("BC 策略不可用")
    import torch
    x_mean, x_std = pol._stats()[:2]
    out = {}
    if len(Xp):
        Xn = torch.from_numpy((np.asarray(Xp, np.float32) - x_mean) / x_std)
        with torch.no_grad():
            pred = (pol._model(Xn).numpy() * np.asarray(pol._meta["y_std"], np.float32)
                    + np.asarray(pol._meta["y_mean"], np.float32))
        out["pose_mse_m2"] = float(np.mean((pred - np.asarray(Yp, np.float32)) ** 2))
    if Xc is not None and len(Xc) and pol._cls_model is not None:
        Xn = torch.from_numpy((np.asarray(Xc, np.float32) - x_mean) / x_std)
        with torch.no_grad():
            prob = torch.sigmoid(pol._cls_model(Xn)).numpy().reshape(-1)
        out["cls_acc"] = float(np.mean((prob >= 0.5) == (np.asarray(Yc) >= 0.5)))
    return out
