# -*- coding: utf-8 -*-
"""统一 observation → action 接口。

目的是让"规则原语"和"学习策略"走同一个入口，便于逐步替换：
    obs = Observation.from_backend(backend, gripper=..., lang_vec=...)
    action = policy.predict(obs)          # 单步
    chunk  = policy.predict_chunk(obs, H) # 动作块（ACT / Diffusion Policy 用）

约定：
  - 观测状态向量 = 关节角(6) + EE位置(3) + EE四元数(4) + 夹爪(1)
                   + 目标点(3) + 目标朝向(sin,cos=2) + 目标宽度(1) + 语言(8) = 28 维
  - 动作向量     = 关节增量(6) + 夹爪命令(1) = 7 维
  - 动作以"相对当前关节角的增量"表示，跨场景/初始位姿更稳
  - 目标点/朝向/宽度来自本次抓取参数，让策略能适配不同摆放与器械几何

本模块只依赖 numpy；torch 相关实现放在 core/imitation.py，惰性导入。
"""
import math
import os
from dataclasses import dataclass, field

import numpy as np

ARM_DIM = 6
LANG_DIM = 8          # 与 core.grasp_language.COND_DIM 一致
STATE_DIM = ARM_DIM + 3 + 4 + 1 + 3 + 2 + 1 + LANG_DIM   # 28
ACTION_DIM = ARM_DIM + 1                     # 7  关节空间动作 [dq(6), gripper]
TASK_ACTION_DIM = 5                          # 任务空间动作 [dpos(3), dyaw, gripper]

STATE_FEATURES = ("q(6)", "ee_pos(3)", "ee_quat(4)", "gripper(1)",
                  "target_pos(3)", "target_yaw(sin,cos)", "target_width(1)",
                  "lang(8)")
ACTION_FEATURES = ("dq(6)", "gripper(1)")
TASK_ACTION_FEATURES = ("dpos(3)", "dyaw(1)", "gripper(1)")


def _vec(x, n, name):
    v = np.asarray(x, dtype=np.float32).reshape(-1)
    if v.size != n:
        raise ValueError(f"{name} 维度应为 {n}，实际 {v.size}")
    return v


@dataclass
class Observation:
    """策略输入。视觉字段可选：低维策略只用状态 + 语言。"""

    q: np.ndarray
    ee_pos: np.ndarray
    ee_quat: np.ndarray                 # xyzw（PyBullet 约定）
    gripper: float = 0.0                # 上一条已执行的夹爪命令（无量纲）
    target_pos: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))
    target_yaw: float = 0.0             # 抓取朝向（弧度）
    target_width: float = 0.0           # 期望夹持宽度（米/无量纲，与 gp.width 一致）
    lang_vec: np.ndarray = field(default_factory=lambda: np.zeros(LANG_DIM, np.float32))
    prev_action: np.ndarray = field(default_factory=lambda: np.zeros(ACTION_DIM, np.float32))
    text: str = ""
    rgb: np.ndarray = None
    depth: np.ndarray = None

    def __post_init__(self):
        self.q = _vec(self.q, ARM_DIM, "q")
        self.ee_pos = _vec(self.ee_pos, 3, "ee_pos")
        self.ee_quat = _vec(self.ee_quat, 4, "ee_quat")
        self.target_pos = _vec(self.target_pos, 3, "target_pos")
        self.lang_vec = _vec(self.lang_vec, LANG_DIM, "lang_vec")
        self.prev_action = _vec(self.prev_action, ACTION_DIM, "prev_action")
        self.gripper = float(self.gripper)
        self.target_yaw = float(self.target_yaw)
        self.target_width = float(self.target_width)

    def to_vector(self):
        """状态向量（float32, STATE_DIM）。四元数统一到 w>=0 半球，消除符号跳变。"""
        quat = self.ee_quat.copy()
        if quat[3] < 0:
            quat = -quat
        return np.concatenate([
            self.q, self.ee_pos, quat,
            np.array([self.gripper], np.float32),
            self.target_pos,
            np.array([math.sin(self.target_yaw), math.cos(self.target_yaw),
                      self.target_width], np.float32),
            self.lang_vec,
        ]).astype(np.float32)

    @classmethod
    def from_backend(cls, backend, gripper=0.0, lang_vec=None, text="",
                     target_pos=None, target_yaw=0.0, target_width=0.0,
                     prev_action=None, rgb=None, depth=None):
        """从执行层后端取一帧观测。"""
        q = backend.joint_states()
        pos, quat = backend.ee_pose()
        return cls(q=q, ee_pos=pos, ee_quat=quat, gripper=gripper,
                   target_pos=(np.zeros(3, np.float32) if target_pos is None
                               else target_pos),
                   target_yaw=target_yaw, target_width=target_width,
                   lang_vec=(np.zeros(LANG_DIM, np.float32) if lang_vec is None
                             else lang_vec),
                   prev_action=(np.zeros(ACTION_DIM, np.float32) if prev_action is None
                                else prev_action),
                   text=text, rgb=rgb, depth=depth)

    def to_state_dict(self):
        return dict(q=self.q.tolist(), ee_pos=self.ee_pos.tolist(),
                    ee_quat=self.ee_quat.tolist(), gripper=self.gripper,
                    target_pos=self.target_pos.tolist(),
                    target_yaw=self.target_yaw, target_width=self.target_width,
                    text=self.text)


@dataclass
class Action:
    """策略输出。target_q 为绝对关节目标，gripper 为夹爪命令。"""

    target_q: np.ndarray
    gripper: float = 0.0
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.target_q = _vec(self.target_q, ARM_DIM, "target_q")
        self.gripper = float(self.gripper)

    def to_vector(self, q_now):
        """相对当前关节角的动作向量 [dq(6), gripper]。"""
        dq = self.target_q - _vec(q_now, ARM_DIM, "q_now")
        return np.concatenate([dq, [self.gripper]]).astype(np.float32)

    @classmethod
    def from_vector(cls, vec, q_now):
        v = _vec(vec, ACTION_DIM, "action")
        return cls(target_q=_vec(q_now, ARM_DIM, "q_now") + v[:ARM_DIM],
                   gripper=float(v[ARM_DIM]))


class ActionChunk:
    """长度为 T 的动作块，供 ACT / Diffusion Policy 等时序策略使用。"""

    def __init__(self, actions):
        self.actions = list(actions)
        if not self.actions:
            raise ValueError("ActionChunk 不能为空")

    def __len__(self):
        return len(self.actions)

    def __iter__(self):
        return iter(self.actions)

    def __getitem__(self, i):
        return self.actions[i]

    @property
    def first(self):
        return self.actions[0]

    @property
    def horizon(self):
        return len(self.actions)

    def to_array(self, q_now):
        return np.stack([a.to_vector(q_now) for a in self.actions])

    @classmethod
    def from_array(cls, arr, q_now):
        a = np.asarray(arr, np.float32).reshape(-1, ACTION_DIM)
        return cls([Action.from_vector(row, q_now) for row in a])

    @classmethod
    def from_actions(cls, actions):
        return cls(actions)


class Policy(object):
    """策略基类。学习策略实现 predict / predict_chunk 即可接入。"""

    name = "base"

    def available(self):
        return False

    def reset(self):
        """清空策略内部状态（时序策略的缓存）。默认无状态。"""

    def predict(self, obs):
        return self.predict_chunk(obs, 1).first

    def predict_chunk(self, obs, horizon=1):
        raise NotImplementedError


class RulePolicy(Policy):
    """把现有规则原语包装成策略接口。

    fn(obs) -> Action；用于对比学习策略，或在学习策略不可用时兜底。
    """

    name = "rule"

    def __init__(self, fn):
        if not callable(fn):
            raise TypeError("RulePolicy 需要可调用对象 fn(obs)->Action")
        self._fn = fn

    def available(self):
        return True

    def predict(self, obs):
        return self._fn(obs)

    def predict_chunk(self, obs, horizon=1):
        acts = [self._fn(obs) for _ in range(max(1, int(horizon)))]
        return ActionChunk.from_actions(acts)


def make_policy(kind=None, **kw):
    """按名字创建策略：当前支持 rule / bc（bc 依赖 core.imitation）。"""
    kind = (kind or os.environ.get("POLICY_SOURCE", "rule")).lower()
    if kind == "bc":
        from core import imitation
        return imitation.BCPolicy(**kw)
    fn = kw.get("fn")
    if fn is None:
        raise ValueError("POLICY_SOURCE=rule 需要显式传入 fn=callable")
    return RulePolicy(fn)
