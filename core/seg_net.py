# -*- coding: utf-8 -*-
"""器械语义分割网络（RGB-D -> 逐像素类别）

类别：0=背景 1=手术刀 2=止血钳 3=镊子

为什么用网络代替颜色分割：
  颜色分割依赖"器械带色标"这一前提，真实器械是统一的金属色。
  这里训练时把器械/托架/手术单/台面的颜色全部随机化，
  网络只能靠形状与深度（高度、宽度、轮廓）区分，不再依赖颜色。

输入：4 通道（R,G,B 归一化 + 深度归一化），256x256 原图工作区裁剪
输出：4 类逐像素 logits（训练）/ 类别图（推理）
"""
import os
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core import grasp_net as gn
from core import perception
from core import tool_registry

# ---------------- 注册表驱动（P0 改造） ----------------
# 类别数/名称不再硬编码；一切以 config/tools.json 为准。
# 默认 3 类启用 → N_CLASS=4 (背景+3)；新增器械只需改注册表。
_REG = tool_registry.REGISTRY
CLASS_NAMES = _REG.class_names(enabled_only=True)   # ("背景", "手术刀", ...)
CLASS_KEYS = _REG.class_keys(enabled_only=True)     # ("background", "scalpel", ...)
N_CLASS = _REG.n_class(enabled_only=True)            # 1 + 启用器械数
CROP_X0, CROP_Y0 = gn.CROP_X0, gn.CROP_Y0
NET_W, NET_H = gn.NET_W, gn.NET_H
# 默认权重随 TOOL_MODEL 走：B 档器械用 seg_net_b.pt，A 档（旧回退）用 seg_net.pt。
# 两套权重互不通用（实测跨档前景 IoU 只有 0.12~0.27），换档时必须同步换权重。
_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "data", "seg_net")
_DEFAULT_WEIGHT = "seg_net_b.pt" if os.environ.get("TOOL_MODEL", "b").lower() == "b" else "seg_net.pt"
MODEL_PATH = os.environ.get("SEG_MODEL_PATH", os.path.join(_MODEL_DIR, _DEFAULT_WEIGHT))
# 金属域权重：在"器械统一银色"的金属域上训练，作为 ensemble 的第二路
# （单独使用时配色域会崩 scalpel，因此只参与 infer_ensemble 加权融合）
METAL_WEIGHT = os.environ.get("SEG_MODEL_PATH_METAL",
                              os.path.join(_MODEL_DIR, "seg_net_b_metal.pt"))

# 模型缓存：避免每次 detect_tools 都重新加载权重
_MODEL_CACHE = {}


def _width_from_state(sd):
    """从 state_dict 推断网络宽度（e1 首层输出通道数），兼容新旧权重。"""
    for k, v in sd.items():
        if k.endswith("e1.0.weight"):
            return int(v.shape[0])
    warnings.warn(
        f"state_dict 中未找到 e1.0.weight，无法推断网络宽度，回退到默认 w={DEFAULT_WIDTH}。"
        f" 若权重是自定义宽度（如 w=32），请确认文件名或重新训练。",
        stacklevel=2,
    )
    return DEFAULT_WIDTH


def _n_class_from_state(sd):
    """从 state_dict 的输出头推断类别数，兼容旧纯 state_dict 权重。"""
    for k, v in sd.items():
        if k.endswith("head.weight"):
            return int(v.shape[0])
    raise ValueError("state_dict 中未找到 head.weight，无法推断网络输出类别数")


def _cached_load(path):
    """加载权重并缓存，避免重复 IO。宽度和类别数自动从权重推断。"""
    if path not in _MODEL_CACHE:
        if not os.path.exists(path):
            raise RuntimeError(f"未找到分割网络模型: {path}")
        sd = torch.load(path, map_location="cpu")
        model = SegNet(_width_from_state(sd), n_class=_n_class_from_state(sd))
        model.load_state_dict(sd)
        model.eval()
        _MODEL_CACHE[path] = model
    return _MODEL_CACHE[path]


def preprocess(rgb, depth):
    """原图 RGB-D -> (4,NET_H,NET_W) float32。"""
    r = np.asarray(rgb, np.float32)[CROP_Y0:CROP_Y0 + NET_H, CROP_X0:CROP_X0 + NET_W]
    r = r.transpose(2, 0, 1) / 255.0
    d = gn.normalize_depth(np.asarray(depth, np.float32)[CROP_Y0:CROP_Y0 + NET_H,
                                                         CROP_X0:CROP_X0 + NET_W])
    return np.concatenate([r, d], 0).astype(np.float32)


def _cbr(cin, cout, k=3, s=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def _up(x, ref):
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)


DEFAULT_WIDTH = 16   # 原版权重 e1 通道数；SegNet(width=32) 即容量翻倍


class SegNet(nn.Module):
    """小号 U-Net：3 次下采样 + 跳连上采样，全分辨率输出 n_class 类。

    width 为第一层通道数（默认 16，与原有权重完全一致）；
    n_class 默认保持注册表启用类别数，也可显式指定以训练 staged 类别。
    """

    def __init__(self, width=DEFAULT_WIDTH, n_class=None):
        super().__init__()
        w = int(width)
        self.width = w
        self.n_class = N_CLASS if n_class is None else int(n_class)
        self.e1 = _cbr(4, w, 5, 2)
        self.e2 = _cbr(w, 2 * w, 3, 2)
        self.e3 = _cbr(2 * w, 4 * w, 3, 2)
        self.e4 = _cbr(4 * w, 6 * w, 3, 1)
        self.d3 = _cbr(10 * w, 3 * w)
        self.d2 = _cbr(5 * w, 3 * w // 2)
        self.d1 = _cbr(5 * w // 2, w)
        self.d0 = _cbr(w + 4, 12)
        self.head = nn.Conv2d(12, self.n_class, 1)

    def forward(self, x):
        c1 = self.e1(x)
        c2 = self.e2(c1)
        c3 = self.e3(c2)
        c4 = self.e4(c3)
        u3 = self.d3(torch.cat([_up(c4, c3), c3], 1))
        u2 = self.d2(torch.cat([_up(u3, c2), c2], 1))
        u1 = self.d1(torch.cat([_up(u2, c1), c1], 1))
        u0 = self.d0(torch.cat([_up(u1, x), x], 1))
        return self.head(u0)


@torch.no_grad()
def infer(model, rgb, depth, with_conf=False):
    """单权重推理（向后兼容）。返回原图尺寸类别图，with_conf=True 额外返回置信度图。"""
    x = torch.from_numpy(preprocess(rgb, depth))[None]
    prob = torch.softmax(model(x), 1)[0]
    cls = prob.argmax(0).numpy().astype(np.uint8)
    full = np.zeros((perception.IMG_H, perception.IMG_W), np.uint8)
    full[CROP_Y0:CROP_Y0 + NET_H, CROP_X0:CROP_X0 + NET_W] = cls
    if not with_conf:
        return full
    conf = np.zeros((perception.IMG_H, perception.IMG_W), np.float32)
    conf[CROP_Y0:CROP_Y0 + NET_H, CROP_X0:CROP_X0 + NET_W] = prob.max(0)[0].numpy()
    return full, conf


@torch.no_grad()
def _infer_logits(model, rgb, depth):
    """只返回网络 logits（(1, N_CLASS, H, W) float32 tensor）。"""
    x = torch.from_numpy(preprocess(rgb, depth))[None]
    return model(x)


@torch.no_grad()
def infer_ensemble(rgb, depth, with_conf=False, metal_weight=0.4):
    """默认权重 + metal 权重 logits 加权融合（默认 metal 权重占 40%）。

    metal_weight=0.0 = 纯默认；1.0 = 纯 metal。
    两类权重各有优劣，实测（部署场景 20 场景 / 60 件）：
      默认权重单跑：scalpel 100% / hemostat 95% / forceps 70%
      metal 权重单跑：scalpel 60% 崩 / hemostat 95% / forceps 70%
      融合 0.4  ：scalpel 100% / hemostat 100% / forceps 80%
    融合后 forceps 受益（metal 权重对镊子更敏感），scalpel 不会被拉崩；
    0.6 起 scalpel 开始掉（85%），因此 0.4 是平衡点。
    metal 权重文件缺失时自动退化为纯默认权重，不影响主流程。
    """
    model_def = _cached_load(MODEL_PATH)
    if metal_weight <= 0 or not os.path.exists(METAL_WEIGHT):
        return infer(model_def, rgb, depth, with_conf=with_conf)
    model_metal = _cached_load(METAL_WEIGHT)
    if model_def.head.out_channels != model_metal.head.out_channels:
        raise ValueError(
            f"ensemble 两路模型输出类别数不一致: 默认模型={model_def.head.out_channels}, "
            f"metal 模型={model_metal.head.out_channels}；请使用相同类别集合的权重，"
            "或将 metal_weight 设为 0"
        )
    logits = ((1 - metal_weight) * _infer_logits(model_def, rgb, depth)
              + metal_weight * _infer_logits(model_metal, rgb, depth))
    prob = torch.softmax(logits, 1)[0]
    cls = prob.argmax(0).numpy().astype(np.uint8)
    full = np.zeros((perception.IMG_H, perception.IMG_W), np.uint8)
    full[CROP_Y0:CROP_Y0 + NET_H, CROP_X0:CROP_X0 + NET_W] = cls
    if not with_conf:
        return full
    conf = np.zeros((perception.IMG_H, perception.IMG_W), np.float32)
    conf[CROP_Y0:CROP_Y0 + NET_H, CROP_X0:CROP_X0 + NET_W] = prob.max(0)[0].numpy()
    return full, conf


def save_model(model, path=MODEL_PATH):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(model.state_dict(), path)
    return path


def load_model(path=MODEL_PATH):
    """加载权重并缓存。默认用 MODEL_PATH，也可显式指定（如 metal 权重）。"""
    return _cached_load(path)
