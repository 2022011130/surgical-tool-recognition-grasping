# -*- coding: utf-8 -*-
"""抓取参数网络（GG-CNN 风格，CPU 可训练）

# 输入：单通道归一化深度图 1x256x256（从原图中心裁剪工作区，不降采样）
#       原图分辨率由 config/camera.json 决定，裁剪窗口按中心自动推导。
输出：4 通道
      q      抓取质量热图（0~1，峰值即推荐抓取点）
      cos2φ   工具长轴在"图像平面"里的方向（双角编码，避免 π 歧义）
      sin2φ
      width  夹爪两指内表面目标间距（米）

为什么回归图像方向而不是世界角度：
  图像方向是平移等变的局部特征，小网络容易学好；推理时再用固定相机
  内外参把图像方向投到工具所在水平面，精确换算出世界 yaw，不依赖真值。

训练标签由 collect_grasp_data.py 用仿真真值生成；推理只用深度图。
"""
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core import perception

# 语言条件 embedding 维度（与 core.grasp_language.COND_DIM 一致）
COND_DIM = 8
# 网络输入 = 原图里的固定工作区裁剪（工具始终落在这块区域内），保持 1:1 分辨率，
# 因为工具宽度只有 3mm~12mm，降采样后只剩 1~3 像素，定位会崩。
# 裁剪窗口按相机分辨率居中推导：640x480 -> (192,112)，与训练数据一致；
# 换 848x480 / 1280x720 时自动居中，不再写死导致错位（精度需重训验证）。
NET_W, NET_H = 256, 256
if perception.IMG_W < NET_W or perception.IMG_H < NET_H:
    raise RuntimeError(
        f"相机分辨率 {perception.IMG_W}x{perception.IMG_H} 小于抓取网络输入 "
        f"{NET_W}x{NET_H}，请修改 config/camera.json")
CROP_X0 = max(0, (int(perception.IMG_W) - NET_W) // 2)
CROP_Y0 = max(0, (int(perception.IMG_H) - NET_H) // 2)
SCALE = 1                           # 网络像素 -> 原图像素的放大倍数
DEPTH_MIN, DEPTH_MAX = 0.85, 1.20   # 深度归一化裁剪区间（米，覆盖桌面 0.90~1.15）
WIDTH_MAX = 0.040                   # 宽度通道量纲上限（米）
SIGMA = 8.0                         # 质量热图高斯标签标准差（网络像素）
# 默认权重随 TOOL_MODEL 走：B 档器械用 grasp_net_b.pt，A 档（旧回退）用 grasp_net.pt
_DEFAULT_WEIGHT = "grasp_net_b.pt" if os.environ.get("TOOL_MODEL", "b").lower() == "b" else "grasp_net.pt"
MODEL_PATH = os.environ.get(
    "GRASP_MODEL_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "data", "grasp_net", _DEFAULT_WEIGHT))


# ===================== 预处理 / 标签编码 =====================
def normalize_depth(d):
    """深度（米，任意分辨率）-> 归一化单通道（越近越亮）。"""
    d = np.clip(np.asarray(d, np.float32), DEPTH_MIN, DEPTH_MAX)
    return ((DEPTH_MAX - d) / (DEPTH_MAX - DEPTH_MIN))[None]


def preprocess_depth(depth_full):
    """原图分辨率深度 -> (1,NET_H,NET_W) float32 网络输入（裁剪 + 归一化）。"""
    crop = np.asarray(depth_full, np.float32)[CROP_Y0:CROP_Y0 + NET_H,
                                              CROP_X0:CROP_X0 + NET_W]
    return normalize_depth(crop)


def to_net_pixel(u, v):
    return u - CROP_X0, v - CROP_Y0


def to_full_pixel(u, v):
    return u + CROP_X0, v + CROP_Y0


def encode_targets(items):
    """items: [(u, v, phi, width[, quality]), ...]，u/v 为网络像素坐标，phi 为图像长轴角(弧度)。
    返回 (4, NET_H, NET_W) float32：q / cos2φ / sin2φ / width。

    quality ∈ (0,1] 表示该点的抓取质量（部件厚度 × 端点渐降），
    于是 q 图是"整条器械上的可行抓取区域"而不是单点峰：
    质量高的区域 q 接近 1，靠近刀尖/尾端逐渐降低。"""
    q = np.zeros((1, NET_H, NET_W), np.float32)
    c = np.zeros_like(q)
    s = np.zeros_like(q)
    w = np.zeros_like(q)
    r = int(4 * SIGMA)                     # 只算 4σ 窗口，避免逐点全图开销
    for it in items:
        u, v, phi, width = float(it[0]), float(it[1]), float(it[2]), float(it[3])
        qual = float(it[4]) if len(it) > 4 else 1.0
        u0, u1 = max(0, int(u) - r), min(NET_W, int(u) + r + 1)
        v0, v1 = max(0, int(v) - r), min(NET_H, int(v) + r + 1)
        if u0 >= u1 or v0 >= v1:
            continue
        ys, xs = np.mgrid[v0:v1, u0:u1]
        g = (qual * np.exp(-((xs - u) ** 2 + (ys - v) ** 2) / (2 * SIGMA ** 2))).astype(np.float32)
        sub = q[0, v0:v1, u0:u1]
        m = g > sub                        # 只写入"离本样本更近/质量更高"的像素
        sub[m] = g[m]
        c[0, v0:v1, u0:u1][m] = math.cos(2 * phi)
        s[0, v0:v1, u0:u1][m] = math.sin(2 * phi)
        w[0, v0:v1, u0:u1][m] = width
    return np.concatenate([q, c, s, w], 0)


# ===================== 图像方向 -> 世界 yaw =====================
def _plane_point(u, v, z_plane):
    """像素射线与水平面 z=z_plane 的交点（世界坐标）。u/v 可为数组。"""
    eye, right, up, fwd = perception._cam_basis()
    fpx, fpy = perception._focal()
    cx, cy = perception._principal_point()
    xc = (u - cx) / fpx
    yc = -(v - cy) / fpy
    d = fwd[None, :] + xc[:, None] * right[None, :] + yc[:, None] * up[None, :]
    t = (z_plane - eye[2]) / d[:, 2]
    return eye[None, :] + d * t[:, None]


def image_yaw_to_world(u_full, v_full, phi, z_world, step=8.0):
    """把图像平面里的长轴方向 phi 换算成世界 yaw（弧度）。
    做法：在图像上沿 phi 走 step 像素，两条射线都投到工具所在水平面
    z=z_world（世界高度，不是相机深度），两交点的 XY 方向即世界长轴方向。"""
    du, dv = math.cos(phi) * step, math.sin(phi) * step
    pts = _plane_point(np.array([u_full, u_full + du], float),
                       np.array([v_full, v_full + dv], float), z_world)
    return math.atan2(pts[1, 1] - pts[0, 1], pts[1, 0] - pts[0, 0])


# ===================== 网络 =====================
def _cbr(cin, cout, k=3, s=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class GraspNet(nn.Module):
    """小号 encoder-decoder：3 次下采样 + 逐级上采样跳连，参数量约 0.2M。

    cond_dim>0 时启用语言条件分支：把指令 embedding 经 MLP 变成 FiLM 的
    scale/shift，调制最深层特征 c4。最后一层零初始化 → 条件为 0 时与不带
    条件的网络完全等价，因此旧权重可以 strict=False 直接加载。
    """

    def __init__(self, cond_dim=0):
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.e1 = _cbr(1, 16, 5, 2)     # 120x160
        self.e2 = _cbr(16, 32, 3, 2)    # 60x80
        self.e3 = _cbr(32, 64, 3, 2)    # 30x40
        self.e4 = _cbr(64, 96, 3, 1)
        self.d3 = _cbr(96 + 64, 48)
        self.d2 = _cbr(48 + 32, 24)
        self.d1 = _cbr(24 + 16, 16)
        self.d0 = _cbr(16 + 1, 8)
        self.head = nn.Conv2d(8, 4, 1)
        if self.cond_dim > 0:
            self.cond_fc = nn.Sequential(
                nn.Linear(self.cond_dim, 32),
                nn.ReLU(inplace=True),
                nn.Linear(32, 96 * 2),
            )
            # 恒等初始化：未训练时条件分支不改变主网络输出
            nn.init.zeros_(self.cond_fc[-1].weight)
            nn.init.zeros_(self.cond_fc[-1].bias)

    def forward(self, x, cond=None):
        c1 = self.e1(x)
        c2 = self.e2(c1)
        c3 = self.e3(c2)
        c4 = self.e4(c3)
        if self.cond_dim > 0:
            if cond is None:
                cond = torch.zeros(x.shape[0], self.cond_dim,
                                   device=x.device, dtype=x.dtype)
            else:
                cond = torch.as_tensor(cond, device=x.device, dtype=x.dtype)
                cond = cond.reshape(-1, self.cond_dim)
                if cond.shape[0] != x.shape[0]:
                    cond = cond.expand(x.shape[0], -1)
            film = self.cond_fc(cond).view(-1, 2, 96, 1, 1)
            c4 = c4 * (1.0 + film[:, 0]) + film[:, 1]
        u3 = self.d3(torch.cat([_up(c4, c3), c3], 1))
        u2 = self.d2(torch.cat([_up(u3, c2), c2], 1))
        u1 = self.d1(torch.cat([_up(u2, c1), c1], 1))
        u0 = self.d0(torch.cat([_up(u1, x), x], 1))
        return self.head(u0)


def _up(x, ref):
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)


def split_output(raw):
    """raw (B,4,H,W) -> q / cos2φ / sin2φ / width(m)"""
    return (torch.sigmoid(raw[:, 0:1]),
            torch.tanh(raw[:, 1:2]),
            torch.tanh(raw[:, 2:3]),
            torch.sigmoid(raw[:, 3:4]) * WIDTH_MAX)


# ===================== 推理 =====================
def _pixel_yaw(depth_full, uf, vf, phi):
    """图像像素 + 图像平面角 -> 世界 yaw；该点深度无效时返回 None。"""
    v0, u0 = int(round(vf)), int(round(uf))
    patch = depth_full[max(0, v0 - 2):v0 + 3, max(0, u0 - 2):u0 + 3]
    valid = patch[(patch > 0.1) & (patch < 2.5)]
    if not valid.size:
        # 深度空洞：不能拿图像角度冒充世界 yaw 返回
        return None
    z_surf = float(np.median(valid))
    # 深度是相机前向距离，先反投影拿到世界高度，再在水平面上换算 yaw
    world = perception.backproject(np.array([uf]), np.array([vf]), np.array([z_surf]))[0]
    return image_yaw_to_world(uf, vf, phi, float(world[2]))


@torch.no_grad()
def infer_candidates(model, depth_full, mask_full=None, prior_fn=None,
                     topk=1, min_dist=16, cond=None):
    """返回按质量从高到低的抓取候选 [(u, v, yaw_world, width, score), ...]。

    prior_fn(xx, yy) -> ndarray：可选的像素级先验（网络坐标），用于把物理标定
    质量表直接乘进质量热图；这样坏区（环柄/端部）在 argmax 阶段就被压掉，
    而不是先选出坏点再事后位移。
    min_dist 为非极大值抑制半径（网络像素），避免候选点挤在同一处。
    """
    x = torch.from_numpy(preprocess_depth(depth_full))[None]
    raw = model(x, cond) if cond is not None else model(x)
    q, c, s, w = split_output(raw)
    qmap = q[0, 0].detach().cpu().numpy().astype(np.float32)
    mask_net = None
    if mask_full is not None:
        mask_net = np.asarray(mask_full, bool)[CROP_Y0:CROP_Y0 + NET_H,
                                              CROP_X0:CROP_X0 + NET_W]
        if not mask_net.any():
            return []
        qmap = np.where(mask_net, qmap, -1.0)
    if prior_fn is not None and mask_net is not None:
        yy, xx = np.nonzero(mask_net)
        qmap[yy, xx] *= np.asarray(prior_fn(xx, yy), np.float32)

    c_np = c[0, 0].detach().cpu().numpy()
    s_np = s[0, 0].detach().cpu().numpy()
    w_np = w[0, 0].detach().cpu().numpy()
    out = []
    work = qmap.copy()
    for _ in range(max(1, int(topk))):
        idx = int(np.argmax(work))
        v, u = divmod(idx, NET_W)
        score = float(work[v, u])
        if score <= 0.0:
            break
        phi = 0.5 * math.atan2(float(s_np[v, u]), float(c_np[v, u]))
        uf, vf = to_full_pixel(u, v)
        yaw = _pixel_yaw(depth_full, uf, vf, phi)
        if yaw is not None:
            out.append((uf, vf, yaw, float(w_np[v, u]), score))
        work[max(0, v - min_dist):v + min_dist + 1,
             max(0, u - min_dist):u + min_dist + 1] = -1.0
    return out


@torch.no_grad()
def infer(model, depth_full, mask_full=None, prior_fn=None, cond=None):
    """depth_full: 原图深度（米）；mask_full: 原图 bool 掩码（限定该工具区域）。
    返回 (u, v, yaw_world, width, score)；掩码为空或该点深度无效时返回 None。"""
    cands = infer_candidates(model, depth_full, mask_full, prior_fn=prior_fn,
                             topk=1, cond=cond)
    return cands[0] if cands else None


def save_model(model, path=MODEL_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    return path


def load_model(path=MODEL_PATH, cond_dim=None):
    """加载权重。cond_dim=None 时由 GRASP_NET_COND=1 决定是否启用条件分支。

    条件分支恒等初始化，因此旧权重（无 cond_fc.*）用 strict=False 也能加载；
    未重训时启用条件不会改变输出，只是把 embedding 通路准备好。
    """
    if not os.path.exists(path):
        raise RuntimeError(f"未找到抓取网络模型: {path}（请先运行 train_grasp_net.py）")
    if cond_dim is None:
        cond_dim = COND_DIM if os.environ.get("GRASP_NET_COND") == "1" else 0
    model = GraspNet(cond_dim=cond_dim)
    model.load_state_dict(torch.load(path, map_location="cpu"), strict=False)
    model.eval()
    return model
