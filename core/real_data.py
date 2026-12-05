# -*- coding: utf-8 -*-
"""真实相机数据格式约定（RGB-D + 掩码 + 类别/位姿）。

目的：给后续 RealSense/工业相机采集提供统一落盘格式，采集脚本、标注工具、
训练脚本都按这一个 schema 读写，避免仿真 npz 与真实数据各搞一套。

单帧文件：一个压缩 .npz
  rgb      (H,W,3) uint8     RGB 顺序（不是 BGR）
  depth    (H,W)   float32   米制深度；无效像素填 0
  mask     (H,W)   uint8     0=背景, 1=手术刀, 2=止血钳, 3=镊子, 4=手术剪
  pose     (4,4)   float32   可选；T_camera_tool，未知时不写
  pose_cov (6,6)   float32   可选；平移 m² / 旋转 rad²，无法估计时也不写
  meta     str               JSON：schema_version/class_ids/pose_frame/相机内参/时间/光照/备注

目录建议：
  data/real/<session>/<frame_id>.npz
  data/real/<session>/session.json    # 相机内参、标定信息、采集条件

注意：真实深度请先换算成米制 float32 再存；16 位 png 的毫米值在采集端换算。
"""
import json
import os

import numpy as np

from core import tool_registry

SCHEMA_VERSION = 2
# CLASS_IDS 从注册表动态生成 —— 新增器械只需改 tools.json
CLASS_IDS = tool_registry.REGISTRY.class_ids()


def _check_image(name, arr, ndim, dtype, hw=None):
    arr = np.asarray(arr)
    if arr.ndim != ndim:
        raise ValueError(f"{name} 维度应为 {ndim}，实际 {arr.ndim}")
    if arr.dtype != np.dtype(dtype):
        raise ValueError(f"{name} dtype 应为 {np.dtype(dtype)}，实际 {arr.dtype}")
    if hw is not None and arr.shape[:2] != hw:
        raise ValueError(f"{name} 尺寸 {arr.shape[:2]} 与 depth {hw} 不一致")
    return arr


def validate_frame(rgb, depth, mask, pose=None):
    """校验一帧数据；不合法直接抛 ValueError。返回 (rgb, depth, mask, pose)。"""
    depth = np.asarray(depth)
    _check_image("depth", depth, 2, np.float32)
    if not np.all(np.isfinite(depth)):
        raise ValueError("depth 含 NaN/Inf")
    if np.any(depth < 0):
        raise ValueError("depth 不能为负（无效像素请填 0）")
    hw = depth.shape
    rgb = _check_image("rgb", rgb, 3, np.uint8, hw)
    if rgb.shape[2] != 3:
        raise ValueError(f"rgb 通道数应为 3，实际 {rgb.shape[2]}")
    mask = _check_image("mask", mask, 2, np.uint8, hw)
    max_cls = max(CLASS_IDS.values())
    if int(mask.max(initial=0)) > max_cls:
        raise ValueError(f"mask 类别号最大 {int(mask.max(initial=0))}，超过 {max_cls}")
    if pose is not None:
        pose = np.asarray(pose, np.float32)
        if pose.shape != (4, 4):
            raise ValueError(f"pose 形状应为 (4,4)，实际 {pose.shape}")
    return rgb, depth, mask, pose


def _validate_pose_cov(pose_cov):
    if pose_cov is None:
        return None
    cov = np.asarray(pose_cov, np.float32)
    if cov.shape != (6, 6):
        raise ValueError(f"pose_cov 形状应为 (6,6)，实际 {cov.shape}")
    if not np.all(np.isfinite(cov)):
        raise ValueError("pose_cov 含 NaN/Inf")
    if np.any(np.diag(cov) < 0):
        raise ValueError("pose_cov 对角方差不能为负")
    return cov


def save_frame(path, rgb, depth, mask, pose=None, pose_cov=None, meta=None):
    """按 schema 保存一帧；meta 为 dict，会与 schema_version/class_ids 合并。"""
    rgb, depth, mask, pose = validate_frame(rgb, depth, mask, pose)
    pose_cov = _validate_pose_cov(pose_cov)
    info = {"schema_version": SCHEMA_VERSION, "class_ids": CLASS_IDS,
            "pose_frame": "camera"}
    if meta:
        info.update(meta)
    if info["pose_frame"] != "camera":
        raise ValueError("真实数据 canonical pose 必须是 T_camera_tool（pose_frame=camera）")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = dict(rgb=rgb, depth=depth, mask=mask,
                   meta=json.dumps(info, ensure_ascii=False))
    if pose is not None:
        payload["pose"] = pose
    if pose_cov is not None:
        payload["pose_cov"] = pose_cov
    np.savez_compressed(path, **payload)
    return path


def load_frame(path):
    """读取一帧并校验，返回 dict(rgb, depth, mask, pose, pose_cov, meta)。"""
    with np.load(path, allow_pickle=False) as z:
        rgb, depth, mask, pose = validate_frame(
            z["rgb"], z["depth"], z["mask"],
            z["pose"] if "pose" in z else None)
        pose_cov = _validate_pose_cov(z["pose_cov"] if "pose_cov" in z else None)
        meta = json.loads(str(z["meta"]))
    return {"rgb": rgb, "depth": depth, "mask": mask, "pose": pose,
            "pose_cov": pose_cov, "meta": meta}
