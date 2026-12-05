# -*- coding: utf-8 -*-
"""由工具 6D 位姿生成当前二指执行链可接受的离线抓取候选。

坐标与单位：
  T_world_tool 为 4x4 刚体矩阵，记作 T_目标_源，把工具局部点变换到世界系；
  位置/宽度单位为米，yaw/协方差旋转标准差单位为弧度。
  候选点位于工具局部 X 长轴上，局部 y=z=0；t 是完整几何 X 跨度的
  归一化位置，不是单个 grasp segment 内的位置。

当前执行层只使用固定 roll/pitch + 工具长轴 yaw，并不执行任意 6D 末端姿态。
因此这里只接受长轴近似水平的工具，不能用固定姿态冒充全姿态抓取。
"""
import math
from dataclasses import dataclass

import numpy as np

from core.tool_model import tool_bounds

__all__ = [
    "GraspCandidate",
    "generate_grasp_candidates",
    "candidate_to_grasp_param",
    "candidates_to_grasp_param",
    "thresholded_offset",
]

# 与 demo_grasp.predict_grasp_params 的现有 UR5 ee 接口约定一致。
_EXECUTION_ROLL = math.pi
_EXECUTION_PITCH = math.pi / 2.0


@dataclass(frozen=True)
class GraspCandidate:
    """单个可执行候选；position 为世界系米制坐标。"""

    position: np.ndarray
    yaw: float
    width: float
    score: float
    t: float
    segment_index: int


def _as_transform(T_world_tool):
    T = np.asarray(T_world_tool, dtype=float)
    if T.shape != (4, 4):
        raise ValueError(f"T_world_tool 必须为 4x4，实际 {T.shape}")
    if not np.all(np.isfinite(T)):
        raise ValueError("T_world_tool 含 NaN/Inf")
    if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError("T_world_tool 最后一行必须为 [0,0,0,1]")
    R = T[:3, :3]
    if (not np.allclose(R.T @ R, np.eye(3), atol=1e-5)
            or not math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1e-5)):
        raise ValueError("T_world_tool 的旋转块必须是右手正交旋转矩阵")
    return T


def _check_pose_cov(pose_cov, max_translation_std_m, max_orientation_std_rad):
    if pose_cov is None:
        return
    if (not math.isfinite(max_translation_std_m) or max_translation_std_m < 0.0
            or not math.isfinite(max_orientation_std_rad)
            or max_orientation_std_rad < 0.0):
        raise ValueError("位姿不确定性阈值必须为有限非负数")
    cov = np.asarray(pose_cov, dtype=float)
    if cov.shape != (6, 6):
        raise ValueError(f"pose_cov 必须为 6x6，实际 {cov.shape}")
    if not np.all(np.isfinite(cov)):
        raise ValueError("pose_cov 含 NaN/Inf")
    variance = np.diag(cov)
    if np.any(variance < 0.0):
        raise ValueError("pose_cov 对角方差不能为负")
    std = np.sqrt(variance)
    translation_std = float(np.max(std[:3]))
    orientation_std = float(np.max(std[3:]))
    if translation_std > max_translation_std_m:
        raise ValueError(
            f"位姿不确定性过大：平移标准差 {translation_std:.6f}m > "
            f"阈值 {max_translation_std_m:.6f}m，拒绝生成抓取候选")
    if orientation_std > max_orientation_std_rad:
        raise ValueError(
            f"位姿不确定性过大：朝向标准差 "
            f"{math.degrees(orientation_std):.3f}deg > 阈值 "
            f"{math.degrees(max_orientation_std_rad):.3f}deg，拒绝生成抓取候选")


def _segments_from_grasp(grasp):
    # 接受 tools.json 的 class 条目、其中 grasp 子字典，或直接给 segments 列表。
    if isinstance(grasp, dict):
        data = grasp.get("grasp", grasp)
        segments = data.get("segments")
    else:
        segments = grasp
    if not segments:
        raise ValueError("tools.json 的 grasp.segments 不能为空")
    return segments


def generate_grasp_candidates(
        T_world_tool, tool_spec, grasp, max_opening, pose_cov=None,
        max_translation_std_m=0.010,
        max_orientation_std_rad=math.radians(10.0),
        max_tilt_deg=30.0, endpoint_inset=0.15):
    """从工具位姿和 ``tools.json`` 可抓段生成排序后的候选列表。

    ``tool_spec`` 是 ``core.tool_model`` 的几何 spec（含 parts/width）；
    ``grasp`` 可传 tools.json 的 class 条目、class["grasp"] 或 segments 列表。
    每个未超宽段产生 3 点：中点 score=1.0，两个内缩端点 score=0.8。
    ``endpoint_inset`` 是端点相对该段长度的内缩比例，须在 (0, 0.5) 内。
    超过 max_opening 的段整段跳过；全部超宽时返回空列表。
    """
    T = _as_transform(T_world_tool)
    _check_pose_cov(pose_cov, max_translation_std_m, max_orientation_std_rad)
    max_opening = float(max_opening)
    max_tilt_deg = float(max_tilt_deg)
    endpoint_inset = float(endpoint_inset)
    if not math.isfinite(max_opening) or max_opening <= 0.0:
        raise ValueError("max_opening 必须为有限正数（米）")
    if not math.isfinite(max_tilt_deg) or not 0.0 <= max_tilt_deg <= 90.0:
        raise ValueError("max_tilt_deg 必须在 [0,90] 内")
    if not math.isfinite(endpoint_inset) or not 0.0 < endpoint_inset < 0.5:
        raise ValueError("endpoint_inset 必须在 (0,0.5) 内")

    axis = T[:3, :3] @ np.array([1.0, 0.0, 0.0])
    axis_xy_norm = float(np.linalg.norm(axis[:2]))
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm <= 1e-12:
        raise ValueError("工具长轴退化，无法估计抓取朝向")
    tilt_deg = math.degrees(math.asin(
        min(1.0, abs(float(axis[2])) / axis_norm)))
    if tilt_deg > max_tilt_deg:
        raise ValueError(
            f"工具长轴偏离水平 {tilt_deg:.3f}deg > max_tilt_deg="
            f"{max_tilt_deg:.3f}deg；当前执行链仅支持近似平放，拒绝抓取")
    if axis_xy_norm <= 1e-12:
        raise ValueError("工具长轴水平投影为零，无法定义 yaw")
    yaw = math.atan2(float(axis[1]), float(axis[0]))

    (x0, x1), _, _ = tool_bounds(tool_spec)
    x0, x1 = float(x0), float(x1)
    span = x1 - x0
    if not math.isfinite(span) or span <= 0.0:
        raise ValueError("工具局部 X 跨度必须为有限正数")
    fallback_width = tool_spec.get("width")
    if fallback_width is not None:
        fallback_width = float(fallback_width)
    segments = _segments_from_grasp(grasp)
    candidates = []
    for segment_index, segment in enumerate(segments):
        t0, t1 = float(segment["t0"]), float(segment["t1"])
        if (not math.isfinite(t0) or not math.isfinite(t1)
                or not 0.0 <= t0 < t1 <= 1.0):
            raise ValueError(
                f"grasp.segments[{segment_index}] 须满足 0<=t0<t1<=1")
        width_value = segment.get("width", fallback_width)
        if width_value is None:
            raise ValueError(f"grasp.segments[{segment_index}] 未提供 width，"
                             "tool_spec 也没有默认 width")
        width = float(width_value)
        if not math.isfinite(width) or width <= 0.0:
            raise ValueError(f"grasp.segments[{segment_index}].width 必须为有限正数")
        if width > max_opening:
            continue
        t_mid = 0.5 * (t0 + t1)
        inset = endpoint_inset * (t1 - t0)
        point_specs = (
            (t_mid, 1.0),
            (t0 + inset, 0.8),
            (t1 - inset, 0.8),
        )
        for t, score in point_specs:
            local = np.array([x0 + t * span, 0.0, 0.0, 1.0])
            position = (T @ local)[:3]
            candidates.append(GraspCandidate(
                position=position, yaw=float(yaw), width=width,
                score=float(score), t=float(t), segment_index=segment_index))

    # 稳定排序：所有段的中点都优先于端点，同分段保持 tools.json 注册顺序。
    candidates.sort(key=lambda candidate: -candidate.score)
    return candidates


def candidate_to_grasp_param(candidate, alternatives=None, source="pose6d"):
    """转换为现有 ``GraspParam``，次优点沿用 ``(x,y,yaw,width,score)``。"""
    from core.grasp_api import GraspParam

    alts = [(
        float(alt.position[0]), float(alt.position[1]), float(alt.yaw),
        float(alt.width), float(alt.score),
    ) for alt in (alternatives if alternatives is not None else [])]
    return GraspParam(
        float(candidate.position[0]), float(candidate.position[1]),
        float(candidate.position[2]), _EXECUTION_ROLL, _EXECUTION_PITCH,
        float(candidate.yaw), float(candidate.width), source=source,
        alts=alts or None)


def candidates_to_grasp_param(candidates, source="pose6d"):
    """以首候选为主点、其余候选为 alts；空列表明确拒绝。"""
    candidates = list(candidates)
    if not candidates:
        raise ValueError("没有可转换为 GraspParam 的抓取候选")
    return candidate_to_grasp_param(candidates[0], candidates[1:], source)


def thresholded_offset(observed_xy, planned_xy, threshold_m=0.003,
                       max_correction_m=0.015):
    """返回 ``observed-planned`` 的死区/限幅 XY 修正（米）。

    残差范数不超过 threshold_m 时返回零向量，不为了微小误差强制微调；
    超过死区后保留原方向，修正范数不超过 max_correction_m。
    本函数不读取相机、不执行运动，供上层选择性接入下降段 provider。
    """
    observed = np.asarray(observed_xy, dtype=float).reshape(-1)
    planned = np.asarray(planned_xy, dtype=float).reshape(-1)
    threshold_m = float(threshold_m)
    max_correction_m = float(max_correction_m)
    if observed.size != 2 or planned.size != 2:
        raise ValueError("observed_xy 和 planned_xy 都必须包含两个分量")
    if not np.all(np.isfinite(observed)) or not np.all(np.isfinite(planned)):
        raise ValueError("observed_xy 和 planned_xy 必须为有限数")
    if not math.isfinite(threshold_m) or threshold_m < 0.0:
        raise ValueError("threshold_m 必须为有限非负数")
    if not math.isfinite(max_correction_m) or max_correction_m < 0.0:
        raise ValueError("max_correction_m 必须为有限非负数")
    residual = observed - planned
    norm = float(np.linalg.norm(residual))
    if norm <= threshold_m or norm <= 1e-15:
        return np.zeros(2, dtype=float)
    return residual * min(1.0, max_correction_m / norm)
