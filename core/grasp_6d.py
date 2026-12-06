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
import json
import math
import os
from dataclasses import dataclass

import numpy as np

__all__ = [
    "GraspCandidate",
    "ToolSymmetry",
    "generate_grasp_candidates",
    "candidate_to_grasp_param",
    "candidates_to_grasp_param",
    "thresholded_offset",
    "validate_cad_mesh_path",
    "validate_template_description",
    "validate_template_manifest",
    "load_template_manifest",
    "save_template_manifest",
    "pose6d_errors",
    "evaluate_pose6d",
]

# 与 demo_grasp.predict_grasp_params 的现有 UR5 ee 接口约定一致。
_EXECUTION_ROLL = math.pi
_EXECUTION_PITCH = math.pi / 2.0


@dataclass(frozen=True)
class ToolSymmetry:
    """器械局部 Z 轴的离散旋转对称；180 表示正反 yaw 等效。"""

    yaw_period_deg: float = 360.0

    def __post_init__(self):
        period = float(self.yaw_period_deg)
        turns = 360.0 / period if period > 0.0 else 0.0
        if (not math.isfinite(period) or period <= 0.0 or period > 360.0
                or not math.isclose(turns, round(turns), abs_tol=1e-8)):
            raise ValueError("yaw_period_deg 必须在 (0,360] 内且能整除 360")
        object.__setattr__(self, "yaw_period_deg", period)

    @classmethod
    def from_value(cls, value):
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            unknown = set(value) - {"yaw_period_deg"}
            if unknown:
                raise ValueError(f"symmetry 含未知字段：{sorted(unknown)}")
            if "yaw_period_deg" not in value:
                raise ValueError("symmetry 缺少 yaw_period_deg")
            return cls(value["yaw_period_deg"])
        return cls(value)

    def to_dict(self):
        return {"yaw_period_deg": self.yaw_period_deg}

    def equivalent_rotations(self):
        """返回包含恒等旋转的局部等效旋转，供 ADD-S 枚举。"""
        count = int(round(360.0 / self.yaw_period_deg))
        rotations = []
        for index in range(count):
            angle = math.radians(index * self.yaw_period_deg)
            c, s = math.cos(angle), math.sin(angle)
            rotations.append(np.array([[c, -s, 0.0], [s, c, 0.0],
                                       [0.0, 0.0, 1.0]]))
        return tuple(rotations)


def validate_cad_mesh_path(path, base_dir=None):
    """校验并返回 CAD/网格文件绝对路径；只检查文件，不伪装解析模型。"""
    try:
        raw_path = os.fspath(path)
    except TypeError as exc:
        raise ValueError("CAD/网格路径必须是字符串或 PathLike") from exc
    if not raw_path.strip():
        raise ValueError("CAD/网格路径不能为空")
    base_dir = os.fspath(base_dir) if base_dir is not None else os.getcwd()
    full_path = os.path.abspath(raw_path if os.path.isabs(raw_path)
                                else os.path.join(base_dir, raw_path))
    if not os.path.exists(full_path):
        raise FileNotFoundError(f"CAD/网格文件不存在：{full_path}")
    if not os.path.isfile(full_path):
        raise ValueError(f"CAD/网格路径不是文件：{full_path}")
    if os.path.getsize(full_path) == 0:
        raise ValueError(f"CAD/网格文件为空：{full_path}")
    return full_path


def _as_model_points(points):
    array = np.asarray(points, dtype=float)
    if array.ndim != 2 or array.shape[1] != 3 or array.shape[0] < 1:
        raise ValueError(f"model_points 必须为 Nx3 且 N>=1，实际 {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("model_points 含 NaN/Inf")
    return array


def validate_template_description(template, base_dir=None):
    """校验单个模板：key、mesh、Nx3 model_points 与可选 symmetry。"""
    if not isinstance(template, dict):
        raise ValueError("模板描述必须是 JSON object")
    for field in ("key", "mesh", "model_points"):
        if field not in template:
            raise ValueError(f"模板描述缺少字段 {field}")
    key = template["key"]
    if not isinstance(key, str) or not key.strip():
        raise ValueError("模板 key 必须是非空字符串")
    normalized = dict(template)
    normalized["key"] = key.strip()
    normalized["mesh"] = validate_cad_mesh_path(template["mesh"], base_dir)
    normalized["model_points"] = _as_model_points(
        template["model_points"]).tolist()
    normalized["symmetry"] = ToolSymmetry.from_value(
        template.get("symmetry")).to_dict()
    if "description" in normalized and not isinstance(normalized["description"], str):
        raise ValueError("模板 description 必须是字符串")
    return normalized


def validate_template_manifest(data, base_dir=None):
    """校验模板清单并规范化路径；相对 mesh 路径以 base_dir 为基准。"""
    if not isinstance(data, dict):
        raise ValueError("模板清单必须是 JSON object")
    if data.get("version") != 1:
        raise ValueError("模板清单 version 必须为 1")
    templates = data.get("templates")
    if not isinstance(templates, list) or not templates:
        raise ValueError("模板清单 templates 必须是非空数组")
    normalized, keys = [], set()
    for index, template in enumerate(templates):
        try:
            item = validate_template_description(template, base_dir)
        except (OSError, ValueError) as exc:
            raise type(exc)(f"templates[{index}]：{exc}") from exc
        if item["key"] in keys:
            raise ValueError(f"模板 key 重复：{item['key']}")
        keys.add(item["key"])
        normalized.append(item)
    return {"version": 1, "templates": normalized}


def load_template_manifest(path):
    """读取并校验模板清单；文件缺失或 JSON 错误均明确失败。"""
    manifest_path = os.path.abspath(os.fspath(path))
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"模板清单不存在：{manifest_path}")
    if not os.path.isfile(manifest_path):
        raise ValueError(f"模板清单路径不是文件：{manifest_path}")
    try:
        with open(manifest_path, "r", encoding="utf-8") as stream:
            data = json.load(stream)
    except json.JSONDecodeError as exc:
        raise ValueError(f"模板清单 JSON 无效：{manifest_path}（{exc}）") from exc
    return validate_template_manifest(data, os.path.dirname(manifest_path))


def save_template_manifest(path, data):
    """校验后写入模板清单，返回输出绝对路径；不自动创建父目录。"""
    output_path = os.path.abspath(os.fspath(path))
    parent = os.path.dirname(output_path)
    if not os.path.isdir(parent):
        raise FileNotFoundError(f"模板清单输出目录不存在：{parent}")
    normalized = validate_template_manifest(data, parent)
    with open(output_path, "w", encoding="utf-8") as stream:
        json.dump(normalized, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return output_path


@dataclass(frozen=True)
class GraspCandidate:
    """单个可执行候选；position 为世界系米制坐标。"""

    position: np.ndarray
    yaw: float
    width: float
    score: float
    t: float
    segment_index: int


def _as_transform(T_world_tool, name="T_world_tool"):
    T = np.asarray(T_world_tool, dtype=float)
    if T.shape != (4, 4):
        raise ValueError(f"{name} 必须为 4x4，实际 {T.shape}")
    if not np.all(np.isfinite(T)):
        raise ValueError(f"{name} 含 NaN/Inf")
    if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError(f"{name} 最后一行必须为 [0,0,0,1]")
    R = T[:3, :3]
    if (not np.allclose(R.T @ R, np.eye(3), atol=1e-5)
            or not math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1e-5)):
        raise ValueError(f"{name} 的旋转块必须是右手正交旋转矩阵")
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
    # 仅候选生成依赖 PyBullet 几何；资产校验和离线指标不导入仿真。
    from core.tool_model import tool_bounds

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


def _rotation_error_deg(R_est, R_gt):
    relative = R_est @ R_gt.T
    cosine = (float(np.trace(relative)) - 1.0) / 2.0
    return math.degrees(math.acos(min(1.0, max(-1.0, cosine))))


def pose6d_errors(T_gt, T_est, model_points, symmetry=None):
    """计算 ADD 与离散 yaw 对称 ADD-S，长度单位为米。

    ADD-S 对 ``T_est @ S`` 的所有局部对称变换取最小 ADD，同时给出对应的
    对称旋转误差；它不是通用最近邻点云 ICP，也不会修改输入位姿。
    """
    gt = _as_transform(T_gt, "T_gt")
    est = _as_transform(T_est, "T_est")
    points = _as_model_points(model_points)
    symmetry = ToolSymmetry.from_value(symmetry)
    gt_points = points @ gt[:3, :3].T + gt[:3, 3]

    add_values, rotation_errors = [], []
    for local_rotation in symmetry.equivalent_rotations():
        est_rotation = est[:3, :3] @ local_rotation
        est_points = points @ est_rotation.T + est[:3, 3]
        add_values.append(float(np.mean(np.linalg.norm(
            est_points - gt_points, axis=1))))
        rotation_errors.append(_rotation_error_deg(est_rotation, gt[:3, :3]))
    add = add_values[0]
    add_s = min(add_values)
    return {
        "add_m": add,
        "add_s_m": add_s,
        "translation_error_m": float(np.linalg.norm(est[:3, 3] - gt[:3, 3])),
        "rotation_error_deg": rotation_errors[0],
        "add_s_rotation_error_deg": min(rotation_errors),
    }


def evaluate_pose6d(samples, model_points=None, symmetry=None,
                    translation_threshold_m=0.05, rotation_threshold_deg=5.0):
    """离线评估 4x4 位姿样本，默认命中条件为 5cm 且对称旋转误差 5deg。

    每个样本是含 ``T_gt``/``T_est`` 的 dict，可覆盖全局 model_points 和
    symmetry；也可提供 id。命中使用对称等效旋转误差，平移误差不变。
    """
    translation_threshold_m = float(translation_threshold_m)
    rotation_threshold_deg = float(rotation_threshold_deg)
    if (not math.isfinite(translation_threshold_m)
            or translation_threshold_m < 0.0
            or not math.isfinite(rotation_threshold_deg)
            or rotation_threshold_deg < 0.0):
        raise ValueError("5cm/5deg 命中阈值必须为有限非负数")
    if not isinstance(samples, (list, tuple)) or not samples:
        raise ValueError("位姿评估 samples 必须是非空数组")

    results = []
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError(f"samples[{index}] 必须是 JSON object")
        for field in ("T_gt", "T_est"):
            if field not in sample:
                raise ValueError(f"samples[{index}] 缺少字段 {field}")
        points = sample.get("model_points", model_points)
        if points is None:
            raise ValueError(f"samples[{index}] 未提供 model_points")
        errors = pose6d_errors(
            sample["T_gt"], sample["T_est"], points,
            sample.get("symmetry", symmetry))
        hit = (errors["translation_error_m"] <= translation_threshold_m
               and errors["add_s_rotation_error_deg"] <= rotation_threshold_deg)
        results.append({"id": sample.get("id", str(index)), **errors, "hit": hit})

    count = len(results)
    hit_count = sum(item["hit"] for item in results)
    return {
        "samples": results,
        "summary": {
            "count": count,
            "hit_count": hit_count,
            "hit_rate": hit_count / count,
            "mean_add_m": float(np.mean([item["add_m"] for item in results])),
            "mean_add_s_m": float(np.mean([item["add_s_m"] for item in results])),
            "mean_translation_error_m": float(np.mean(
                [item["translation_error_m"] for item in results])),
            "mean_rotation_error_deg": float(np.mean(
                [item["rotation_error_deg"] for item in results])),
            "mean_add_s_rotation_error_deg": float(np.mean(
                [item["add_s_rotation_error_deg"] for item in results])),
            "translation_threshold_m": translation_threshold_m,
            "rotation_threshold_deg": rotation_threshold_deg,
        },
    }
