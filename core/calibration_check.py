# -*- coding: utf-8 -*-
"""真机标定完整性与残差检查（fail-closed 的唯一判据）。

`config/calibration.json` 由三个离线脚本产出，缺一项或残差超限都不应进入真机
运动。此前代码只打印警告（`_status=unfilled` 仍继续），这里把验收阈值固化为
可测试的纯函数，供：

  - `scripts/real/check_calibration.py` 命令行预检；
  - `scripts/real/validate_piper_setup.py` 开自检；
  - `demo_grasp` 真机入口 fail-closed 门禁（可用 ALLOW_UNCALIBRATED=1 降级）。

阈值是工程经验值，不是厂商规范；现场若确有更宽松的需求，用命令行阈值参数覆盖，
并记录原因。
"""
import json
import math
import os

import numpy as np

DEFAULT_THRESHOLDS = {
    "camera_rmse_px": 3.0,
    "camera_max_px": 8.0,
    "table_rms_mm": 2.0,
    "table_tilt_deg": 2.0,
    "table_inlier_ratio": 0.80,
    "base_rms_mm": 2.0,
    "base_max_mm": 5.0,
}

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(_ROOT, "config", "calibration.json")


def _num(value):
    """None / 非数值返回 None，其余转 float。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _matrix(value, rows, cols):
    """校验并返回有限数值矩阵；不合法返回 None。"""
    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.shape != (rows, cols) or not np.all(np.isfinite(arr)):
        return None
    return arr


def _vector(value, n):
    """校验并返回长度为 n 的有限向量（接受 (n,) 或 (n,1)）。"""
    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    if arr.shape != (n,) or not np.all(np.isfinite(arr)):
        return None
    return arr


def _det_ok(R, expected, tol=1e-2):
    return abs(float(np.linalg.det(R)) - expected) <= tol


def check_calibration(cal, thresholds=None, require_status=True):
    """检查标定 dict。返回 {ok, errors, warnings, metrics}。

    errors 非空即不可进入真机运动；warnings 不改变 ok，但应现场复核。
    """
    th = dict(DEFAULT_THRESHOLDS)
    th.update(thresholds or {})
    errors, warnings, metrics = [], [], {}

    if not isinstance(cal, dict) or not cal:
        return {"ok": False, "errors": ["config/calibration.json 缺失或为空"],
                "warnings": [], "metrics": metrics}

    status = str(cal.get("_status", "")).strip().lower()
    metrics["status"] = status
    if require_status and status != "done":
        errors.append(f"_status={status or '(空)'}，三份标定填完后必须改为 done")

    # ---------------- 1. 相机外参 ----------------
    cam = cal.get("camera_extrinsics") or {}
    R = _matrix(cam.get("rotation"), 3, 3)
    t = _vector(cam.get("translation"), 3)
    if R is None:
        errors.append("camera_extrinsics.rotation 缺失或不是 3x3 有限矩阵")
    elif not _det_ok(R, -1.0):
        errors.append(f"camera_extrinsics.rotation det={np.linalg.det(R):+.4f}，"
                      "相机系约定应为 -1（检查是否被镜像/错误转置）")
    if t is None:
        errors.append("camera_extrinsics.translation 缺失或不是 3 维有限向量")

    intr = cam.get("intrinsics") or {}
    fx, fy = _num(intr.get("fx")), _num(intr.get("fy"))
    cx, cy = _num(intr.get("cx")), _num(intr.get("cy"))
    if None in (fx, fy, cx, cy):
        errors.append("camera_extrinsics.intrinsics 的 fx/fy/cx/cy 未填全")
    elif fx <= 0 or fy <= 0:
        errors.append(f"相机内参非法：fx={fx} fy={fy}（必须为正）")
    metrics["camera_fx"], metrics["camera_fy"] = fx, fy

    rmse = _num(cam.get("reprojection_rmse_px"))
    max_px = _num(cam.get("reprojection_max_px"))
    metrics["camera_rmse_px"], metrics["camera_max_px"] = rmse, max_px
    if rmse is None or max_px is None:
        errors.append("camera_extrinsics 缺少重投影指标（reprojection_rmse_px / "
                      "reprojection_max_px），无法验收外参质量")
    else:
        if rmse > th["camera_rmse_px"]:
            errors.append(f"相机重投影 RMSE={rmse:.2f}px 超过阈值 "
                          f"{th['camera_rmse_px']:.1f}px")
        if max_px > th["camera_max_px"]:
            errors.append(f"相机重投影 max={max_px:.2f}px 超过阈值 "
                          f"{th['camera_max_px']:.1f}px")

    # ---------------- 2. 桌面平面 ----------------
    table = cal.get("table") or {}
    z = _num(table.get("table_height"))
    metrics["table_height"] = z
    if z is None:
        errors.append("table.table_height 未填")
    elif not (-0.05 <= z <= 1.5):
        errors.append(f"table.table_height={z:.3f}m 不在合理范围 [-0.05, 1.5]m")

    table_rms = _num(table.get("residual_rms_mm"))
    metrics["table_rms_mm"] = table_rms
    if table_rms is None:
        errors.append("table.residual_rms_mm 未填")
    elif table_rms > th["table_rms_mm"]:
        errors.append(f"桌面残差 RMS={table_rms:.2f}mm 超过阈值 "
                      f"{th['table_rms_mm']:.1f}mm")

    tilt = _num(table.get("tilt_deg"))
    metrics["table_tilt_deg"] = tilt
    if tilt is None:
        errors.append("table.tilt_deg 未填")
    elif tilt > th["table_tilt_deg"]:
        errors.append(f"桌面倾角={tilt:.2f}° 超过阈值 {th['table_tilt_deg']:.1f}°"
                      "（相机外参或桌面点云可能有问题）")

    ratio = _num(table.get("inlier_ratio"))
    metrics["table_inlier_ratio"] = ratio
    if ratio is None:
        errors.append("table.inlier_ratio 未填")
    elif ratio < th["table_inlier_ratio"]:
        errors.append(f"桌面内点比例={ratio:.2f} 低于阈值 "
                      f"{th['table_inlier_ratio']:.2f}（点云离群过多）")

    sim_z = _num(table.get("sim_table_height"))
    if z is not None and sim_z is not None and abs(z - sim_z) > 0.002:
        warnings.append(f"table_height={z:.4f} 与 sim_table_height={sim_z:.4f} "
                        "相差超过 2mm，建议同步 SIM_TABLE_HEIGHT")

    # ---------------- 3. 基座对齐 ----------------
    base = cal.get("base_alignment") or {}
    R_wb = _matrix(base.get("rotation_world_from_base"), 3, 3)
    t_wb = _vector(base.get("translation_world_from_base"), 3)
    R_bw = _matrix(base.get("rotation_base_from_world"), 3, 3)
    t_bw = _vector(base.get("translation_base_from_world"), 3)
    if (R_wb is None or t_wb is None) and (R_bw is None or t_bw is None):
        errors.append("base_alignment 缺失：world_from_base 与 base_from_world "
                      "至少需要完整一对 rotation/translation")
    for name, Rm in (("world_from_base", R_wb), ("base_from_world", R_bw)):
        if Rm is not None and not _det_ok(Rm, 1.0):
            errors.append(f"base_alignment.{name} det={np.linalg.det(Rm):+.4f}，"
                          "应为 +1（右手系刚体变换）")

    base_rms = _num(base.get("rms_mm"))
    base_max = _num(base.get("max_mm"))
    metrics["base_rms_mm"], metrics["base_max_mm"] = base_rms, base_max
    if base_rms is None or base_max is None:
        errors.append("base_alignment 缺少 rms_mm / max_mm，无法验收对齐质量")
    else:
        if base_rms > th["base_rms_mm"]:
            errors.append(f"基座对齐 RMS={base_rms:.2f}mm 超过阈值 "
                          f"{th['base_rms_mm']:.1f}mm")
        if base_max > th["base_max_mm"]:
            errors.append(f"基座对齐 max={base_max:.2f}mm 超过阈值 "
                          f"{th['base_max_mm']:.1f}mm")

    return {"ok": not errors, "errors": errors, "warnings": warnings,
            "metrics": metrics}


def load_calibration(path=None):
    p = path or DEFAULT_PATH
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def check_calibration_file(path=None, thresholds=None):
    """读取并检查标定文件；文件缺失也算失败。"""
    p = path or DEFAULT_PATH
    cal = load_calibration(p)
    if cal is None:
        return {"ok": False, "errors": [f"标定文件不存在：{p}"],
                "warnings": [], "metrics": {}}
    return check_calibration(cal, thresholds=thresholds)


def _selftest():
    """合成一份合格标定 -> 必须 PASS；破坏任一节 -> 必须 FAIL。"""
    rot = np.array([[1.0, 0.0, 0.0],
                    [0.0, -1.0, 0.0],
                    [0.0, 0.0, 1.0]])          # 相机左手系，det=-1
    good = {
        "_status": "done",
        "camera_extrinsics": {
            "rotation": rot.tolist(), "translation": [0.68, 0.50, 1.08],
            "reprojection_rmse_px": 1.2, "reprojection_max_px": 3.0,
            "intrinsics": {"fx": 605.35, "fy": 604.22, "cx": 320.76,
                           "cy": 248.40},
        },
        "table": {"table_height": 0.173, "sim_table_height": 0.173,
                  "tilt_deg": 0.3, "residual_rms_mm": 0.8,
                  "inlier_ratio": 0.96},
        "base_alignment": {
            "rotation_world_from_base": np.eye(3).tolist(),
            "translation_world_from_base": [0.42, 0.51, 0.08],
            "rms_mm": 0.6, "max_mm": 1.8,
        },
    }
    cases = []
    cases.append(("合格标定", check_calibration(good)["ok"], True))

    unfilled = json.loads(json.dumps(good))
    unfilled["_status"] = "unfilled"
    cases.append(("未填状态被拒绝", check_calibration(unfilled)["ok"], False))

    bad_cam = json.loads(json.dumps(good))
    bad_cam["camera_extrinsics"]["reprojection_rmse_px"] = 9.0
    cases.append(("超阈值重投影被拒绝", check_calibration(bad_cam)["ok"], False))

    bad_table = json.loads(json.dumps(good))
    bad_table["table"]["residual_rms_mm"] = 4.0
    cases.append(("超阈值桌面残差被拒绝", check_calibration(bad_table)["ok"], False))

    bad_base = json.loads(json.dumps(good))
    bad_base["base_alignment"]["rotation_world_from_base"] = (
        np.diag([1.0, 1.0, -1.0]).tolist())
    cases.append(("镜像基座旋转被拒绝", check_calibration(bad_base)["ok"], False))

    ok = True
    for name, got, want in cases:
        passed = got is want
        ok = ok and passed
        print(f"  {'OK ' if passed else 'FAIL'} {name}（got={got}, want={want}）")
    print("[calibration_check selftest] " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_selftest())
