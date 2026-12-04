#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""真机标定预检：三份标定是否填全、残差是否在阈值内（fail-closed）。

检查内容（config/calibration.json）：
  1. `_status == done`
  2. 相机外参：rotation 3x3（det=-1）、translation、内参、重投影 RMSE/max
  3. 桌面平面：table_height、残差 RMS、倾角、内点比例
  4. 基座对齐：world_from_base / base_from_world 至少完整一对，RMS/max

退出码：0 = 通过；1 = 有阻塞项。未通过时真机入口会拒绝运行（除非显式降级）。

用法：
    python scripts/real/check_calibration.py
    python scripts/real/check_calibration.py --config config/calibration.json --json logs/calib_check.json
    python scripts/real/check_calibration.py --selftest
"""
import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core import calibration_check as cc


def _fmt(value, unit=""):
    return "未填" if value is None else f"{value:.2f}{unit}"


def main(argv=None):
    ap = argparse.ArgumentParser(description="真机标定完整性与残差预检")
    ap.add_argument("--config", default=cc.DEFAULT_PATH,
                    help="标定文件（默认 config/calibration.json）")
    ap.add_argument("--json", default=None, help="把检查结果写成 JSON")
    ap.add_argument("--camera-rmse-px", type=float,
                    default=cc.DEFAULT_THRESHOLDS["camera_rmse_px"])
    ap.add_argument("--camera-max-px", type=float,
                    default=cc.DEFAULT_THRESHOLDS["camera_max_px"])
    ap.add_argument("--table-rms-mm", type=float,
                    default=cc.DEFAULT_THRESHOLDS["table_rms_mm"])
    ap.add_argument("--table-tilt-deg", type=float,
                    default=cc.DEFAULT_THRESHOLDS["table_tilt_deg"])
    ap.add_argument("--table-inlier-ratio", type=float,
                    default=cc.DEFAULT_THRESHOLDS["table_inlier_ratio"])
    ap.add_argument("--base-rms-mm", type=float,
                    default=cc.DEFAULT_THRESHOLDS["base_rms_mm"])
    ap.add_argument("--base-max-mm", type=float,
                    default=cc.DEFAULT_THRESHOLDS["base_max_mm"])
    ap.add_argument("--selftest", action="store_true", help="用合成标定自检阈值逻辑")
    args = ap.parse_args(argv)

    if args.selftest:
        return cc._selftest()

    th = {
        "camera_rmse_px": args.camera_rmse_px,
        "camera_max_px": args.camera_max_px,
        "table_rms_mm": args.table_rms_mm,
        "table_tilt_deg": args.table_tilt_deg,
        "table_inlier_ratio": args.table_inlier_ratio,
        "base_rms_mm": args.base_rms_mm,
        "base_max_mm": args.base_max_mm,
    }
    print(f"[标定检查] 文件: {os.path.abspath(args.config)}")
    result = cc.check_calibration_file(args.config, thresholds=th)
    m = result["metrics"]
    if "status" in m:
        print(f"[标定检查] _status = {m.get('status') or '(空)'}")
    if "camera_rmse_px" in m:
        print(f"[标定检查] 相机重投影 RMSE={_fmt(m.get('camera_rmse_px'), 'px')}  "
              f"max={_fmt(m.get('camera_max_px'), 'px')}  "
              f"内参 fx={_fmt(m.get('camera_fx'))} fy={_fmt(m.get('camera_fy'))}")
    if "table_height" in m:
        print(f"[标定检查] 桌面 z={_fmt(m.get('table_height'), 'm')}  "
              f"残差 RMS={_fmt(m.get('table_rms_mm'), 'mm')}  "
              f"倾角={_fmt(m.get('table_tilt_deg'), '°')}  "
              f"内点={_fmt(m.get('table_inlier_ratio'))}")
    if "base_rms_mm" in m:
        print(f"[标定检查] 基座 RMS={_fmt(m.get('base_rms_mm'), 'mm')}  "
              f"max={_fmt(m.get('base_max_mm'), 'mm')}")

    for msg in result["warnings"]:
        print(f"  ⚠️  {msg}")
    for msg in result["errors"]:
        print(f"  ❌  {msg}")

    if result["ok"]:
        print("[标定检查] PASS：三份标定完整且残差在阈值内，真机入口允许运行")
    else:
        print(f"[标定检查] FAIL：{len(result['errors'])} 项阻塞，先修标定再上真机")

    if args.json:
        import json
        out = os.path.abspath(args.json)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"config": os.path.abspath(args.config),
                       "thresholds": th, **result}, f, ensure_ascii=False, indent=2)
        print(f"[标定检查] 结果已写入 {args.json}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
