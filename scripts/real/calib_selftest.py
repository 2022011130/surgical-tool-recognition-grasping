#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""标定数学自检：四个求解器 + 端到端变换链 + 阈值判据，全部用合成数据。

不连接相机/机械臂，只验证"给定正确的点对，能否解出正确的外参/平面/对齐"，
以及"未标定/超阈值是否会被拒绝"。真机上标定前先跑本脚本，可排除公式与
坐标系约定问题（把现场问题收敛到数据采集环节）。

用法：
    python scripts/real/calib_selftest.py
"""
import os
import subprocess
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_STEPS = [
    ("相机外参（SVD / DLT-PnP）", ["scripts/real/calib_camera_extrinsics.py", "--selftest"]),
    ("桌面平面（鲁棒拟合）", ["scripts/real/calib_table_plane.py", "--selftest"]),
    ("基座对齐（SVD 刚体）", ["scripts/real/calib_base_alignment.py", "--selftest"]),
    ("端到端变换链（像素→基座）", ["core/calibration_chain.py"]),
    ("标定阈值判据（fail-closed）", ["scripts/real/check_calibration.py", "--selftest"]),
]


def main():
    print("=" * 60)
    print("  标定数学自检（合成数据，不连接任何硬件）")
    print("=" * 60)
    failed = []
    for name, argv in _STEPS:
        print(f"\n--- {name} ---")
        proc = subprocess.run([sys.executable, *argv], cwd=_ROOT,
                              capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        out = (proc.stdout or "") + (proc.stderr or "")
        print(out, end="" if out.endswith("\n") else "\n")
        if proc.returncode != 0:
            failed.append(name)

    print("\n" + "=" * 60)
    if failed:
        print(f"  FAIL：{len(failed)} 项未通过 -> {failed}")
        return 1
    print(f"  PASS：{len(_STEPS)} 项全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
