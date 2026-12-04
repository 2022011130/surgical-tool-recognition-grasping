#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""本地 CI 守门脚本：语法编译 -> 单测 -> pyflakes -> 1 条种子端到端冒烟。

仓库远程是 GitCode 镜像，GitHub Actions 不会实际执行，因此 CI 以本脚本为准。
任何一步失败即退出（非零），可直接接到提交前检查或发布流程。

用法：
  python scripts/ci/check.py                # 全量：compile + 167 单测 + pyflakes + 标定自检 + e2e
  python scripts/ci/check.py --skip-e2e     # 快速：不跑仿真抓取（约数十秒）
  python scripts/ci/check.py --e2e-timeout 240
"""
import argparse
import os
import py_compile
import subprocess
import sys
import tempfile
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# 不参与检查的目录：运行产物、归档、缓存与外部数据
_SKIP_DIRS = {
    "__pycache__", "venv", "env",
    "archive", "trial_run", "logs", "videos", "data", "real_data", "docs",
}


def _sources():
    """返回仓库内的 Python 源文件（排除运行产物、虚拟环境与归档目录）。"""
    for dirpath, dirs, names in os.walk(_ROOT):
        dirs[:] = sorted(d for d in dirs
                         if d not in _SKIP_DIRS and not d.startswith("."))
        for name in sorted(names):
            if name.endswith(".py"):
                yield os.path.join(dirpath, name)


def _run(cmd, timeout=None):
    print("+ " + " ".join(cmd), flush=True)
    try:
        proc = subprocess.run(cmd, cwd=_ROOT, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"[FAIL] 超时（{timeout}s）", flush=True)
        return 1, ""
    if proc.stdout:
        print(proc.stdout, end="", flush=True)
    if proc.stderr:
        print(proc.stderr, end="", flush=True)
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def step_compile():
    files = list(_sources())
    errors = []
    for path in files:
        try:
            py_compile.compile(path, doraise=True)
        except py_compile.PyCompileError as exc:
            errors.append(str(exc))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        print(f"[FAIL] 语法编译失败 {len(errors)}/{len(files)}", flush=True)
        return False
    print(f"[OK] 语法编译通过（{len(files)} 个文件）", flush=True)
    return True


def step_unittest():
    code, out = _run([sys.executable, "-m", "unittest", "discover", "-s", "tests"])
    if code != 0:
        print("[FAIL] 单元测试未通过", flush=True)
        return False
    # unittest 的汇总在 stderr，向上找不到统一格式时不强求
    print("[OK] 单元测试通过", flush=True)
    return True


def step_pyflakes():
    files = list(_sources())
    code, out = _run([sys.executable, "-m", "pyflakes", *files])
    if code != 0:
        print("[FAIL] pyflakes 发现问题", flush=True)
        return False
    print(f"[OK] pyflakes 通过（{len(files)} 个文件）", flush=True)
    return True


def step_calibration():
    """离线标定数学自检（合成数据；不连相机/机械臂）。"""
    cmd = [sys.executable, os.path.join(_ROOT, "scripts", "real", "calib_selftest.py")]
    code, _out = _run(cmd, timeout=180)
    if code != 0:
        print("[FAIL] 标定数学自检未通过", flush=True)
        return False
    print("[OK] 标定数学自检通过", flush=True)
    return True


def step_e2e(timeout):
    """固定 seed 的纯物理抓取冒烟：只认 [验收结果] PURE_PHYSICAL。"""
    cmd = [sys.executable, os.path.join(_ROOT, "scripts", "sim", "diag_e2e.py"),
           "--pure-only", "--tools", "scalpel", "--repeat", "1",
           "--seed-base", "0", "--timeout", str(timeout)]
    # 现场 camera.json 是真机外参，不能污染仿真回归；空 JSON 会合并为内置默认值。
    with tempfile.TemporaryDirectory(prefix="piper-ci-camera-") as td:
        camera_path = os.path.join(td, "camera.json")
        with open(camera_path, "w", encoding="utf-8") as f:
            f.write("{}")
        old_camera = os.environ.get("CAMERA_CONFIG")
        os.environ["CAMERA_CONFIG"] = camera_path
        try:
            code, out = _run(cmd, timeout=timeout + 120)
        finally:
            if old_camera is None:
                os.environ.pop("CAMERA_CONFIG", None)
            else:
                os.environ["CAMERA_CONFIG"] = old_camera
    if code != 0 or "PURE_PHYSICAL" not in out:
        print("[FAIL] 端到端冒烟未得到 PURE_PHYSICAL", flush=True)
        return False
    print("[OK] 端到端冒烟通过（scalpel seed0，PURE_PHYSICAL）", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser(description="本地 CI：compile + unittest + pyflakes + e2e")
    ap.add_argument("--skip-e2e", action="store_true", help="跳过仿真端到端冒烟")
    ap.add_argument("--e2e-timeout", type=int, default=180, help="单次抓取超时秒数")
    args = ap.parse_args()

    steps = [("语法编译", step_compile), ("单元测试", step_unittest),
             ("pyflakes", step_pyflakes), ("标定自检", step_calibration)]
    if not args.skip_e2e:
        steps.append(("端到端冒烟", lambda: step_e2e(args.e2e_timeout)))

    started = time.time()
    for name, fn in steps:
        print(f"\n===== {name} =====", flush=True)
        t0 = time.time()
        if not fn():
            print(f"\n[CI FAIL] 步骤「{name}」失败，耗时 {time.time() - t0:.1f}s", flush=True)
            return 1
        print(f"[{name}] {time.time() - t0:.1f}s", flush=True)
    print(f"\n[CI PASS] 全部 {len(steps)} 步通过，总耗时 {time.time() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
