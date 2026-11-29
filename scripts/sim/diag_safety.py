# -*- coding: utf-8 -*-
"""安全层验收：5 个 case 验证默认放行 + 4 种阈值触发。

每个 case 启动独立 demo_grasp 进程，清理所有 SAFETY_* 环境变量后再注入
目标 case 的阈值，避免父进程残留或前一个 case 污染。

Case 与判定逻辑：
  1. 默认关闭 — 无 SAFETY_*，期望正常抓取通过，不出现任何 [安全] 日志
  2. 末端高度硬停机 — SAFETY_Z_MIN=2.0，期望 FAIL (安全停机: 末端高度 ...)
  3. 关节速度硬停机 — SAFETY_MAX_JOINT_SPEED=0.1，期望 FAIL (安全停机: 关节速度 ...)
  4. 异常接触力硬停机 — SAFETY_MAX_CONTACT_FORCE=0.01，期望 FAIL (安全停机: 异常接触力 ...)
  5. 夹持力软限幅 — SAFETY_MAX_GRIP_FORCE=0.01，期望不完全停机 + 出现 [安全] 夹持力限幅

用法：
  python scripts/sim/diag_safety.py                    # 默认手术刀
  python scripts/sim/diag_safety.py --tool hemostat    # 指定器械
  python scripts/sim/diag_safety.py --timeout 120
"""
import argparse
import os
import subprocess
import sys

# --- 迁移后：确保项目根在 sys.path 内（直接运行 python scripts/xxx.py 时需要）
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

ALL_SAFETY_KEYS = ("SAFETY_ENABLE", "SAFETY_MAX_GRIP_FORCE",
                   "SAFETY_MAX_CONTACT_FORCE", "SAFETY_MAX_JOINT_SPEED",
                   "SAFETY_Z_MIN")


# ---------------- 每个 case 的定义与判定 ----------------

def _case_default_disabled(out):
    """Case 1: 默认关闭 — 期望正常验收标签 + 零安全日志。"""
    has_safety_log = "[安全]" in out
    has_result = "[验收结果]" in out
    if not has_result:
        return False, "未输出验收结果"
    if has_safety_log:
        return False, f"意外出现安全日志: {_safety_lines(out)}"
    return True, "无安全日志，正常验收"


def _case_hard_stop(out, keyword):
    """Case 2-4: 硬停机 — 期望 FAIL (安全停机: keyword ...)。"""
    tag = f"FAIL (安全停机"
    if tag not in out:
        return False, f"未出现硬停机标签 '{tag}'"
    # 进一步验证停机原因包含预期关键词
    for ln in out.splitlines():
        if tag in ln and keyword in ln:
            return True, ln.strip()
    return False, f"硬停机原因不含关键词 '{keyword}'"


def _case_grip_soft_limit(out):
    """Case 5: 夹持力软限幅 — 期望不完全停机 + 出现限幅日志。"""
    has_soft_limit = "[安全] 夹持力限幅" in out
    hard_stopped = "FAIL (安全停机" in out
    if hard_stopped:
        return False, "夹持力超限本应软限幅，却触发了硬停机"
    if not has_soft_limit:
        return False, "未出现 [安全] 夹持力限幅日志"
    return True, "软限幅触发，未终止抓取"


CASES = [
    ("默认关闭放行", {}, _case_default_disabled, "正常抓取 + 零安全日志"),
    ("末端高度硬停机",
     {"SAFETY_ENABLE": "1", "SAFETY_Z_MIN": "2.0"},
     lambda o: _case_hard_stop(o, "末端高度"),
     "FAIL (安全停机: 末端高度 ...)"),
    ("关节速度硬停机",
     {"SAFETY_ENABLE": "1", "SAFETY_MAX_JOINT_SPEED": "0.1"},
     lambda o: _case_hard_stop(o, "关节速度"),
     "FAIL (安全停机: 关节速度 ...)"),
    ("异常接触力硬停机",
     {"SAFETY_ENABLE": "1", "SAFETY_MAX_CONTACT_FORCE": "0.01"},
     lambda o: _case_hard_stop(o, "异常接触力"),
     "FAIL (安全停机: 异常接触力 ...)"),
    ("夹持力软限幅",
     # case 4 已独立验证接触硬停机；这里隔离变量，只验证夹持力软限幅。
     {"SAFETY_ENABLE": "1", "SAFETY_MAX_GRIP_FORCE": "0.01",
      "SAFETY_MAX_CONTACT_FORCE": "1000000"},
     _case_grip_soft_limit,
     "夹持力超限但不完全停机 + [安全] 夹持力限幅日志"),
]


def _safety_lines(out):
    return [ln.strip() for ln in out.splitlines() if "[安全]" in ln]


# ---------------- 进程启动 ----------------

def run_case(python, script, tool, extra_env, timeout, seed=None):
    """启动一个 demo_grasp 进程，清理所有 SAFETY_* 后再注入目标阈值。"""
    env = os.environ.copy()
    # 先清干净所有 SAFETY_*，避免父进程或前一个 case 残留
    for k in ALL_SAFETY_KEYS:
        env.pop(k, None)
    env.update(extra_env)

    env["GRASP_SOURCE"] = "network"
    env["AUTO_GRASP"] = "1"
    env["TARGET_TOOL"] = tool
    env["GRASP_ALLOW_CONSTRAINT"] = "0"   # 验收级：禁用兜底约束
    env["PERCEPTION_DEBUG"] = "1"
    if seed is not None:
        env["GRASP_SEED"] = str(seed)
    try:
        proc = subprocess.run([python, script], env=env,
                              cwd=os.path.dirname(script),
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=timeout)
        out = (proc.stdout or "") + (proc.stderr or "")
    except subprocess.TimeoutExpired as e:
        out = ((e.stdout or "") if isinstance(e.stdout, str) else "") + \
              ((e.stderr or "") if isinstance(e.stderr, str) else "")
        return None, "超时", out
    return proc.returncode, "", out


# ---------------- 主流程 ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", default="scalpel",
                    choices=["scalpel", "hemostat", "forceps"],
                    help="每次 case 用哪个器械（默认 scalpel）")
    ap.add_argument("--timeout", type=int, default=120, help="单 case 超时秒数")
    args = ap.parse_args()

    python = sys.executable
    _ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    script = os.path.join(_ROOT, "demo_grasp.py")

    results = []
    for i, (name, extra_env, checker, expect) in enumerate(CASES, 1):
        print(f"\n--- [{i}/{len(CASES)}] {name} ---", flush=True)
        # case 4（异常接触力硬停机）依赖抓取时夹爪碰到桌面，固定 seed=3 确保每次都碰
        case_seed = 3 if i == 4 else None
        rc, err, out = run_case(python, script, args.tool, extra_env, args.timeout, seed=case_seed)
        if err:
            print(f"  ❌ 执行异常: {err}")
            # 打印最后几条有用的日志
            for ln in _safety_lines(out):
                print(f"     | {ln}")
            results.append((name, False, err))
            continue
        ok, detail = checker(out)
        status = "✅ PASS" if ok else "❌ FAIL"
        print(f"  {status}  期望: {expect}")
        print(f"       实际: {detail}")
        if not ok:
            # 失败时带几条安全相关日志便于定位
            safety_lines = _safety_lines(out)
            if safety_lines:
                for ln in safety_lines[-5:]:
                    print(f"       | {ln}")
            # 也把验收结果标签带出来
            for ln in out.splitlines():
                if "[验收结果]" in ln:
                    print(f"       | {ln.strip()}")
        results.append((name, ok, detail))

    # 汇总
    total = len(results)
    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\n{'=' * 46}")
    for name, ok, _ in results:
        mark = "✅" if ok else "❌"
        print(f"  {mark} {name}")
    print(f"{'-' * 46}")
    print(f"  通过 {passed}/{total}")
    ok = passed == total
    print(f"\n==> 安全层验收{'通过' if ok else '未通过'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
