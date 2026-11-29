# -*- coding: utf-8 -*-
"""机读输出契约：`[验收结果]` / `[策略验收]` 的唯一出口。

`eval_policy.py`、`diag_e2e.py`、`grasp_seed_sweep.py` 都按这些标签做正则解析，
输出格式是对外契约。此前 6 处 print 分散在 demo_grasp / grasp_pipeline /
policy_rollout，改格式需要三处同步；这里集中标签与格式化，输出逐字节不变。

调用方只传内容，不加前缀/缩进；需要缩进的由本模块统一加。
"""
RESULT_TAG = "[验收结果]"
POLICY_TAG = "[策略验收]"
_INDENT = "  "


def emit_result(body):
    """`  [验收结果] <body>`（抓取阶段/安全停机等，带两空格缩进）。"""
    print(f"{_INDENT}{RESULT_TAG} {body}")


def emit_result_plain(body):
    """`[验收结果] <body>`（无缩进，用于提前中止）。"""
    print(f"{RESULT_TAG} {body}")


def early_fail(reason):
    """`[验收结果] FAIL (提前中止: <reason>)`。"""
    emit_result_plain(f"FAIL (提前中止: {reason})")


def safety_stop(err):
    """`  [验收结果] FAIL (安全停机: <err>)`。"""
    emit_result(f"FAIL (安全停机: {err})")


def aborted():
    """`  [验收结果] ABORTED（用户中止，不计入抓取结果）`。"""
    emit_result("ABORTED（用户中止，不计入抓取结果）")


def acceptance(tag, outcome, force_closure, final_slipped, used_constraint):
    """`  [验收结果] <tag> (<outcome>)  力闭合=... 打滑=... 约束=是/否`。"""
    emit_result(f"{tag} ({outcome})  力闭合={force_closure} 打滑={final_slipped} "
                f"约束={'是' if used_constraint else '否'}")


def policy_result(lifted, lift, force_closure, target):
    """`  [策略验收] SUCCESS|FAIL  lift=<mm>mm 力闭合=... target=...`。"""
    print(f"{_INDENT}{POLICY_TAG} {'SUCCESS' if lifted else 'FAIL'}  "
          f"lift={lift * 1000:.0f}mm 力闭合={force_closure} target={target}")
