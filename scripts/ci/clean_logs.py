#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""按日期清理 logs/ 下的运行产物（回归日志、视频帧、临时目录）。

logs/ 已被 .gitignore 排除，可随时重建；本脚本只处理 logs/，不动其他目录。
默认删除修改时间早于 keep-days 的文件，并清理因此变空的子目录。

用法：
  python scripts/ci/clean_logs.py --dry-run          # 只统计与列出，不删除
  python scripts/ci/clean_logs.py --keep-days 7 --dry-run
  python scripts/ci/clean_logs.py --keep-days 7      # 实际删除
"""
import argparse
import os
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_LOGS = os.path.join(_ROOT, "logs")


def _fmt(nbytes):
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1024 or unit == "GB":
            return f"{nbytes:.1f}{unit}" if unit != "B" else f"{nbytes}B"
        nbytes /= 1024.0


def main():
    ap = argparse.ArgumentParser(description="清理 logs/ 下超过保留期的产物")
    ap.add_argument("--keep-days", type=int, default=14, help="保留最近 N 天（默认 14）")
    ap.add_argument("--dry-run", action="store_true", help="只统计不删除")
    ap.add_argument("--max-list", type=int, default=30, help="最多列出多少条（默认 30）")
    args = ap.parse_args()

    if not os.path.isdir(_LOGS):
        print(f"[clean_logs] 目录不存在，跳过：{_LOGS}")
        return 0
    cutoff = time.time() - max(0, args.keep_days) * 86400

    old_files, total = [], 0
    for dirpath, _dirs, names in os.walk(_LOGS):
        for name in names:
            path = os.path.join(dirpath, name)
            try:
                mtime = os.path.getmtime(path)
                size = os.path.getsize(path)
            except OSError:
                continue
            if mtime < cutoff:
                old_files.append((path, size, mtime))
                total += size

    action = "将删除" if args.dry_run else "删除"
    print(f"[clean_logs] 根目录={_LOGS}  保留={args.keep_days} 天  "
          f"候选文件={len(old_files)}  合计={_fmt(total)}")
    for path, size, mtime in sorted(old_files, key=lambda x: x[2])[:max(0, args.max_list)]:
        rel = os.path.relpath(path, _ROOT)
        print(f"  {time.strftime('%Y-%m-%d', time.localtime(mtime))}  "
              f"{_fmt(size):>8}  {rel}")
    if len(old_files) > args.max_list:
        print(f"  ... 其余 {len(old_files) - args.max_list} 个文件未列出")

    if args.dry_run:
        print(f"[clean_logs] dry-run：{action} {len(old_files)} 个文件 / {_fmt(total)}；"
              "去掉 --dry-run 才会实际删除")
        return 0

    removed, freed = 0, 0
    for path, size, _mtime in old_files:
        try:
            os.remove(path)
            removed += 1
            freed += size
        except OSError as exc:
            print(f"[warn] 删除失败 {path}: {exc}")
    # 自底向上清理空目录（保留 logs/ 本身）
    for dirpath, _dirs, _names in os.walk(_LOGS, topdown=False):
        if os.path.normpath(dirpath) == os.path.normpath(_LOGS):
            continue
        try:
            if not os.listdir(dirpath):
                os.rmdir(dirpath)
        except OSError:
            pass
    print(f"[clean_logs] 已删除 {removed} 个文件，释放 {_fmt(freed)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
