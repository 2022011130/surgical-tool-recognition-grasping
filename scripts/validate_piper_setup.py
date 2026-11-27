# -*- coding: utf-8 -*-
"""薄 wrapper — 真机自检的主实现已集中到 real_data/validate_piper_setup.py。

保留此文件只为 scripts/ 下原有调用路径不变。
实际逻辑全部在 real_data/ 版本中；那里是真机实操工具文件夹。
"""
import os
import runpy
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)
_MAIN = os.path.join(_PROJECT_ROOT, "real_data", "validate_piper_setup.py")


if __name__ == "__main__":
    # 用 runpy 执行主脚本，让 __name__ == "__main__" 正常触发
    sys.path.insert(0, _PROJECT_ROOT)
    runpy.run_path(_MAIN, run_name="__main__")
