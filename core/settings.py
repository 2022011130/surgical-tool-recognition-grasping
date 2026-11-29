# -*- coding: utf-8 -*-
"""环境变量读取与取值校验（抓取 / BC 相关常量）。

此前 demo_grasp 顶层散落大量 `os.environ.get(...)` + `float/int(...)`，非法值会在
import 中途抛裸 `ValueError`/`TypeError`，难以定位是哪个变量。本模块统一读取，
并在取值非法时给出变量名；默认值与历史语义保持不变：

- `env_bool`：未设置返回 default；已设置时按历史写法 `!= "0"` 判真；
- `env_float` / `env_int`：未设置返回 default；非法值抛 ConfigError（明确变量名）；
- `env_list`：逗号分隔、去空白、丢空项（与 `set(t.strip() ... if t.strip())` 等价）。
"""
import os


class ConfigError(ValueError):
    """环境变量取值非法。"""


def env_str(name, default=""):
    value = os.environ.get(name)
    return default if value is None else value


def env_bool(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return value != "0"


def env_float(name, default):
    value = os.environ.get(name)
    if value is None:
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"环境变量 {name}={value!r} 需要浮点数") from None


def env_int(name, default):
    value = os.environ.get(name)
    if value is None:
        return int(default)
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ConfigError(f"环境变量 {name}={value!r} 需要整数") from None


def env_list(name, default=""):
    value = os.environ.get(name)
    raw = default if value is None else value
    return [item.strip() for item in raw.split(",") if item.strip()]
