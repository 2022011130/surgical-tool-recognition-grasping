# -*- coding: utf-8 -*-
"""类别注册表：一切以 config/tools.json 为准。

加载/校验/查询接口。其他模块从这里取类别、颜色提示、抓取段，
不再硬编码 "scalpel"/"hemostat"/"forceps" 字面量。

用法：
  from core.tool_registry import REGISTRY, reload_registry
  REGISTRY.classes()           # [{id, key, name_cn, ...}, ...]
  REGISTRY.class_ids()         # {"background": 0, "scalpel": 1, ...}
  REGISTRY.enabled_keys()      # ["scalpel", "hemostat", "forceps"]
  REGISTRY.by_key("scalpel")   # dict 或 None
  REGISTRY.classes_for_segnet() # N_CLASS + CLASS_NAMES 构造
"""
import json
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(_ROOT, "config", "tools.json")

# 兼容旧硬编码的内置回退（tools.json 缺失时用）
_LEGACY_CLASSES = [
    {"id": 1, "key": "scalpel", "name_cn": "手术刀", "enabled": True,
     "geometry": {"length": 0.170, "width": 0.010, "height": 0.005, "mass": 0.025},
     "grasp": {"segments": [{"t0": 0.50, "t1": 0.82, "width": 0.010}], "close_scale": 1.0},
     "color_hint": {"hsv_lo": [0, 0, 55], "hsv_hi": [180, 45, 255]},
     "weights": "data/seg_net/seg_net_b.pt"},
    {"id": 2, "key": "hemostat", "name_cn": "止血钳", "enabled": True,
     "geometry": {"length": 0.179, "width": 0.008, "height": 0.007, "mass": 0.035},
     "grasp": {"segments": [{"t0": 0.12, "t1": 0.40, "width": 0.008},
                            {"t0": 0.55, "t1": 0.75, "width": 0.008}], "close_scale": 1.0},
     "color_hint": {"hsv_lo": [100, 60, 40], "hsv_hi": [130, 255, 255]},
     "weights": "data/seg_net/seg_net_b.pt"},
    {"id": 3, "key": "forceps", "name_cn": "镊子", "enabled": True,
     "geometry": {"length": 0.176, "width": 0.011, "height": 0.004, "mass": 0.025},
     "grasp": {"segments": [{"t0": 0.30, "t1": 0.70, "width": 0.011}], "close_scale": 1.0},
     "color_hint": {"hsv_lo": [18, 45, 70], "hsv_hi": [50, 225, 255]},
     "weights": "data/seg_net/seg_net_b.pt"},
]


# 只用于"启用评审"的临时开关：逗号分隔的类 key，只影响仿真抓取矩阵的可用类
# （spawn / 颜色分割 / VLA 白名单），不改写 config/tools.json，也不影响分割网络
# 的类别维度（n_class/class_names/class_keys 始终按真实 enabled 计算）。
# 例：GRASP_REVIEW_ENABLE=scissors 临时把剪刀纳入评审，跑完即失效。
REVIEW_ENABLE_ENV = "GRASP_REVIEW_ENABLE"


def _review_enabled_keys():
    raw = os.environ.get(REVIEW_ENABLE_ENV, "")
    return {k.strip() for k in raw.split(",") if k.strip()}


def _validate(data):
    """校验注册表数据：id 唯一、key 合法、字段完整。"""
    classes = data.get("classes", [])
    if not classes:
        raise ValueError("tools.json 至少需要一个 class")
    ids_seen, keys_seen = set(), set()
    for i, c in enumerate(classes):
        for req in ("id", "key", "name_cn", "enabled", "geometry"):
            if req not in c:
                raise ValueError(f"classes[{i}] 缺少字段 {req}")
        cid = c["id"]
        if not isinstance(cid, int) or cid < 1:
            raise ValueError(f"classes[{i}].id 必须是 >= 1 的整数，实际 {cid}")
        if cid in ids_seen:
            raise ValueError(f"classes[{i}].id={cid} 与已有条目重复")
        ids_seen.add(cid)
        key = c["key"]
        if not isinstance(key, str) or not key.isidentifier():
            raise ValueError(f"classes[{i}].key={key!r} 必须是合法 Python 标识符")
        if key in keys_seen:
            raise ValueError(f"classes[{i}].key={key} 与已有条目重复")
        keys_seen.add(key)
        geo = c["geometry"]
        for req in ("length", "width", "height"):
            if req not in geo:
                raise ValueError(f"classes[{i}].geometry 缺少 {req}")


class Registry:
    """类别注册表访问入口。"""

    def __init__(self, path=None):
        self._path = path or DEFAULT_PATH
        self._data = None
        self._classes = None
        self._class_ids = None
        self.reload()

    def reload(self, path=None):
        """重新加载配置文件。"""
        if path:
            self._path = path
        if os.path.exists(self._path):
            with open(self._path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            _validate(raw)
            self._data = raw
            self._classes = list(raw["classes"])
        else:
            # 回退：使用内置默认值（与旧硬编码兼容）
            self._data = {"version": 2, "classes": _LEGACY_CLASSES}
            self._classes = list(_LEGACY_CLASSES)
        self._class_ids = self._build_class_ids()
        return self

    def _build_class_ids(self):
        mapping = {"background": 0}
        for c in self._classes:
            mapping[c["key"]] = c["id"]
        return mapping

    # ---- 基础查询 ----

    @property
    def path(self):
        return self._path

    def all_classes(self):
        """全部已注册的类（含 enabled=false 的禁用类）。"""
        return list(self._classes)

    def classes(self, enabled_only=True, review=True):
        """返回启用的类列表 [{id, key, name_cn, ...}, ...]（按 id 排序）。

        review=True 时把 GRASP_REVIEW_ENABLE 里的暂存类也视为启用（仅评审用）。
        """
        keys = _review_enabled_keys() if (enabled_only and review) else set()
        out = [c for c in self._classes
               if (True if not enabled_only
                   else (bool(c.get("enabled", True)) or c["key"] in keys))]
        out.sort(key=lambda c: c["id"])
        return out

    def enabled_keys(self, review=True):
        """启用的类 key 列表（用于白名单校验等）。"""
        return [c["key"] for c in self.classes(True, review=review)]

    def by_key(self, key):
        """按 key 查一个类；返回 dict 或 None。"""
        for c in self._classes:
            if c["key"] == key:
                return c
        return None

    def by_id(self, cid):
        """按 id 查一个类；返回 dict 或 None。"""
        for c in self._classes:
            if c["id"] == cid:
                return c
        return None

    def class_ids(self):
        """返回 {"background": 0, "scalpel": 1, "hemostat": 2, ...}。"""
        return dict(self._class_ids)

    # ---- 分割网络相关 ----

    def n_class(self, enabled_only=True):
        """分割网络输出类别数（= 背景 + 启用的器械数）。

        评审开关不改变分割网络维度：权重按真实 enabled 训练，扩类必须重训。
        """
        return 1 + len(self.classes(enabled_only, review=False))

    def class_names(self, enabled_only=True):
        """分割网络的 CLASS_NAMES 元组：("背景", "手术刀", ...)。"""
        return ("背景",) + tuple(c["name_cn"]
                                 for c in self.classes(enabled_only, review=False))

    def class_keys(self, enabled_only=True):
        """分割网络的类别 key 元组：("background", "scalpel", ...)。"""
        return ("background",) + tuple(c["key"]
                                       for c in self.classes(enabled_only, review=False))

    # ---- 颜色路径 ----

    def color_hints(self, enabled_only=True, review=True):
        """返回 [(key, lo, hi), ...] 形式的颜色提示（用于颜色分割）。
        无 color_hint 的类会被跳过（颜色阈值无法匹配时不浪费时间）。"""
        out = []
        for c in self.classes(enabled_only, review=review):
            hint = c.get("color_hint")
            if not hint:
                continue
            lo = tuple(hint.get("hsv_lo", ()))
            hi = tuple(hint.get("hsv_hi", ()))
            if len(lo) == 3 and len(hi) == 3:
                out.append((c["key"], tuple(lo), tuple(hi)))
        return out

    # ---- 工具方法 ----

    def __contains__(self, key):
        return self.by_key(key) is not None

    def __len__(self):
        return len(self._classes)

    def __repr__(self):
        enabled = self.enabled_keys()
        return f"Registry(path={self._path!r}, enabled={enabled})"


# 模块级单例
REGISTRY = Registry()


def reload_registry(path=None):
    """显式重新加载注册表（配置文件改后调用）。"""
    REGISTRY.reload(path)
    return REGISTRY
