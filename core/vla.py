# -*- coding: utf-8 -*-
"""VLA 指令解析：把自然语言指令转成结构化 intent。

本模块是"文本输入 → 机械臂动作"的唯一入口，目标是：
  1) **零依赖**：默认只用标准库，真机/仿真都能跑
  2) **可扩展**：规则 parser 覆盖常见说法，复杂指令可替换成 LLM
  3) **不侵入执行层**：输出 dict 格式，上层 demo_grasp.py 原有的
     `cmd = target_tool_type` / `cmd = "reset"` 逻辑不需要改

## 输出格式

parse_command(text) 返回：
  {"action": "grasp", "target": "scalpel"}        # 抓某个工具
  {"action": "grasp", "target": "scalpel", "count": 3}  # 抓某个工具 N 次
  {"action": "reset"}                              # 重置场景
  {"action": "stop"}                               # 紧急停止
  {"action": "list"}                               # 列出已识别器械
  {"action": "unknown", "raw": "..."}              # 解析失败

## 规则覆盖

规则 parser（默认，立即可用）支持：
  工具中文名 / 英文名 / 口语化缩写
  动作关键字（抓/取/拿/抓取/抓起/grasp/pickup）
  重置/退出/停止

## 可选：LLM 解析

复杂指令如"先抓手术刀再抓止血钳，然后重置"、"帮我抓绿色的那个"、
"抓取离我最近的工具"，可以让 LLM 来规划。用法：
  1) 设环境变量 VLA_PARSER=llm
  2) 设 VLA_API_KEY（兼容 OpenAI 格式）
  3) 设 VLA_MODEL（默认 deepseek-chat，便宜好用）
  4) 设 VLA_BASE_URL（默认 https://api.deepseek.com/v1）

不满足以上条件时，parse_command() 自动回退到规则 parser。
"""
import os
import re

# ---------------------------------------------------------------------------
# 工具名称映射：各种写法 → 系统内部名
# ---------------------------------------------------------------------------
# key 全小写、去空格、去标点，方便做统一匹配
_TOOL_ALIASES = {
    # 手术刀
    "scalpel":         "scalpel",
    "手术刀":            "scalpel",
    "手术刀片":          "scalpel",
    "刀柄":             "scalpel",
    "刀":               "scalpel",
    "刀片":             "scalpel",
    "手术刀":            "scalpel",
    # 止血钳
    "hemostat":        "hemostat",
    "止血钳":            "hemostat",
    "止血器":            "hemostat",
    "血管钳":            "hemostat",
    "持针器":            "hemostat",   # 持针器外观类似止血钳
    "针持":             "hemostat",
    "钳":               "hemostat",
    "止血":             "hemostat",
    # 镊子
    "forceps":         "forceps",
    "镊子":             "forceps",
    "组织镊":            "forceps",
    "解剖镊":            "forceps",
    "眼科镊":            "forceps",
    "镊":               "forceps",
}

# 动作关键字
_GRASP_KEYS = (
    "抓取", "抓起", "抓起一个", "抓", "取下", "取一个", "取", "拿取", "拿起", "拿",
    "grasp", "grab", "pickup", "pick", "take", "fetch",
)
_RESET_KEYS = (
    "重置", "复位", "重新摆放", "清空", "恢复", "reset",
)
_STOP_KEYS = (
    "停止", "停下", "停", "紧急停止", "急停", "stop", "halt", "estop",
)
_LIST_KEYS = (
    "列出", "识别", "看看", "有什么", "有哪些", "检测", "list", "detect",
)


# ---------------------------------------------------------------------------
# 预处理
# ---------------------------------------------------------------------------
def _normalize(text):
    """统一成小写、去空格/标点的纯文本，方便正则匹配。"""
    t = text.lower().strip()
    # 全角转半角（常见中文输入法习惯）
    _FULL2HALF = str.maketrans(
        "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ０１２３４５６７８９，。！？；：、",
        "abcdefghijklmnopqrstuvwxyz0123456789,.!?;:_"
    )
    t = t.translate(_FULL2HALF)
    # 去掉空格和常见标点
    t = re.sub(r"[\s,.;:!?，。！？；：、_]+", "", t)
    return t


def _match_tool(text_norm):
    """在规范化文本里找匹配的工具名，返回内部工具名或 None。"""
    # 优先匹配长串（"止血钳" > "钳"），避免短词优先截胡
    sorted_aliases = sorted(_TOOL_ALIASES.items(), key=lambda kv: len(kv[0]), reverse=True)
    for alias, canonical in sorted_aliases:
        if alias in text_norm:
            return canonical
    return None


# ---------------------------------------------------------------------------
# 规则 parser（默认，立即可用）
# ---------------------------------------------------------------------------
def parse_rule(text):
    """纯规则解析。覆盖绝大多数日常说法。"""
    tn = _normalize(text)

    # -- 重置/停止/列表：独立动作，不需要目标工具 --
    for kw in _STOP_KEYS:
        if kw in tn:
            return {"action": "stop"}
    for kw in _RESET_KEYS:
        if kw in tn:
            return {"action": "reset"}
    for kw in _LIST_KEYS:
        if kw in tn:
            return {"action": "list"}

    # -- 抓工具：需要同时有动作关键字 + 工具名 --
    has_grasp_kw = any(kw in tn for kw in _GRASP_KEYS)
    tool = _match_tool(tn)

    # 单独输入工具名（"手术刀"）也视为抓取意图
    if tool and (has_grasp_kw or not any(
            any(kw in tn for kw in group) for group in [_RESET_KEYS, _STOP_KEYS, _LIST_KEYS])):
        # 尝试提取重复次数："抓手术刀3次"/"手术刀三次"
        m = re.search(r"(\d+)[次遍回]?", tn)
        count = int(m.group(1)) if m else None
        intent = {"action": "grasp", "target": tool}
        if count and count > 1:
            intent["count"] = min(count, 10)   # 防误输入 999
        return intent

    return {"action": "unknown", "raw": text}


# ---------------------------------------------------------------------------
# LLM parser（可选，复杂指令才走）
# ---------------------------------------------------------------------------
def parse_llm(text):
    """用轻量 LLM 解析复杂指令。未配置 API 时返回 None，上层自动回退规则 parser。"""
    api_key = os.environ.get("VLA_API_KEY")
    if not api_key:
        return None

    base_url = os.environ.get("VLA_BASE_URL", "https://api.deepseek.com/v1")
    model = os.environ.get("VLA_MODEL", "deepseek-chat")

    try:
        import requests
    except ImportError:
        return None

    system = (
        "你是一个机械臂指令解析器。用户输入中文/英文指令，你输出 JSON。\n"
        "允许的 action：grasp(抓取工具) / reset(重置场景) / stop(紧急停止) / list(列出已识别器械)。\n"
        "grasp 必须带 target 字段，值只能是 scalpel / hemostat / forceps 之一。\n"
        "可能还有 count 字段（整数）表示重复次数。\n"
        "只输出 JSON，不要解释，不要 markdown。\n"
        f"可用工具名：{list(_TOOL_ALIASES.keys())}"
    )

    try:
        resp = requests.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}",
                     "Content-Type": "application/json"},
            json={
                "model": model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": text},
                ],
                "response_format": {"type": "json_object"},
            },
            timeout=8,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        import json
        intent = json.loads(content)
        # 做简单校验
        if intent.get("action") in ("grasp",) and intent.get("target") not in (
                "scalpel", "hemostat", "forceps"):
            return None
        return intent
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 统一入口
# ---------------------------------------------------------------------------
def parse_command(text):
    """解析一条自然语言指令，返回结构化 intent dict。

    默认规则 parser；设 VLA_PARSER=llm + API Key 时优先走 LLM（LLM 失败自动回退规则）。
    """
    if not text or not text.strip():
        return {"action": "unknown", "raw": text or ""}

    parser = os.environ.get("VLA_PARSER", "rule").lower()

    if parser == "llm":
        result = parse_llm(text)
        if result is not None:
            return result

    # 规则 parser 永远作为兜底
    return parse_rule(text)


# ---------------------------------------------------------------------------
# intent → 原 demo_grasp.py 接口的桥接
# ---------------------------------------------------------------------------
def intent_to_cmd(intent):
    """把 parse_command() 的输出转换成 demo_grasp.py 主循环已有的 cmd 格式。

    demo_grasp.py 主循环处理：
        cmd == "reset"          → 重置场景
        cmd in ["scalpel", ...] → 选工具 + 自动抓取（按 G）
    所以这里把更丰富的 intent 压缩成这两种之一；count/stop/list 由主循环单独处理。
    """
    action = intent.get("action")
    if action == "reset":
        return "reset"
    if action == "grasp":
        target = intent.get("target")
        if target in ("scalpel", "hemostat", "forceps"):
            return target
    # stop / list / unknown 都返回 None，上层主循环自己处理
    return None
