# -*- coding: utf-8 -*-
"""阶段级 JSON 日志：为 demo_grasp.py 抓取流程提供结构化打点能力。

设计目标：零侵入 —— demo_grasp.py 只需在关键位置调用 `run_logger.phase("xxx")`
和 `run_logger.data(k=v)`，就会自动写出一行 JSON，包含时间戳、阶段名、KV 数据。

默认关闭；设 GRASP_JSON_LOG=1 生效，自动落盘到 real_data/logs/run_*.jsonl。
"""
import json
import os
import time
import uuid


class RunLogger:
    """阶段级 JSONL 日志。支持 phase → data → phase_end 三段式记录。

    用法：
        logger = RunLogger()
        if logger.enabled:
            logger.phase("approach")
            logger.data(target="scalpel", tool_width=0.012)
            logger.data(ik_ms=45)
            logger.phase_end()
    """

    def __init__(self, enabled=None, path=None):
        if enabled is None:
            enabled = os.environ.get("GRASP_JSON_LOG", "0") == "1"
        self.enabled = bool(enabled)
        self._phase = None
        self._phase_start = None
        self._entries = []   # 缓存当前阶段的 data 项
        self._session_id = uuid.uuid4().hex[:8]

        if self.enabled:
            if path is None:
                log_dir = os.path.join(os.path.dirname(__file__),
                                       "..", "real_data", "logs")
                os.makedirs(log_dir, exist_ok=True)
                ts = time.strftime("%Y%m%d_%H%M%S")
                path = os.path.join(log_dir, f"run_{ts}_{self._session_id}.jsonl")
            self._path = path
            self._file = open(path, "a", encoding="utf-8")
            self._emit("session_start", {"session_id": self._session_id})

    # ---- 核心 API ----

    def phase(self, name, **kwargs):
        """进入新阶段；上一个阶段若未闭合会先强制 close。"""
        if not self.enabled:
            return
        if self._phase is not None:
            self.phase_end()
        self._phase = name
        self._phase_start = time.time()
        self._entries = []
        if kwargs:
            self.data(**kwargs)

    def data(self, **kwargs):
        """向当前阶段追加一个 KV 数据项。"""
        if not self.enabled or self._phase is None:
            return
        self._entries.append({"ts": time.time(), **kwargs})

    def phase_end(self, result=None, **kwargs):
        """闭合当前阶段，写出一行 JSON 记录。"""
        if not self.enabled or self._phase is None:
            return
        row = {
            "session_id": self._session_id,
            "phase": self._phase,
            "start": self._phase_start,
            "end": time.time(),
            "dt_ms": int((time.time() - self._phase_start) * 1000),
            "result": result,
            "entries": self._entries[:],
        }
        row.update(kwargs)
        self._emit("phase", row)
        self._phase = None
        self._phase_start = None
        self._entries = []

    def event(self, name, **kwargs):
        """独立事件（不属于任何阶段）。"""
        if not self.enabled:
            return
        self._emit("event", {"name": name, **kwargs})

    def close(self, **kwargs):
        """收尾 session。"""
        if not self.enabled:
            return
        if self._phase is not None:
            self.phase_end()
        self._emit("session_end", kwargs)
        if self._file:
            try:
                self._file.close()
            except Exception:
                pass
            self._file = None

    # ---- 内部 ----

    def _emit(self, kind, payload):
        row = {"ts": time.time(), "kind": kind, **payload}
        try:
            line = json.dumps(row, ensure_ascii=False, default=str)
        except TypeError:
            # numpy 数组等不可序列化对象 → 转 str
            line = json.dumps(row, ensure_ascii=False, default=repr)
        if self._file:
            self._file.write(line + "\n")
            self._file.flush()


# ---- 单例入口（demo_grasp.py 主循环用）----
_DEFAULT_LOGGER = None


def get_run_logger():
    """全局单例，demo_grasp.py 里直接拿。"""
    global _DEFAULT_LOGGER
    if _DEFAULT_LOGGER is None:
        _DEFAULT_LOGGER = RunLogger()
    return _DEFAULT_LOGGER
