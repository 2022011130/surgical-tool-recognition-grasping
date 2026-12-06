# -*- coding: utf-8 -*-
"""可选的离线语音输入，以及语音/文本指令融合。

默认只启用文本路径。设 ``SPEECH_ENABLE=1`` 后，录音使用可选的
``sounddevice``，识别使用可选的 ``faster-whisper``；两者均在实际调用时
才导入。模型以 ``local_files_only=True`` 加载，只使用本地文件或缓存，
不会自动下载。

``record()`` / ``transcribe()`` 成功时返回 ``{"ok": True, ...}``，未启用、
缺依赖、无麦克风或识别失败时返回 ``{"ok": False, "error": "..."}``。
测试和上层集成可分别注入 ``recorder(seconds)`` 与 faster-whisper 兼容的
``model``，不需要真实麦克风或模型。

只做融合/解析自测（不会录音，也不会加载模型）::

    python -m core.speech --text "抓手术刀" --voice "抓取手术刀"
"""
import argparse
import json
import os
from dataclasses import dataclass
from functools import lru_cache

from core import vla


@dataclass(frozen=True)
class SpeechConfig:
    """语音配置；``device`` 默认 CPU，避免隐式选择不可用的 GPU。"""

    enabled: bool = False
    model: str = "small"
    device: str = "cpu"
    language: str = "zh"
    seconds: float = 4.0

    @classmethod
    def from_env(cls):
        raw_enabled = os.environ.get("SPEECH_ENABLE", "0").strip().lower()
        raw_seconds = os.environ.get("SPEECH_SECONDS", "4").strip()
        try:
            seconds = float(raw_seconds)
            if seconds <= 0:
                raise ValueError("seconds must be positive")
        except ValueError:
            seconds = 4.0
        return cls(
            enabled=raw_enabled in ("1", "true", "yes", "on"),
            model=os.environ.get("SPEECH_MODEL", "small").strip() or "small",
            device=os.environ.get("SPEECH_DEVICE", "cpu").strip() or "cpu",
            language=os.environ.get("SPEECH_LANGUAGE", "zh").strip() or "zh",
            seconds=seconds,
        )


def _failure(message):
    return {"ok": False, "error": message}


def record(config=None, recorder=None):
    """录制单声道 16 kHz 音频，返回 ``{"ok": True, "audio": audio}``。

    ``recorder`` 是接收秒数并返回音频的可调用对象。未注入时才导入
    sounddevice；设备打开/读取异常会转成明确的失败结果。
    """
    cfg = config or SpeechConfig.from_env()
    if not cfg.enabled:
        return _failure("语音未启用（SPEECH_ENABLE=0）")

    if recorder is None:
        try:
            import sounddevice as sd
        except (ImportError, OSError) as exc:
            return _failure(f"录音不可用：未安装或无法加载 sounddevice（{exc}）")

        def recorder(seconds):
            audio = sd.rec(int(seconds * 16000), samplerate=16000,
                           channels=1, dtype="float32")
            sd.wait()
            return audio.reshape(-1)

    try:
        audio = recorder(cfg.seconds)
    except Exception as exc:
        return _failure(f"录音不可用：麦克风打开或读取失败（{exc}）")
    if audio is None:
        return _failure("录音不可用：麦克风未返回音频")
    return {"ok": True, "audio": audio, "error": ""}


def validate_local_model_path(model_path):
    """返回已存在的 faster-whisper 本地模型目录，绝不解析模型名或下载。"""
    try:
        raw_path = os.fspath(model_path)
    except TypeError as exc:
        raise ValueError("本地 faster-whisper 模型路径必须是字符串或 PathLike") from exc
    if not raw_path.strip():
        raise ValueError("本地 faster-whisper 模型路径不能为空")
    full_path = os.path.abspath(os.path.expanduser(raw_path))
    if not os.path.exists(full_path):
        raise FileNotFoundError(
            f"本地 faster-whisper 模型目录不存在：{full_path}；不会自动下载")
    if not os.path.isdir(full_path):
        raise ValueError(f"本地 faster-whisper 模型路径不是目录：{full_path}")
    return full_path


@lru_cache(maxsize=2)
def _load_model(model_name, device):
    model_path = validate_local_model_path(model_name)
    # local_files_only 是第二道边界，只加载已校验的本地目录。
    from faster_whisper import WhisperModel
    return WhisperModel(model_path, device=device, local_files_only=True)


def transcribe(audio, config=None, model=None):
    """识别音频，返回 ``{"ok": True, "text": text}`` 或失败结果。

    ``model`` 可注入 faster-whisper 兼容对象，其 ``transcribe`` 返回
    ``(segments, info)``。未注入时仅加载本地 faster-whisper 模型。
    """
    cfg = config or SpeechConfig.from_env()
    if not cfg.enabled:
        return _failure("语音未启用（SPEECH_ENABLE=0）")

    try:
        recognizer = model or _load_model(cfg.model, cfg.device)
    except ImportError as exc:
        return _failure(f"语音识别不可用：缺少 faster-whisper（{exc}）")
    except Exception as exc:
        return _failure(
            f"语音识别不可用：本地模型 {cfg.model!r} 加载失败（{exc}）；"
            "请预先准备模型，程序不会自动下载")

    try:
        segments, _info = recognizer.transcribe(audio, language=cfg.language)
        text = "".join(getattr(segment, "text", "") for segment in segments).strip()
    except Exception as exc:
        return _failure(f"语音识别失败（{exc}）")
    return {"ok": True, "text": text, "error": ""}


def _parse_offline(text):
    # 不走 VLA_PARSER=llm，保证语音融合和 CLI 自测始终离线。
    return vla.parse_rule(text or "")


def fuse_text_voice(text, voice):
    """融合文本和语音识别文本，返回可安全消费的文本命令。

    返回字段：
      ``text``               可执行的原始文本命令；冲突时为 None
      ``intent``             本地规则解析结果；冲突时为 None
      ``source``             text / voice / text+voice / none / conflict
      ``needs_confirmation`` 目标冲突时为 True，调用方必须先确认

    文本非空时优先使用文本，文本为空才回退到语音。唯一例外是两边都
    明确解析出不同的器械目标：此时不静默选择任何一边。目标一致时仍
    采用原文本命令，不拼接两句文本。
    """
    text = (text or "").strip()
    voice = (voice or "").strip()
    if not text and not voice:
        return {"status": "empty", "text": "", "intent": _parse_offline(""),
                "source": "none", "needs_confirmation": False}

    text_intent = _parse_offline(text) if text else None
    voice_intent = _parse_offline(voice) if voice else None
    text_target = text_intent.get("target") if text_intent else None
    voice_target = voice_intent.get("target") if voice_intent else None
    if text and voice and text_target and voice_target and text_target != voice_target:
        return {
            "status": "needs_confirmation",
            "text": None,
            "intent": None,
            "source": "conflict",
            "needs_confirmation": True,
            "reason": (f"文本目标 {text_target!r} 与语音目标 "
                       f"{voice_target!r} 冲突，请明确选择文本或语音"),
            "text_command": text,
            "voice_command": voice,
            "text_intent": text_intent,
            "voice_intent": voice_intent,
        }

    if text:
        source = "text+voice" if voice and text_target and text_target == voice_target else "text"
        return {"status": "ok", "text": text, "intent": text_intent,
                "source": source, "needs_confirmation": False}
    return {"status": "ok", "text": voice, "intent": voice_intent,
            "source": "voice", "needs_confirmation": False}


class ConflictConfirmation:
    """目标冲突的一次性确认会话；无关回答不执行，关闭后不可重放。"""

    _TEXT_CHOICES = frozenset((
        "文本", "选择文本", "使用文本", "按文本", "按文本执行", "以文本为准", "text",
    ))
    _VOICE_CHOICES = frozenset((
        "语音", "选择语音", "使用语音", "按语音", "按语音执行", "以语音为准", "voice",
    ))
    _CANCEL_CHOICES = frozenset((
        "取消", "取消操作", "算了", "不用了", "都不执行", "cancel",
    ))

    def __init__(self, conflict):
        if not isinstance(conflict, dict) or conflict.get("status") != "needs_confirmation":
            raise ValueError("确认会话必须由目标冲突结果创建")
        for field in ("text_command", "voice_command", "text_intent", "voice_intent"):
            if field not in conflict:
                raise ValueError(f"目标冲突结果缺少 {field}")
        self._conflict = conflict
        self.state = "pending"

    def _closed_result(self, status, reason):
        return {"status": status, "text": None, "intent": None,
                "source": "conflict", "needs_confirmation": False,
                "executable": False, "state": self.state, "reason": reason}

    def submit(self, answer):
        """提交二次回答；只有精确的文本/语音选择会返回 executable=True。"""
        if self.state == "resolved":
            return self._closed_result("closed", "确认已完成，不能重复执行")
        if self.state == "cancelled":
            return self._closed_result("cancelled", "操作已取消")
        normalized = vla.normalize(answer or "")
        if normalized in self._CANCEL_CHOICES:
            self.state = "cancelled"
            return self._closed_result("cancelled", "用户取消，未执行任何冲突命令")
        text_selected = normalized in self._TEXT_CHOICES
        voice_selected = normalized in self._VOICE_CHOICES
        if text_selected == voice_selected:
            return self._closed_pending("未明确选择文本或语音，保持等待且不执行")
        source = "text" if text_selected else "voice"
        self.state = "resolved"
        intent = dict(self._conflict[f"{source}_intent"])
        return {
            "status": "ok",
            "text": self._conflict[f"{source}_command"],
            "intent": intent,
            "source": source,
            "confirmed_source": source,
            "needs_confirmation": False,
            "executable": intent.get("action") != "unknown",
            "state": self.state,
        }

    def _closed_pending(self, reason):
        return {"status": "needs_confirmation", "text": None, "intent": None,
                "source": "conflict", "needs_confirmation": True,
                "executable": False, "state": self.state, "reason": reason}


def main(argv=None):
    parser = argparse.ArgumentParser(description="离线语音/文本融合与规则解析自测")
    parser.add_argument("--text", default="", help="文本输入")
    parser.add_argument("--voice", default="", help="已识别的语音文本；不会启动麦克风")
    args = parser.parse_args(argv)
    result = fuse_text_voice(args.text, args.voice)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
