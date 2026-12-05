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


@lru_cache(maxsize=2)
def _load_model(model_name, device):
    # local_files_only 是关键安全边界：模型不存在时报错，绝不联网下载。
    from faster_whisper import WhisperModel
    return WhisperModel(model_name, device=device, local_files_only=True)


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
                       f"{voice_target!r} 冲突，请确认后重试"),
            "text_intent": text_intent,
            "voice_intent": voice_intent,
        }

    if text:
        source = "text+voice" if voice and text_target and text_target == voice_target else "text"
        return {"status": "ok", "text": text, "intent": text_intent,
                "source": source, "needs_confirmation": False}
    return {"status": "ok", "text": voice, "intent": voice_intent,
            "source": "voice", "needs_confirmation": False}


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
