# -*- coding: utf-8 -*-
"""语音模块离线测试：不访问麦克风、模型文件或网络。"""
import argparse
import builtins
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import speech


class TestSpeechConfig(unittest.TestCase):
    def test_defaults(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            cfg = speech.SpeechConfig.from_env()
        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.model, "small")
        self.assertEqual(cfg.device, "cpu")
        self.assertEqual(cfg.language, "zh")
        self.assertEqual(cfg.seconds, 4.0)

    def test_environment_overrides(self):
        env = {"SPEECH_ENABLE": "1", "SPEECH_MODEL": "base",
               "SPEECH_DEVICE": "cuda", "SPEECH_LANGUAGE": "zh",
               "SPEECH_SECONDS": "2.5"}
        with mock.patch.dict(os.environ, env, clear=True):
            cfg = speech.SpeechConfig.from_env()
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.model, "base")
        self.assertEqual(cfg.device, "cuda")
        self.assertEqual(cfg.language, "zh")
        self.assertEqual(cfg.seconds, 2.5)

    def test_invalid_seconds_falls_back(self):
        with mock.patch.dict(os.environ, {"SPEECH_SECONDS": "bad"}, clear=True):
            self.assertEqual(speech.SpeechConfig.from_env().seconds, 4.0)


class TestFusion(unittest.TestCase):
    def test_text_has_priority(self):
        result = speech.fuse_text_voice("抓手术刀", "停止")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["text"], "抓手术刀")
        self.assertEqual(result["source"], "text")
        self.assertEqual(result["intent"]["target"], "scalpel")
        self.assertFalse(result["needs_confirmation"])

    def test_empty_text_falls_back_to_voice(self):
        result = speech.fuse_text_voice("  ", "抓取止血钳")
        self.assertEqual(result["text"], "抓取止血钳")
        self.assertEqual(result["source"], "voice")
        self.assertEqual(result["intent"]["target"], "hemostat")

    def test_conflicting_targets_need_confirmation(self):
        result = speech.fuse_text_voice("抓手术刀", "拿镊子")
        self.assertEqual(result["status"], "needs_confirmation")
        self.assertTrue(result["needs_confirmation"])
        self.assertIsNone(result["text"])
        self.assertIsNone(result["intent"])
        self.assertEqual(result["text_intent"]["target"], "scalpel")
        self.assertEqual(result["voice_intent"]["target"], "forceps")

    def test_same_normalized_target_uses_text_command(self):
        result = speech.fuse_text_voice("抓 手术刀。", "grasp scalpel")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["text"], "抓 手术刀。")
        self.assertEqual(result["source"], "text+voice")
        self.assertEqual(result["intent"]["target"], "scalpel")

    def test_both_empty_is_not_a_command(self):
        result = speech.fuse_text_voice(None, " ")
        self.assertEqual(result["status"], "empty")
        self.assertEqual(result["text"], "")
        self.assertEqual(result["intent"]["action"], "unknown")


class TestSpeechIO(unittest.TestCase):
    def setUp(self):
        self.cfg = speech.SpeechConfig(enabled=True)
        speech._load_model.cache_clear()

    def tearDown(self):
        speech._load_model.cache_clear()

    def test_disabled_does_not_import_optional_dependencies(self):
        imports = []
        real_import = builtins.__import__

        def checked_import(name, *args, **kwargs):
            if name in ("faster_whisper", "sounddevice"):
                imports.append(name)
                raise AssertionError(f"禁用时不应导入 {name}")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=checked_import):
            recorded = speech.record(speech.SpeechConfig())
            transcribed = speech.transcribe(object(), speech.SpeechConfig())
        self.assertFalse(recorded["ok"])
        self.assertFalse(transcribed["ok"])
        self.assertIn("SPEECH_ENABLE", recorded["error"])
        self.assertEqual(imports, [])

    def test_record_uses_injected_recorder(self):
        audio = object()
        recorder = mock.Mock(return_value=audio)
        result = speech.record(self.cfg, recorder=recorder)
        self.assertTrue(result["ok"])
        self.assertIs(result["audio"], audio)
        recorder.assert_called_once_with(4.0)

    def test_record_reports_microphone_failure(self):
        recorder = mock.Mock(side_effect=RuntimeError("no input device"))
        result = speech.record(self.cfg, recorder=recorder)
        self.assertFalse(result["ok"])
        self.assertIn("麦克风", result["error"])
        self.assertIn("no input device", result["error"])

    def test_transcribe_uses_injected_model(self):
        segments = [argparse.Namespace(text=" 抓"), argparse.Namespace(text="手术刀")]
        model = mock.Mock()
        model.transcribe.return_value = (iter(segments), object())
        audio = object()
        result = speech.transcribe(audio, self.cfg, model=model)
        self.assertTrue(result["ok"])
        self.assertEqual(result["text"], "抓手术刀")
        model.transcribe.assert_called_once_with(audio, language="zh")

    def test_model_is_loaded_without_downloads(self):
        module = types.ModuleType("faster_whisper")
        model = mock.Mock()
        model.transcribe.return_value = (iter(()), object())
        module.WhisperModel = mock.Mock(return_value=model)
        with tempfile.TemporaryDirectory() as model_dir:
            cfg = speech.SpeechConfig(enabled=True, model=model_dir)
            with mock.patch.dict(sys.modules, {"faster_whisper": module}):
                result = speech.transcribe(object(), cfg)
        self.assertTrue(result["ok"])
        module.WhisperModel.assert_called_once_with(
            os.path.abspath(model_dir), device="cpu", local_files_only=True)

    def test_missing_local_model_is_clear_failure(self):
        module = types.ModuleType("faster_whisper")
        module.WhisperModel = mock.Mock(side_effect=OSError("not cached"))
        with tempfile.TemporaryDirectory() as model_dir:
            cfg = speech.SpeechConfig(enabled=True, model=model_dir)
            with mock.patch.dict(sys.modules, {"faster_whisper": module}):
                result = speech.transcribe(object(), cfg)
        self.assertFalse(result["ok"])
        self.assertIn("本地模型", result["error"])
        self.assertIn("不会自动下载", result["error"])

    def test_nonexistent_model_path_fails_before_loading(self):
        module = types.ModuleType("faster_whisper")
        module.WhisperModel = mock.Mock()
        missing = os.path.join(os.path.dirname(__file__), "no_such_whisper_model")
        cfg = speech.SpeechConfig(enabled=True, model=missing)
        with mock.patch.dict(sys.modules, {"faster_whisper": module}):
            result = speech.transcribe(object(), cfg)
        self.assertFalse(result["ok"])
        self.assertIn("模型目录不存在", result["error"])
        self.assertIn("不会自动下载", result["error"])
        module.WhisperModel.assert_not_called()


class TestSpeechCli(unittest.TestCase):
    def test_cli_only_fuses_and_parses(self):
        output = io.StringIO()
        with mock.patch.object(speech, "record", side_effect=AssertionError("不应录音")), \
                mock.patch.object(speech, "transcribe", side_effect=AssertionError("不应识别")), \
                contextlib.redirect_stdout(output):
            rc = speech.main(["--text", "抓手术刀", "--voice", "抓手术刀"])
        self.assertEqual(rc, 0)
        result = json.loads(output.getvalue())
        self.assertEqual(result["text"], "抓手术刀")
        self.assertEqual(result["intent"]["target"], "scalpel")


if __name__ == "__main__":
    unittest.main()
