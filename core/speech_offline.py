# -*- coding: utf-8 -*-
"""预录音频或文本转写清单的离线命令验收，不驱动机器人。"""
import json
import os
import time
from collections import Counter

from core import speech, vla

REQUIRED_TARGETS = ("scalpel", "hemostat", "forceps", "scissors")
REQUIRED_ACTIONS = ("grasp", "place", "reset", "stop")
_STATUSES = {"ok", "needs_confirmation", "cancelled", "closed", "error"}


def _existing_file(path, label):
    full_path = os.path.abspath(path)
    if not os.path.exists(full_path):
        raise FileNotFoundError(f"{label}不存在：{full_path}")
    if not os.path.isfile(full_path):
        raise ValueError(f"{label}路径不是文件：{full_path}")
    if os.path.getsize(full_path) == 0:
        raise ValueError(f"{label}为空：{full_path}")
    return full_path


def load_manifest(path):
    """读取清单并固定模式，音频路径相对清单位置解析。"""
    manifest_path = _existing_file(os.path.abspath(os.fspath(path)), "语音验收清单")
    try:
        with open(manifest_path, "r", encoding="utf-8") as stream:
            data = json.load(stream)
    except json.JSONDecodeError as exc:
        raise ValueError(f"语音验收清单 JSON 无效：{manifest_path}（{exc}）") from exc
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("语音验收清单必须为 object 且 version=1")
    conditions = data.get("conditions", {})
    if not isinstance(conditions, dict):
        raise ValueError("语音验收清单 conditions 必须是 object")
    mode = data.get("mode")
    if mode not in ("transcript_fixture", "recorded_audio"):
        raise ValueError("语音验收清单 mode 必须为 transcript_fixture 或 recorded_audio")
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("语音验收清单 cases 必须是非空数组")

    normalized_cases, ids = [], set()
    base_dir = os.path.dirname(manifest_path)
    for index, case in enumerate(cases):
        label = f"cases[{index}]"
        if not isinstance(case, dict):
            raise ValueError(f"{label} 必须是 object")
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"{label}.id 必须是非空字符串")
        if case_id in ids:
            raise ValueError(f"语音验收用例 id 重复：{case_id}")
        ids.add(case_id)
        item = dict(case)
        item["id"] = case_id.strip()
        if not isinstance(item.get("text", ""), str):
            raise ValueError(f"{label}.text 必须是字符串")
        item["text"] = item.get("text", "").strip()
        if "confirmation" in item and not isinstance(item["confirmation"], str):
            raise ValueError(f"{label}.confirmation 必须是字符串")
        for field in ("reference_text", "confirmation_reference_text"):
            if field in item and not isinstance(item[field], str):
                raise ValueError(f"{label}.{field} 必须是字符串；仅用于识别误差评估")

        if mode == "transcript_fixture":
            if "audio" in item or "confirmation_audio" in item:
                raise ValueError(f"{label}：transcript_fixture 不允许 audio/confirmation_audio 字段")
            voice = item.get("voice", item.get("transcript", ""))
            if not isinstance(voice, str):
                raise ValueError(f"{label}.voice 必须是字符串")
            item["voice"] = voice.strip()
            if not item["text"] and not item["voice"]:
                raise ValueError(f"{label} 的 text/voice 不能同时为空")
        else:
            if "voice" in item or "transcript" in item:
                raise ValueError(f"{label}：录音模式禁止把参考转写当作识别结果")
            if not item.get("reference_text", "").strip():
                raise ValueError(f"{label}.reference_text 不能为空；只用于计算识别误差，不参与识别")
            if "confirmation_audio" in item and not item.get("confirmation_reference_text", "").strip():
                raise ValueError(f"{label}.confirmation_reference_text 不能为空")
            if not isinstance(item.get("audio"), str) or not item["audio"].strip():
                raise ValueError(f"{label}.audio 必须是预录音频路径")
            if "confirmation" in item and "confirmation_audio" in item:
                raise ValueError(f"{label}：confirmation 与 confirmation_audio 只能二选一")
            for field in ("audio", "confirmation_audio"):
                if field not in item:
                    continue
                audio = item[field]
                if not isinstance(audio, str) or not audio.strip():
                    raise ValueError(f"{label}.{field} 必须是预录音频路径")
                audio = audio.strip()
                if not os.path.isabs(audio):
                    audio = os.path.join(base_dir, audio)
                item[field] = _existing_file(audio, f"{label} {field} 预录音频")

        expect = item.get("expect")
        if not isinstance(expect, dict):
            raise ValueError(f"{label}.expect 必须是 object")
        expected = dict(expect)
        expected.setdefault("status", "ok")
        if expected["status"] not in _STATUSES:
            raise ValueError(f"{label}.expect.status 无效：{expected['status']}")
        if expected["status"] == "ok":
            if not expected.get("action"):
                raise ValueError(f"{label}.expect 缺少 action")
            if expected["action"] == "grasp" and expected.get("target") not in REQUIRED_TARGETS:
                raise ValueError(f"{label}.expect.target 必须为四类器械之一")
        item["expect"] = expected
        normalized_cases.append(item)
    return {"version": 1, "mode": mode, "cases": normalized_cases,
            "conditions": conditions, "path": manifest_path}


def _enabled_config(config):
    if config is None:
        config = speech.SpeechConfig()
    return speech.SpeechConfig(
        enabled=True, model=config.model, device=config.device,
        language=config.language, seconds=config.seconds)


def _actual_result(case, mode, config, model):
    asr_text = None
    confirmation_asr_text = None
    if mode == "recorded_audio":
        recognized = speech.transcribe(case["audio"], config, model=model)
        if not recognized.get("ok"):
            return {"status": "error", "text": None, "intent": None,
                    "source": "voice", "needs_confirmation": False,
                    "executable": False, "asr_text": None,
                    "error": recognized.get("error", "语音识别失败")}
        asr_text = recognized.get("text", "").strip()
        voice = asr_text
    else:
        voice = case["voice"]
    result = dict(speech.fuse_text_voice(case["text"], voice))
    if result.get("needs_confirmation") and ("confirmation" in case or "confirmation_audio" in case):
        if "confirmation_audio" in case:
            recognized = speech.transcribe(case["confirmation_audio"], config, model=model)
            if not recognized.get("ok"):
                result = {"status": "error", "text": None, "intent": None,
                          "source": "conflict", "needs_confirmation": False,
                          "executable": False,
                          "error": recognized.get("error", "二次确认识别失败")}
            else:
                confirmation_asr_text = recognized.get("text", "").strip()
                result = speech.ConflictConfirmation(result).submit(confirmation_asr_text)
        else:
            result = speech.ConflictConfirmation(result).submit(case["confirmation"])
    intent = result.get("intent")
    result["executable"] = bool(
        result.get("status") == "ok" and intent
        and intent.get("action") not in (None, "unknown"))
    result["command"] = intent if result["executable"] else None
    result["asr_text"] = asr_text
    result["confirmation_asr_text"] = confirmation_asr_text
    return result


def _compare(expected, actual):
    errors = []
    for field in ("status", "source", "confirmed_source"):
        if field in expected and actual.get(field) != expected[field]:
            errors.append(f"{field}: 期望 {expected[field]!r}，实际 {actual.get(field)!r}")
    intent = actual.get("intent") or {}
    for field in ("action", "target", "count"):
        if field in expected and intent.get(field) != expected[field]:
            errors.append(f"intent.{field}: 期望 {expected[field]!r}，实际 {intent.get(field)!r}")
    expected_executable = expected.get(
        "executable", expected.get("status") == "ok" and bool(expected.get("action")))
    if actual.get("executable") != expected_executable:
        errors.append(f"executable: 期望 {expected_executable!r}，实际 {actual.get('executable')!r}")
    return errors


def _coverage(cases):
    targets = Counter(case["expect"].get("target") for case in cases
                      if case["expect"].get("target") in REQUIRED_TARGETS)
    actions = Counter(case["expect"].get("action") for case in cases
                      if case["expect"].get("action") in REQUIRED_ACTIONS)
    missing_targets = [key for key in REQUIRED_TARGETS if not targets[key]]
    missing_actions = [key for key in REQUIRED_ACTIONS if not actions[key]]
    return {
        "targets": {key: targets[key] for key in REQUIRED_TARGETS},
        "actions": {key: actions[key] for key in REQUIRED_ACTIONS},
        "missing_targets": missing_targets,
        "missing_actions": missing_actions,
        "ok": not missing_targets and not missing_actions,
    }


def _edit_distance(reference, actual):
    previous = list(range(len(actual) + 1))
    for i, left in enumerate(reference, 1):
        current = [i]
        for j, right in enumerate(actual, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def _recorded_metrics(rows):
    errors = characters = 0
    for row in rows:
        for reference_key, actual_key in (("reference_text", "asr_text"),
                                          ("confirmation_reference_text", "confirmation_asr_text")):
            reference = row.get(reference_key)
            if reference is None:
                continue
            reference = vla.normalize(reference)
            actual = vla.normalize(row["actual"].get(actual_key) or "")
            distance = _edit_distance(reference, actual)
            row["character_errors"] = row.get("character_errors", 0) + distance
            errors += distance
            characters += len(reference)
    latencies = sorted(row["seconds"] for row in rows)
    total = len(rows)
    return {
        "asr_accuracy": max(0.0, 1.0 - errors / characters) if characters else 0.0,
        "character_errors": errors,
        "reference_characters": characters,
        "command_accuracy": sum(row["passed"] for row in rows) / total if total else 0.0,
        "latency_seconds": {
            "total": sum(latencies),
            "mean": sum(latencies) / total if total else 0.0,
            "p95": latencies[max(0, int(0.95 * total) - 1)] if total else 0.0,
            "max": max(latencies) if latencies else 0.0,
            "note": "包含首条模型加载；逐条包含主命令及可选二次确认识别和规则执行",
        },
    }


def evaluate_manifest(path, config=None, model=None):
    """执行清单并返回可 JSON 序列化报告；model 仅供测试注入兼容对象。"""
    manifest = load_manifest(path)
    mode = manifest["mode"]
    model_path = None
    if mode == "recorded_audio":
        config = _enabled_config(config)
        model_path = speech.validate_local_model_path(config.model)

    results = []
    for case in manifest["cases"]:
        started = time.perf_counter()
        try:
            actual = _actual_result(case, mode, config, model)
            errors = _compare(case["expect"], actual)
        except Exception as exc:
            actual = {"status": "error", "executable": False, "command": None}
            errors = [f"用例执行失败：{exc}"]
        row = {"id": case["id"], "expected": case["expect"],
               "actual": actual, "errors": errors, "passed": not errors,
               "seconds": time.perf_counter() - started}
        for key in ("reference_text", "confirmation_reference_text"):
            if key in case:
                row[key] = case[key]
        results.append(row)
    passed = sum(item["passed"] for item in results)
    coverage = _coverage(manifest["cases"])
    fixture = mode == "transcript_fixture"
    report = {
        "report_type": "speech_offline_acceptance",
        "mode": mode,
        "transcript_fixture": fixture,
        "notice": ("transcript_fixture：仅验收转写后的规则、融合与确认逻辑，不代表 ASR 精度"
                   if fixture else
                   "recorded_audio：本地 faster-whisper 只读取预录音频；asr_accuracy 为规范化字符准确率，"
                   "command_accuracy 为端到端命令通过率"),
        "asr_accuracy": None,
        "model_path": model_path,
        "conditions": manifest.get("conditions", {}),
        "summary": {"total": len(results), "passed": passed,
                    "failed": len(results) - passed},
        "coverage": coverage,
        "cases": results,
        "ok": passed == len(results) and coverage["ok"],
    }
    if not fixture:
        report.update(_recorded_metrics(results))
    return report
