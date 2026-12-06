# -*- coding: utf-8 -*-
"""语音/文本清单离线验收入口；transcript_fixture 不代表 ASR 精度。"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core import speech, speech_offline  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description="预录音频/文本转写清单离线验收")
    parser.add_argument("--manifest", required=True, help="version=1 的验收清单 JSON")
    parser.add_argument("--model", help="本地 faster-whisper 模型目录；录音模式必须存在")
    parser.add_argument("--output", help="可选报告输出 JSON，父目录须已存在")
    args = parser.parse_args(argv)
    config = speech.SpeechConfig.from_env()
    if args.model:
        config = speech.SpeechConfig(
            enabled=True, model=args.model, device=config.device,
            language=config.language, seconds=config.seconds)
    try:
        report = speech_offline.evaluate_manifest(args.manifest, config=config)
        rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            output = os.path.abspath(args.output)
            if not os.path.isdir(os.path.dirname(output)):
                raise FileNotFoundError(f"报告输出目录不存在：{os.path.dirname(output)}")
            with open(output, "w", encoding="utf-8") as stream:
                stream.write(rendered + "\n")
    except (OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False),
              file=sys.stderr)
        return 2
    print(rendered)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
