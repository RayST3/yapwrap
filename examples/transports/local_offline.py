"""Fully local voice loop: sherpa-onnx STT + Kyutai Pocket TTS, no API keys.
Run: uv run python -m examples.transports.local_offline

Install: pip install "yapwrap[sherpa,kyutai,silero,local]"
Download the NVIDIA Nemotron streaming model (cased, punctuated English, ~440 MB)
and point SHERPA_MODEL_DIR at the extracted folder (PowerShell):

    curl.exe -L -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25.tar.bz2
    tar -xjf sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25.tar.bz2
    $env:SHERPA_MODEL_DIR = "$PWD\\sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25"

The 80/160/560/1120ms variants trade latency for accuracy (160ms is a good
start; 560ms is more accurate; the docs demo 560ms). The multilingual
"nemotron-3.5-asr-streaming-0.6b-*" builds (2026-06-11) load the same way
(language is auto-detected). Docs:
https://k2-fsa.github.io/sherpa/onnx/nemo/nemotron-streaming.html
Override file names with SHERPA_ENCODER, SHERPA_DECODER and SHERPA_JOINER if
yours differ.
Swap EchoAgent for any agent to get a real assistant.
"""

import asyncio
import os
from collections.abc import AsyncIterator
from pathlib import Path

from yapwrap import AgentEvent, BaseAgent, YapWrap
from yapwrap.stt import SherpaOnnxSTT
from yapwrap.tts import KyutaiTTS
from yapwrap.vad import SileroVAD


class EchoAgent(BaseAgent):
    async def respond(self, text: str) -> AsyncIterator[AgentEvent]:
        yield AgentEvent.text(f"You said: {text}.")


def find(model_dir: Path, env: str, prefix: str) -> str:
    if os.getenv(env):
        return os.environ[env]
    matches = sorted(model_dir.glob(f"{prefix}*.onnx"), key=lambda p: "int8" not in p.name)
    if not matches:
        raise FileNotFoundError(f"No {prefix}*.onnx in {model_dir}; set {env}.")
    return str(matches[0])


async def main():
    model_dir = Path(os.environ["SHERPA_MODEL_DIR"])
    yapper = YapWrap(
        agent=EchoAgent(),
        stt=SherpaOnnxSTT(
            tokens=str(model_dir / "tokens.txt"),
            encoder=find(model_dir, "SHERPA_ENCODER", "encoder"),
            decoder=find(model_dir, "SHERPA_DECODER", "decoder"),
            joiner=find(model_dir, "SHERPA_JOINER", "joiner"),
        ),
        tts=KyutaiTTS(voice=os.getenv("KYUTAI_VOICE", "anna")),
        vad=SileroVAD(),
    )
    await yapper.startlocal()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nSession ended.")
