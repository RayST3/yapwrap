r"""Voice web-search assistant: Telegram TinyASR (sherpa-onnx) + Silero VAD + Kyutai TTS.

Install:
    uv sync --extra sherpa --extra kyutai --extra silero --extra local
    uv pip install ddgs

Download the English TinyASR ONNX model into this repo (PowerShell):
    uvx --from huggingface_hub hf download csukuangfj/sherpa-onnx-tiny-asr-zipformer-en-int8 --local-dir tmp\tinyasr-en-int8

Optional local LLM (if switching LLM = OLLAMA below):
    ollama pull qwen3:0.6b

Run:
    python cookbook/tinyasr_offline/assistant.py
"""

import asyncio
import os
from collections.abc import AsyncIterator
from pathlib import Path

from ddgs import DDGS
from yapwrap import AgentEvent, BaseAgent, YapWrap
from yapwrap.agents import CallableAgent
from yapwrap.demo import DemoAgent
from yapwrap.stt import SherpaOnnxSTT
from yapwrap.tts import KyutaiTTS
from yapwrap.vad import SileroVAD

# ---------------------------------------------------------------------------
# ASR model path (inside this repo)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / "tmp" / "tinyasr-en-int8"

# ---------------------------------------------------------------------------
# LLM choices — change LLM = ... below to swap providers or use echo mode
# ---------------------------------------------------------------------------
GEMINI = dict(
    base_url="https://generativelanguage.googleapis.com/v1beta/openai",
    api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"),
    model="gemini-flash-lite-latest",
)
OLLAMA = dict(
    base_url="http://127.0.0.1:11434/v1",
    api_key="ollama",
    model="qwen3:0.6b",
)
LLAMACPP = dict(
    base_url="http://127.0.0.1:8080/v1",
    api_key="local",
    model="unsloth/Qwen3.5-4B-GGUF:Q4_K_M",
)
OPENAI = dict(
    base_url="https://api.openai.com/v1",
    api_key=os.getenv("OPENAI_API_KEY"),
    model="gpt-4o-mini",
)
LLM = GEMINI  # OLLAMA, LLAMACPP, GEMINI, OPENAI, or None for echo mode

INSTRUCTIONS = (
    "You are a friendly voice assistant with web search. "
    "Use web_search for current events, facts, or anything you are unsure about. "
    "Give short, natural spoken answers in at most two sentences. Avoid markdown."
)


def web_search(query: str) -> str:
    """Search the web for current information."""
    with DDGS() as ddgs:
        results = ddgs.text(query, max_results=5)
    return "\n".join(f"{r['title']}: {r['body']}" for r in results) or "No results."


class EchoAgent(BaseAgent):
    async def respond(self, text: str) -> AsyncIterator[AgentEvent]:
        yield AgentEvent.text(f"You said: {text}")


def find_onnx(model_dir: Path, name: str) -> str:
    int8 = model_dir / f"{name}.int8.onnx"
    return str(int8 if int8.exists() else model_dir / f"{name}.onnx")


async def main() -> None:
    if not MODEL_DIR.exists():
        raise SystemExit(
            f"TinyASR model not found at {MODEL_DIR}\n"
            "Download it with:\n"
            r"  uvx --from huggingface_hub hf download csukuangfj/sherpa-onnx-tiny-asr-zipformer-en-int8 --local-dir tmp\tinyasr-en-int8"
        )

    if LLM is None:
        agent = EchoAgent()
        print(f"TinyASR ({MODEL_DIR.name}) | EchoAgent")
    else:
        if not LLM["api_key"]:
            raise SystemExit(
                f"Missing API key for {LLM['model']} ({LLM['base_url']}). "
                "Set the env var or change LLM = OLLAMA / LLAMACPP / None at the top of assistant.py."
            )
        demo = DemoAgent(
            **LLM,
            instructions=INSTRUCTIONS,
            tools=[web_search],
        )
        agent = CallableAgent(demo.respond)
        print(f"TinyASR ({MODEL_DIR.name}) | {demo.model} @ {demo.base_url} + web_search")

    stt = SherpaOnnxSTT(
        tokens=str(MODEL_DIR / "tokens.txt"),
        encoder=find_onnx(MODEL_DIR, "encoder"),
        decoder=find_onnx(MODEL_DIR, "decoder"),
        joiner=find_onnx(MODEL_DIR, "joiner"),
        streaming=False,
        num_threads=4,
    )
    tts = KyutaiTTS(voice=os.getenv("KYUTAI_VOICE", "alba"))
    vad = SileroVAD()

    print("Loading STT, TTS, and VAD models...", flush=True)
    await asyncio.gather(
        asyncio.to_thread(stt._load),
        asyncio.to_thread(tts._load),
    )
    await asyncio.to_thread(vad._ensure_loaded)

    yapper = YapWrap(
        agent=agent,
        stt=stt,
        tts=tts,
        vad=vad,
        continue_on_error=True,
    )
    await yapper.startlocal()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nSession ended.")
