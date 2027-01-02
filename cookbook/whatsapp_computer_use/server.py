r"""WhatsApp voice computer-use agent: control Windows over a WhatsApp call.

Uses local sherpa-onnx STT + Silero VAD + Kyutai TTS + DemoAgent (via
CallableAgent) with Windows UIA desktop tools and ddgs web search.

Install:
    uv sync --extra whatsapp --extra sherpa --extra kyutai --extra silero
    uv pip install pywinauto ddgs

Download the default Nemotron streaming model into this repo (PowerShell):
    curl.exe -L -o tmp\nemotron.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25.tar.bz2
    tar -xjf tmp\nemotron.tar.bz2 -C tmp

Set WhatsApp env vars (see examples/whatsapp/README.md for Meta + ngrok setup):
    WHATSAPP_ACCESS_TOKEN, WHATSAPP_PHONE_NUMBER_ID, WHATSAPP_VERIFY_TOKEN,
    WHATSAPP_APP_SECRET, WHATSAPP_WEBHOOK_URL

Run:
    python cookbook/whatsapp_computer_use/server.py

Safety: WindowsTools really clicks, types, and opens/closes apps on your machine.
Only allow trusted callers and watch the machine while a call is active.
"""

import os
from pathlib import Path

from ddgs import DDGS
from windows_tools import WindowsTools
from yapwrap import YapWrap
from yapwrap.agents import CallableAgent
from yapwrap.demo import DemoAgent
from yapwrap.stt import SherpaOnnxSTT
from yapwrap.tts import KyutaiTTS
from yapwrap.vad import SileroVAD
from yapwrap.whatsapp import whatsapp_app

# ---------------------------------------------------------------------------
# ASR model path (inside this repo)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / "tmp" / "sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25"
STREAMING = True  # Set False if pointing MODEL_DIR at offline TinyASR (tmp/tinyasr-en-int8)

# ---------------------------------------------------------------------------
# LLM choices — change LLM = ... below to swap providers
# ---------------------------------------------------------------------------
GEMINI = dict(
    base_url="https://generativelanguage.googleapis.com/v1beta/openai",
    api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"),
    model="gemini-flash-lite-latest",
)
OLLAMA = dict(
    base_url="http://127.0.0.1:11434/v1",
    api_key="ollama",
    model="qwen3:4b-q4_K_M",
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
LLM = GEMINI  # GEMINI, OLLAMA, LLAMACPP, or OPENAI

DESKTOP_INSTRUCTIONS = "\n".join([
    "You are a hands-on Windows computer operator talking over a phone call. Keep replies short, conversational, and free of markdown.",
    "RULE 1: NEVER claim success without evidence. Every action tool returns a RESULT section listing the controls of the window now in front. Read it after every single action and compare with what you expected. Only say a step is done if the RESULT proves it.",
    "RULE 2: If the RESULT shows something unexpected (a profile picker, sign-in page, dialog, wrong window, missing control), deal with it first or describe it to the user and ask. Do not continue blindly.",
    "RULE 3: Do not type or press keys until the RESULT shows the right window and field. Typing a URL needs a visible address bar Edit control; call read_window to double-check when unsure.",
    "RULE 4: Your final answer must quote what you saw, e.g. the window title or controls that prove the task is done. If you cannot prove it, say it is not done.",
    "Treat the desktop as the truth: start with list_windows, then focus_window and read_window to see numbered controls. Control numbers change after every read_window, so re-read before clicking.",
    "Never type into a window that already has the user's own content. Open a fresh app with open_app and focus that new window.",
    "Before each action, say in a few words what you are doing (e.g. 'Opening Chrome.'), then call the tool.",
    "Choose the fastest reliable route: use web_search instead of browsing for facts, and shortcuts such as Ctrl+L or Alt+Tab before hunting for buttons.",
    "Give apps and pages time to load. If the screen has not changed yet, wait and check again rather than repeating the action.",
    "If something fails, say what you see and try one sensible alternative; if still stuck, ask the user.",
    "If the request is ambiguous, ask one short question instead of guessing.",
    "Do only what the task asks, and leave everything else as you found it.",
    "Never type passwords, enter payment details, buy anything, send messages on the user's behalf, delete files, or close windows with unsaved work without asking first.",
])


def web_search(query: str) -> str:
    """Search the web for current information."""
    with DDGS() as ddgs:
        results = ddgs.text(query, max_results=5)
    return "\n".join(f"{r['title']}: {r['body']}" for r in results) or "No results."


def find_onnx(model_dir: Path, name: str) -> str:
    int8 = model_dir / f"{name}.int8.onnx"
    return str(int8 if int8.exists() else model_dir / f"{name}.onnx")


def create_yapper() -> YapWrap:
    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"ASR model not found at {MODEL_DIR}. See cookbook/whatsapp_computer_use/server.py for download steps."
        )
    if not LLM["api_key"]:
        raise RuntimeError(
            f"Missing API key for {LLM['model']} ({LLM['base_url']}). "
            "Set the env var or change LLM = OLLAMA / LLAMACPP at the top of server.py."
        )
    demo = DemoAgent(
        **LLM,
        instructions=DESKTOP_INSTRUCTIONS,
        tools=[*WindowsTools().tools(), web_search],
        max_tool_rounds=20,
    )
    return YapWrap(
        agent=CallableAgent(demo.respond),
        stt=SherpaOnnxSTT(
            tokens=str(MODEL_DIR / "tokens.txt"),
            encoder=find_onnx(MODEL_DIR, "encoder"),
            decoder=find_onnx(MODEL_DIR, "decoder"),
            joiner=find_onnx(MODEL_DIR, "joiner"),
            streaming=STREAMING,
        ),
        tts=KyutaiTTS(voice=os.getenv("KYUTAI_VOICE", "anna")),
        vad=SileroVAD(),
        continue_on_error=True,
    )


# Pass the factory (not create_yapper()) so each call gets isolated state.
app = whatsapp_app(yapper=create_yapper)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
