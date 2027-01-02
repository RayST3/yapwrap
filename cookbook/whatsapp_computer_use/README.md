# 🗣️🌯 WhatsApp Computer Use Agent

Call your WhatsApp Business number and control your Windows desktop by voice.

Runs local **sherpa-onnx** STT (Nemotron streaming by default, or switch `MODEL_DIR` / `STREAMING = False` for offline TinyASR), **Silero VAD**, **Kyutai Pocket TTS**, and `yapwrap.demo.DemoAgent` (via `CallableAgent`) with **Windows UIA desktop tools** (`pywinauto`) and **DuckDuckGo web search** (`ddgs`).

> **Safety:** `WindowsTools` really clicks, types, and opens/closes apps on your Windows machine. Restrict callers and always set `WHATSAPP_APP_SECRET`.

## Setup

Install dependencies:

```sh
uv sync --extra whatsapp --extra sherpa --extra kyutai --extra silero
uv pip install pywinauto ddgs
```

Download the default Nemotron streaming model into `tmp/`:

```powershell
curl.exe -L -o tmp\nemotron.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25.tar.bz2
tar -xjf tmp\nemotron.tar.bz2 -C tmp
```

Configure Meta WhatsApp Business calling, ngrok, and the required environment variables (`WHATSAPP_ACCESS_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`, `WHATSAPP_VERIFY_TOKEN`, `WHATSAPP_APP_SECRET`, `WHATSAPP_WEBHOOK_URL`) using the guide in [examples/whatsapp/README.md](../../examples/whatsapp/README.md).

## Run

```powershell
ngrok http 8000
uv run python cookbook/whatsapp_computer_use/server.py
```

## Switching the LLM or ASR Model

Edit the constants at the top of [server.py](server.py):

- `LLM` — `GEMINI` *(default)*, `OLLAMA`, `LLAMACPP`, or `OPENAI`
- `MODEL_DIR` / `STREAMING` — defaults to Nemotron streaming (`STREAMING = True`); point at `tmp/tinyasr-en-int8` with `STREAMING = False` for offline TinyASR
- `KYUTAI_VOICE` env var — Pocket TTS voice prompt (default: `anna`)
