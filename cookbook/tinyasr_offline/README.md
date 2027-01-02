# 🗣️🌯 Voice Web-Search Assistant with Telegram TinyASR

A simple voice assistant running **Telegram's TinyASR** (exported Zipformer ONNX model via `sherpa-onnx`), **Silero VAD**, **Kyutai Pocket TTS**, and **DuckDuckGo web search** (`ddgs`).

## Why Offline Per-Utterance TinyASR Feels Instant

`SileroVAD` endpoints each spoken turn, then `SherpaOnnxSTT(streaming=False)` decodes the full utterance with `sherpa_onnx.OfflineRecognizer`. Because TinyASR runs many times faster than real time on CPU, decoding a typical voice turn takes tens of milliseconds — and you get native cross-platform support (Windows, Linux, macOS) with zero unofficial wrappers or Rust compilation.

*(Note: Telegram's upstream `dkaraush/tinyasr` Rust runtime supports frame-by-frame streaming via its C API if you specifically need mid-sentence partial transcripts.)*

## Setup

Install YapWrap's local offline extras plus `ddgs` for web search:

```sh
uv sync --extra sherpa --extra kyutai --extra silero --extra local
uv pip install ddgs
```

Download the exported English **Telegram TinyASR** ONNX pack into `tmp/tinyasr-en-int8` (the default `MODEL_DIR` in `assistant.py`):

```powershell
uvx --from huggingface_hub hf download csukuangfj/sherpa-onnx-tiny-asr-zipformer-en-int8 --local-dir tmp\tinyasr-en-int8
```

```sh
uvx --from huggingface_hub hf download csukuangfj/sherpa-onnx-tiny-asr-zipformer-en-int8 --local-dir tmp/tinyasr-en-int8
```

Other languages are available under `csukuangfj/sherpa-onnx-tiny-asr-*` on Hugging Face (see [k2-fsa/sherpa-onnx issue #4637](https://github.com/k2-fsa/sherpa-onnx/issues/4637)).

## Run

```sh
uv run python cookbook/tinyasr_offline/assistant.py
```

### Switching the LLM

Open `cookbook/tinyasr_offline/assistant.py` and change `LLM = GEMINI` to any preset defined at the top of the file:

- `GEMINI` *(default)* — `gemini-flash-lite-latest` (uses `GOOGLE_API_KEY` or `GEMINI_API_KEY`)
- `OLLAMA` — local `qwen3:0.6b` at `http://127.0.0.1:11434/v1` (no key needed; run `ollama pull qwen3:0.6b`)
- `LLAMACPP` — local `llama.cpp` server at `http://127.0.0.1:8080/v1` (no key needed)
- `OPENAI` — `gpt-4o-mini` (uses `OPENAI_API_KEY`)
- `None` — zero-key echo mode

To change the TTS voice, set `KYUTAI_VOICE` (default: `alba`). To move the ASR model, edit `MODEL_DIR` at the top of `assistant.py`.
