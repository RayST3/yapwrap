# YapWrap 🗣️🌯 Cookbook

Complete, runnable mini-projects built with YapWrap.

The repository keeps two distinct collections:

- **`examples/`** — minimal, one-per-framework and one-per-transport documentation references.
- **`cookbook/`** — full mini-projects combining speech stacks, tools, agents, and real workflows.

| Project | Stack | API Keys Needed |
| --- | --- | --- |
| [tinyasr_offline](tinyasr_offline/) | Telegram TinyASR (`sherpa-onnx` offline Zipformer) + Silero VAD + Kyutai Pocket TTS + `DemoAgent` with `ddgs` web search | Gemini key by default (swap `LLM = OLLAMA` for local, or `None` for echo mode) |
| [whatsapp_computer_use](whatsapp_computer_use/) | WhatsApp Business voice calls + `sherpa-onnx` (Nemotron streaming or TinyASR) + Silero VAD + Kyutai TTS + `DemoAgent` with Windows UIA tools & `ddgs` | WhatsApp creds + Gemini key by default (swap `LLM = OLLAMA` / `LLAMACPP` for local) |
