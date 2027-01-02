"""WhatsApp Business voice calls with DemoAgent (no agent framework required).
Run: uv run python -m examples.whatsapp.server
Full setup guide (Meta, ngrok, env vars): examples/whatsapp/README.md.
"""

import os

from yapwrap import YapWrap
from yapwrap.agents import CallableAgent
from yapwrap.demo import DemoAgent
from yapwrap.stt import DeepgramSTT
from yapwrap.tts import CartesiaTTS
from yapwrap.vad import SileroVAD
from yapwrap.whatsapp import whatsapp_app


def build_yapper() -> YapWrap:
    agent = DemoAgent(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key=os.getenv("GOOGLE_API_KEY") or os.environ["GEMINI_API_KEY"],
        model=os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest"),
        instructions="You are a friendly voice assistant. Give natural spoken answers in at most two sentences. Avoid markdown.",
    )
    return YapWrap(
        agent=CallableAgent(agent.respond),
        stt=DeepgramSTT(api_key=os.environ["DEEPGRAM_API_KEY"]),
        tts=CartesiaTTS(api_key=os.environ["CARTESIA_API_KEY"]),
        vad=SileroVAD(),
        continue_on_error=True,
    )


# A factory gives every call its own YapWrap, so calls can run concurrently.
app = whatsapp_app(yapper=build_yapper)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
