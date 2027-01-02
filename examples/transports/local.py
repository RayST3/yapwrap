"""Local microphone/speakers with DemoAgent (OpenAI-compatible httpx + tools).
Run: uv run python -m examples.transports.local
Install and key setup: examples/README.md.
"""

import asyncio
import os

from yapwrap import YapWrap
from yapwrap.agents import CallableAgent
from yapwrap.demo import DemoAgent
from yapwrap.stt import DeepgramSTT
from yapwrap.tts import CartesiaTTS
from yapwrap.vad import SileroVAD


async def main():
    agent = DemoAgent(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key=os.getenv("GOOGLE_API_KEY") or os.environ["GEMINI_API_KEY"],
        model=os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest"),
        instructions="You are a friendly voice assistant. Give natural spoken answers in at most two sentences. Avoid markdown.",
    )
    yapper = YapWrap(
        agent=CallableAgent(agent.respond),
        stt=DeepgramSTT(api_key=os.environ["DEEPGRAM_API_KEY"]),
        tts=CartesiaTTS(api_key=os.environ["CARTESIA_API_KEY"]),
        vad=SileroVAD(),
        continue_on_error=True,
    )
    await yapper.startlocal()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nSession ended.")
