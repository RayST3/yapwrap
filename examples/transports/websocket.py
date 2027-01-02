"""Standalone WebSocket server with DemoAgent (no agent framework required).
Run: uv run python -m examples.transports.websocket
Browser client and installation: examples/README.md.
"""

import asyncio
import os

from yapwrap import YapWrap
from yapwrap.agents import CallableAgent
from yapwrap.demo import DemoAgent
from yapwrap.stt import DeepgramSTT
from yapwrap.tts import CartesiaTTS
from yapwrap.vad import SileroVAD


async def voice_endpoint(websocket):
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
    await yapper.server_ws(ws=websocket)


async def main():
    from websockets.asyncio.server import serve

    async with serve(voice_endpoint, "127.0.0.1", 8765):
        print("Voice WebSocket listening on ws://127.0.0.1:8765")
        await asyncio.Future()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nSession ended.")
