"""WebRTC audio transport with PCM normalization and paced output."""

import asyncio
import json
from dataclasses import asdict
from fractions import Fraction
from typing import Any, AsyncIterator

from yapwrap.core.base import BaseTransport
from yapwrap.core.audio import DEFAULT_SAMPLE_RATE
from yapwrap.core.events import SessionEvent


class WebRTCTransport(BaseTransport):
    """Adapt aiortc audio to PCM16 mono; the application owns peer signaling."""

    def __init__(
        self, pc: Any = None, track: Any = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE, data_channel: Any = None,
        *, prebuffer_frames: int = 6, max_buffered_amount: int = 65536,
    ) -> None:
        self.pc = pc
        self.track = track
        self.sample_rate = sample_rate
        self.data_channel = data_channel
        self.prebuffer_frames = max(0, prebuffer_frames)
        self.max_buffered_amount = max_buffered_amount
        self.underruns = 0
        self.gap_frames = 0
        self._is_open = True
        self._buffer = bytearray()
        self._playing = False
        self._turn_finished = False
        self._condition = asyncio.Condition()
        self._max_buffer = sample_rate * 2  # One second of PCM16 backpressure.
        self._output_track: Any = None

    async def audio_in(self) -> AsyncIterator[bytes]:
        from aiortc.mediastreams import MediaStreamError
        from av import AudioResampler

        if self.track is None and self.pc is not None:
            self.track = next(
                (r.track for r in self.pc.getReceivers() if r.track and r.track.kind == "audio"),
                None,
            )
        if self.track is None:
            raise ValueError("Attach an incoming audio track before running WebRTCTransport")
        resampler = AudioResampler(format="s16", layout="mono", rate=self.sample_rate)
        try:
            while self._is_open:
                try:
                    frame = await self.track.recv()
                except MediaStreamError:
                    break
                # Browser Opus normally arrives as 48 kHz stereo, not pipeline PCM.
                for normalized in resampler.resample(frame):
                    yield normalized.to_ndarray().astype("<i2", copy=False).tobytes()
        finally:
            await self.close()

    async def send_audio(self, pcm: bytes) -> None:
        offset = 0
        async with self._condition:
            while self._is_open and offset < len(pcm):
                await self._condition.wait_for(
                    lambda: not self._is_open or len(self._buffer) < self._max_buffer
                )
                if not self._is_open:
                    return
                size = min(len(pcm) - offset, self._max_buffer - len(self._buffer))
                self._buffer.extend(pcm[offset:offset + size])
                offset += size

    async def send_event(self, event: SessionEvent) -> None:
        channel = self.data_channel
        if channel is not None and channel.readyState == "open":
            buffered = getattr(channel, "bufferedAmount", 0) or 0
            if buffered > self.max_buffered_amount:
                return
            channel.send(json.dumps(asdict(event)))

    def mark_turn_finished(self) -> None:
        """Allow OutputTrack to drain a tail shorter than prebuffer_frames."""
        self._turn_finished = True

    async def stop_playback(self) -> None:
        async with self._condition:
            self._buffer.clear()
            self._playing = False
            self._turn_finished = False
            self._condition.notify_all()

    async def close(self) -> None:
        self._is_open = False
        await self.stop_playback()
        if self._output_track is not None:
            self._output_track.stop()

    def create_output_track(self) -> Any:
        """Create a single output track; add it before negotiating the answer."""
        if self._output_track is not None:
            return self._output_track
        try:
            from aiortc import MediaStreamTrack
            from aiortc.mediastreams import MediaStreamError
            from av import AudioFrame
        except ImportError as exc:
            raise ImportError("WebRTCTransport requires pip install 'yapwrap[webrtc]'") from exc

        transport = self

        class OutputTrack(MediaStreamTrack):
            kind = "audio"

            def __init__(self):
                super().__init__()
                self.pts = 0
                self.deadline = None

            async def recv(self):
                if self.readyState != "live" or not transport._is_open:
                    raise MediaStreamError
                loop = asyncio.get_running_loop()
                if self.deadline is None:
                    self.deadline = loop.time()
                await asyncio.sleep(max(0, self.deadline - loop.time()))
                if self.readyState != "live" or not transport._is_open:
                    raise MediaStreamError
                samples = max(1, round(transport.sample_rate / 50))
                self.deadline = max(self.deadline + samples / transport.sample_rate, loop.time())
                frame_bytes = samples * 2
                prebuffer_bytes = frame_bytes * transport.prebuffer_frames
                async with transport._condition:
                    available = len(transport._buffer) // 2 * 2
                    if transport._playing and available == 0 and not transport._turn_finished:
                        transport.underruns += 1
                        transport._playing = False
                    if available >= prebuffer_bytes or (transport._turn_finished and available > 0):
                        transport._playing = True
                    if transport.underruns and not transport._playing:
                        transport.gap_frames += 1
                    if transport._playing and available > 0:
                        size = min(frame_bytes, available)
                        data = bytes(transport._buffer[:size])
                        del transport._buffer[:size]
                        if len(transport._buffer) == 0 and transport._turn_finished:
                            transport._playing = False
                            transport._turn_finished = False
                        transport._condition.notify_all()
                    else:
                        data = b""
                # Send silence between replies so RTP timing remains continuous.
                frame = AudioFrame(format="s16", layout="mono", samples=samples)
                frame.planes[0].update(data.ljust(frame_bytes, b"\x00"))
                frame.sample_rate = transport.sample_rate
                frame.time_base = Fraction(1, transport.sample_rate)
                frame.pts = self.pts
                self.pts += samples
                return frame

        self._output_track = OutputTrack()
        return self._output_track

