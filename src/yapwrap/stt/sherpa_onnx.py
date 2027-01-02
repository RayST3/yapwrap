"""Local STT using sherpa-onnx transducer models (streaming or offline, CPU)."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any, Optional

from yapwrap.core.base import BaseSTT
from yapwrap.core.events import TranscriptEvent


class SherpaOnnxSTT(BaseSTT):
    """Zipformer/transducer recognition via sherpa-onnx (no API key required).

    With ``streaming=True`` (default), uses ``OnlineRecognizer`` for streaming
    models and yields partial transcripts as audio arrives.

    With ``streaming=False``, uses ``OfflineRecognizer`` to decode each
    VAD-segmented utterance in full when speech ends — ideal for fast offline
    checkpoints like exported Telegram TinyASR Zipformer ONNX models.
    """

    def __init__(
        self, tokens: str, encoder: str, decoder: str, joiner: str, *,
        sample_rate: int = 16000, num_threads: int = 2, provider: str = "cpu",
        decoding_method: str = "greedy_search", streaming: bool = True,
        recognizer: Optional[Any] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.streaming = streaming
        self._recognizer = recognizer
        self._options = dict(
            tokens=tokens, encoder=encoder, decoder=decoder, joiner=joiner,
            num_threads=num_threads, sample_rate=sample_rate, provider=provider,
            decoding_method=decoding_method,
        )

    def _load(self):
        if self._recognizer is None:
            try:
                import sherpa_onnx
            except ImportError as exc:
                raise ImportError("SherpaOnnxSTT requires `pip install yapwrap[sherpa]`.") from exc
            cls = sherpa_onnx.OnlineRecognizer if self.streaming else sherpa_onnx.OfflineRecognizer
            self._recognizer = cls.from_transducer(**self._options)
        return self._recognizer

    @staticmethod
    def _text(result: Any) -> str:
        return (result if isinstance(result, str) else getattr(result, "text", "")).strip()

    def _feed(self, stream, pcm: bytes) -> str:
        import numpy as np

        recognizer = self._recognizer
        samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
        stream.accept_waveform(self.sample_rate, samples)
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        return self._text(recognizer.get_result(stream))

    def _finish(self, stream) -> str:
        import numpy as np

        recognizer = self._recognizer
        stream.accept_waveform(self.sample_rate, np.zeros(int(self.sample_rate * 0.4), dtype=np.float32))
        stream.input_finished()
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        return self._text(recognizer.get_result(stream))

    def _decode_offline(self, pcm: bytes) -> str:
        import numpy as np

        recognizer = self._recognizer
        stream = recognizer.create_stream()
        samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
        stream.accept_waveform(self.sample_rate, samples)
        recognizer.decode_stream(stream)
        result = getattr(stream, "result", None)
        if result is None and hasattr(recognizer, "get_result"):
            result = recognizer.get_result(stream)
        return self._text(result if result is not None else "")

    async def transcribe(self, audio: AsyncIterator[bytes]) -> AsyncIterator[str | TranscriptEvent]:
        recognizer = await asyncio.to_thread(self._load)
        if not self.streaming:
            buffer = bytearray()
            async for chunk in audio:
                if chunk:
                    buffer.extend(chunk)
            if not buffer:
                return
            text = await asyncio.to_thread(self._decode_offline, bytes(buffer))
            if text:
                yield TranscriptEvent(text, is_final=True)
            return

        stream = recognizer.create_stream()
        last = ""
        async for chunk in audio:
            if not chunk:
                continue
            text = await asyncio.to_thread(self._feed, stream, chunk)
            if text and text != last:
                last = text
                yield TranscriptEvent(text, is_final=False)
        final = await asyncio.to_thread(self._finish, stream)
        if final or last:
            yield TranscriptEvent(final or last, is_final=True)
