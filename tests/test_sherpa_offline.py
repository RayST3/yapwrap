"""Unit tests for SherpaOnnxSTT offline mode (e.g. exported Telegram TinyASR)."""

import sys
from types import SimpleNamespace

import pytest

from yapwrap.stt import SherpaOnnxSTT


@pytest.mark.asyncio
async def test_offline_mode_decodes_full_utterance():
    pytest.importorskip("numpy")
    accepted = []

    class FakeStream:
        result = SimpleNamespace(text="  Hello from TinyASR.  ")

        def accept_waveform(self, sample_rate, samples):
            accepted.append((sample_rate, len(samples)))

    class FakeRecognizer:
        def __init__(self):
            self.decoded = 0

        def create_stream(self):
            return FakeStream()

        def decode_stream(self, stream):
            self.decoded += 1

    recognizer = FakeRecognizer()
    stt = SherpaOnnxSTT(
        tokens="tokens.txt",
        encoder="encoder.onnx",
        decoder="decoder.onnx",
        joiner="joiner.onnx",
        streaming=False,
        recognizer=recognizer,
    )

    async def audio():
        yield b"\x00\x01" * 320
        yield b"\x00\x02" * 320

    events = [event async for event in stt.transcribe(audio())]
    assert [(e.text, e.is_final) for e in events] == [("Hello from TinyASR.", True)]
    assert accepted == [(16000, 640)]
    assert recognizer.decoded == 1


@pytest.mark.asyncio
async def test_offline_mode_ignores_empty_audio():
    class FakeRecognizer:
        def create_stream(self):
            raise AssertionError("Should not allocate a stream for empty audio")

    stt = SherpaOnnxSTT(
        tokens="tokens.txt",
        encoder="encoder.onnx",
        decoder="decoder.onnx",
        joiner="joiner.onnx",
        streaming=False,
        recognizer=FakeRecognizer(),
    )

    async def empty():
        yield b""

    events = [event async for event in stt.transcribe(empty())]
    assert events == []


def test_offline_mode_uses_offline_recognizer_factory(monkeypatch):
    calls = []

    class Online:
        @staticmethod
        def from_transducer(**kwargs):
            calls.append(("online", kwargs))
            return "online-rec"

    class Offline:
        @staticmethod
        def from_transducer(**kwargs):
            calls.append(("offline", kwargs))
            return "offline-rec"

    monkeypatch.setitem(sys.modules, "sherpa_onnx", SimpleNamespace(OnlineRecognizer=Online, OfflineRecognizer=Offline))
    stt = SherpaOnnxSTT("tokens.txt", "enc.onnx", "dec.onnx", "join.onnx", streaming=False)
    assert stt._load() == "offline-rec"
    assert calls[0][0] == "offline"
