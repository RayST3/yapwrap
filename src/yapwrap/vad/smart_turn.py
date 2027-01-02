"""Energy-based turn detector with onset debounce and trailing-silence endpointing."""

from typing import Optional

from yapwrap.core.base import BaseVAD
from yapwrap.core.audio import calculate_rms


class SmartTurnVAD(BaseVAD):
    """RMS energy voice activity detector with onset debounce and trailing silence.

    Note: despite the historical class name, this detector uses energy thresholds
    rather than a neural turn-completion model. Use SileroVAD for neural detection.
    """

    def __init__(
        self,
        threshold: float = 650.0,
        trailing_silence_ms: int = 800,
    ) -> None:
        self.threshold = threshold
        self.trailing_silence_frames = int(trailing_silence_ms / 20)

        self._consecutive_silence = 0
        self._consecutive_speech = 0
        self._is_speaking = False

    def process(self, pcm: bytes) -> Optional[str]:
        """Process 16 kHz PCM frame and return 'start', 'stop', or None."""
        if not pcm:
            return None

        rms = calculate_rms(pcm)

        if rms >= self.threshold:
            self._consecutive_silence = 0
            self._consecutive_speech += 1
            if not self._is_speaking and self._consecutive_speech >= 2:
                self._is_speaking = True
                return "start"
        else:
            self._consecutive_speech = 0
            if self._is_speaking:
                self._consecutive_silence += 1
                if self._consecutive_silence >= self.trailing_silence_frames:
                    self._is_speaking = False
                    return "stop"
        return None

    def reset(self) -> None:
        self._consecutive_silence = 0
        self._consecutive_speech = 0
        self._is_speaking = False

