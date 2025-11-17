"""Speech-to-text capture and Groq transcription."""

from __future__ import annotations

from io import BytesIO
from typing import Optional

import numpy as np
import sounddevice as sd
import soundfile as sf

from ..groq_client import GroqClient


class SpeechRecognizer:
    def __init__(self, sample_rate: int = 16000) -> None:
        self._sample_rate = sample_rate

    def record(self, seconds: float) -> BytesIO:
        frames = int(seconds * self._sample_rate)
        audio = sd.rec(frames, samplerate=self._sample_rate, channels=1, dtype="float32")
        sd.wait()
        buffer = BytesIO()
        sf.write(buffer, audio, self._sample_rate, format="wav")
        buffer.seek(0)
        return buffer

    def transcribe(self, audio: BytesIO, groq: GroqClient, model: str) -> str:
        return groq.transcribe(audio, model=model)

    def record_and_transcribe(self, seconds: float, groq: GroqClient, model: str) -> Optional[str]:
        audio = self.record(seconds)
        return self.transcribe(audio, groq=groq, model=model)
