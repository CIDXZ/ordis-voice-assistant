"""Push-to-talk voice input via faster-whisper.

Hold the configured hotkey, speak, release. Returns transcribed text or
empty string if recording was too short / silent.
"""
import threading

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

from config import (
    WHISPER_MODEL, WHISPER_DEVICE, WHISPER_COMPUTE,
    SAMPLE_RATE, MIN_RECORDING_SECONDS,
)

_model: WhisperModel | None = None


def _get_model() -> WhisperModel:
    global _model
    if _model is None:
        _model = WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE)
    return _model


class Recorder:
    """Single-flight push-to-talk recorder."""

    def __init__(self) -> None:
        self.recording = False
        self._frames: list[np.ndarray] = []
        self._stream: sd.InputStream | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self.recording:
                return
            self.recording = True
            self._frames = []
            self._stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                callback=self._cb,
            )
            self._stream.start()

    def _cb(self, indata, _frames, _time, _status) -> None:
        if self.recording:
            self._frames.append(indata.copy())

    def stop(self) -> str:
        """Stop recording and return transcribed text. Empty if too short."""
        with self._lock:
            if not self.recording:
                return ""
            self.recording = False
            if self._stream:
                self._stream.stop()
                self._stream.close()
                self._stream = None
            frames = self._frames
            self._frames = []

        if not frames:
            return ""
        audio = np.concatenate(frames).flatten()
        if len(audio) < SAMPLE_RATE * MIN_RECORDING_SECONDS:
            return ""

        segments, _ = _get_model().transcribe(audio, language="en", vad_filter=True)
        return " ".join(s.text.strip() for s in segments).strip()
