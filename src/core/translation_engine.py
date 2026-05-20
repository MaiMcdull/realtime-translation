import threading
import time
import numpy as np
from typing import Optional, Callable
from dataclasses import dataclass, field

from config import (
    SAMPLE_RATE, CHUNK_SIZE, VAD_SILENCE_THRESHOLD,
    VAD_MIN_SILENCE_DURATION, VAD_MIN_SPEECH_DURATION,
    STREAMING_CHUNK_DURATION, STREAMING_OVERLAP_DURATION
)
from src.core.ring_buffer import AudioRingBuffer


@dataclass
class TranslationSegment:
    """A single translated segment with metadata."""
    index: int
    start_time: float
    end_time: float
    source_text: str
    target_text: str
    confidence: float = 1.0
    refined: bool = False
    refined_text: Optional[str] = None


@dataclass
class PipelineStats:
    """Real-time pipeline performance statistics."""
    audio_latency_ms: float = 0.0
    asr_latency_ms: float = 0.0
    translation_latency_ms: float = 0.0
    total_segments: int = 0
    dropped_segments: int = 0
    avg_confidence: float = 0.0
    buffer_usage_pct: float = 0.0


class TranslationEngine:
    """
    High-level orchestration for the real-time translation pipeline.

    Coordinates: AudioRecorder → VAD → ASR → PostProcessor → Translator → UI
    """

    def __init__(
        self,
        target_language: str = "zh",
        on_segment: Optional[Callable[[TranslationSegment], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
        on_stats: Optional[Callable[[PipelineStats], None]] = None,
    ):
        self.target_language = target_language
        self._on_segment = on_segment
        self._on_status = on_status
        self._on_stats = on_stats

        self._ring = AudioRingBuffer(max_duration_sec=30.0, sample_rate=SAMPLE_RATE)
        self._segments: list[TranslationSegment] = []
        self._stats = PipelineStats()
        self._running = False
        self._paused = False
        self._lock = threading.Lock()

        self._asr = None
        self._translator = None
        self._vad = None
        self._recorder = None

    @property
    def segments(self) -> list:
        return list(self._segments)

    @property
    def stats(self) -> PipelineStats:
        return self._stats

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self):
        self._running = True
        self._paused = False
        self._emit_status("Engine started")

    def stop(self):
        self._running = False
        self._emit_status("Engine stopped")

    def pause(self):
        self._paused = True
        self._emit_status("Engine paused")

    def resume(self):
        self._paused = False
        self._emit_status("Engine resumed")

    def set_target_language(self, lang: str):
        self.target_language = lang
        with self._lock:
            self._segments.clear()

    def push_audio(self, audio: np.ndarray):
        self._ring.write_int16(audio)

    def add_segment(self, segment: TranslationSegment):
        with self._lock:
            self._segments.append(segment)
        if self._on_segment:
            self._on_segment(segment)
        self._stats.total_segments += 1

    def refine_segment(self, index: int, new_text: str):
        with self._lock:
            if 0 <= index < len(self._segments):
                self._segments[index].refined = True
                self._segments[index].refined_text = new_text

    def get_context_window(self, n: int = 10) -> list[TranslationSegment]:
        with self._lock:
            return self._segments[-n:] if self._segments else []

    def clear_history(self):
        with self._lock:
            self._segments.clear()

    def _emit_status(self, msg: str):
        if self._on_status:
            try:
                self._on_status(msg)
            except Exception:
                pass

    def _emit_stats(self):
        if self._on_stats:
            try:
                self._on_stats(self._stats)
            except Exception:
                pass
