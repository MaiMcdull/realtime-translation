"""
Unified VAD: Silero JIT primary + adaptive energy fallback.
Combines advanced_vad, loopback_vad, and silero_vad into one coherent pipeline.
"""

import torch
import numpy as np
import os
import sys
from dataclasses import dataclass
from typing import Optional


@dataclass
class VADConfig:
    sample_rate: int = 16000
    chunk_size: int = 512
    silero_threshold: float = 0.2
    min_silence_ms: int = 200
    speech_pad_ms: int = 150
    min_speech_duration_s: float = 0.2
    min_silence_frames: int = 10
    min_speech_frames: int = 5
    max_buffer_duration_s: float = 5.0
    energy_calibration_frames: int = 10
    energy_threshold_multiplier: float = 1.3
    energy_threshold_offset: float = 150.0


class UnifiedVAD:
    """Single VAD pipeline: Silero JIT → adaptive energy fallback → segment classifier."""

    SEGMENT_TYPES = {'SPEECH': 'speech', 'MUSIC': 'music', 'NOISE': 'noise', 'SILENCE': 'silence'}

    def __init__(self, config: VADConfig = None):
        self.cfg = config or VADConfig()
        self.model = None
        self.get_speech_timestamps = None
        self._VADIterator = None
        self.vad_iterator = None
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float32

        self.audio_buffer = np.array([], dtype=np.float32)
        self.speech_started = False
        self.silence_counter = 0
        self.speech_frame_counter = 0
        self.last_speech_frame = 0
        self.segment_history = []
        self.current_segment_type = self.SEGMENT_TYPES['SILENCE']
        self.noise_level = 0.0

        # Adaptive energy threshold
        self._energy_threshold = 500.0
        self._energy_calibrated = False
        self._calibration_buffer = []

        self.reset()
        self.load_model()

    # ─── Model loading ───────────────────────────────────────────

    def load_model(self):
        silero_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            'models', 'silero_vad'
        )
        try:
            print(f"[VAD] Loading Silero VAD on {self.device}...")
            src_path = os.path.join(silero_dir, 'src')
            sys.path.insert(0, src_path)
            utils = __import__(
                'silero_vad.utils_vad',
                fromlist=['init_jit_model', 'get_speech_timestamps', 'VADIterator', 'collect_chunks']
            )
            self.get_speech_timestamps = utils.get_speech_timestamps
            self._VADIterator = utils.VADIterator
            model_path = os.path.join(src_path, 'silero_vad', 'data', 'silero_vad.jit')
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Silero model not found: {model_path}")
            self.model = utils.init_jit_model(model_path)
            self.model = self.model.to(self.device).eval()
            self._init_iterator()
            print(f"[VAD] Silero VAD loaded on {self.device}")
        except Exception as e:
            print(f"[VAD] Silero load failed: {e}, using energy fallback")
            self.model = None

    def _init_iterator(self):
        if self.model is not None and self._VADIterator is not None:
            self.vad_iterator = self._VADIterator(
                self.model,
                threshold=self.cfg.silero_threshold,
                sampling_rate=self.cfg.sample_rate,
                min_silence_duration_ms=self.cfg.min_silence_ms,
                speech_pad_ms=self.cfg.speech_pad_ms
            )

    def is_loaded(self):
        return self.model is not None

    def reset(self):
        self.audio_buffer = np.array([], dtype=np.float32)
        self.speech_started = False
        self.silence_counter = 0
        self.speech_frame_counter = 0
        self.segment_history = []
        self.current_segment_type = self.SEGMENT_TYPES['SILENCE']
        if self.vad_iterator is not None:
            self.vad_iterator.reset_states()

    # ─── Main processing ─────────────────────────────────────────

    def process_audio(self, audio_chunk: np.ndarray) -> Optional[np.ndarray]:
        """Process a chunk. Returns a complete speech segment when one is ready."""
        self.audio_buffer = np.concatenate([self.audio_buffer, audio_chunk])

        if not self._energy_calibrated:
            self._calibrate_energy(audio_chunk)

        segment_type = self._classify_segment(audio_chunk)
        self.segment_history.append({
            'type': segment_type,
            'duration': len(audio_chunk) / self.cfg.sample_rate
        })
        if len(self.segment_history) > 50:
            self.segment_history = self.segment_history[-50:]

        if segment_type in (self.SEGMENT_TYPES['MUSIC'], self.SEGMENT_TYPES['NOISE']):
            return None

        if self.vad_iterator is not None:
            result = self._process_silero(audio_chunk)
            if result is not None:
                return result

        return self._process_energy_fallback(audio_chunk)

    # ─── Silero iterator path ────────────────────────────────────

    def _process_silero(self, audio_chunk: np.ndarray) -> Optional[np.ndarray]:
        try:
            audio_float = audio_chunk.astype(np.float32)
            num_samples = len(audio_float)
            full_chunks = num_samples // self.cfg.chunk_size
            if full_chunks == 0:
                return None

            audio_float = audio_float[:full_chunks * self.cfg.chunk_size]
            audio_tensor = torch.from_numpy(audio_float).to(self.device, dtype=self.dtype)

            results = []
            for i in range(full_chunks):
                chunk = audio_tensor[i * self.cfg.chunk_size:(i + 1) * self.cfg.chunk_size]
                r = self.vad_iterator(chunk, return_seconds=True)
                if r is not None:
                    results.append(r)

            if not results:
                return None

            last = results[-1]
            if isinstance(last, dict) and 'end' in last:
                start_s = int(last['start'] * self.cfg.sample_rate)
                end_s = int(last['end'] * self.cfg.sample_rate)
                pad = int(0.2 * self.cfg.sample_rate)
                seg = self.audio_buffer[max(0, start_s - pad):min(len(self.audio_buffer), end_s + pad)]
                if len(seg) / self.cfg.sample_rate >= self.cfg.min_speech_duration_s:
                    self.reset()
                    return seg
            elif isinstance(last, list) and last and isinstance(last[0], dict):
                combined = np.array([], dtype=np.float32)
                for ts in last:
                    s = int(ts['start'] * self.cfg.sample_rate)
                    e = int(ts['end'] * self.cfg.sample_rate)
                    combined = np.concatenate([combined, self.audio_buffer[s:e]])
                if len(combined) / self.cfg.sample_rate >= self.cfg.min_speech_duration_s:
                    self.reset()
                    return combined
            return None
        except Exception as e:
            print(f"[VAD] Silero iterator error: {e}")
            return None

    # ─── Adaptive energy fallback ────────────────────────────────

    def _calibrate_energy(self, audio_chunk: np.ndarray):
        self._calibration_buffer.append(audio_chunk)
        if len(self._calibration_buffer) >= self.cfg.energy_calibration_frames:
            noise_floor = np.mean([np.sqrt(np.mean(c ** 2)) for c in self._calibration_buffer])
            self._energy_threshold = max(
                200.0,
                noise_floor * self.cfg.energy_threshold_multiplier * 32768 + self.cfg.energy_threshold_offset
            )
            self._energy_calibrated = True
            print(f"[VAD] Energy calibrated: noise_floor={noise_floor:.4f}, threshold={self._energy_threshold:.0f}")

    def _process_energy_fallback(self, audio_chunk: np.ndarray) -> Optional[np.ndarray]:
        energy = np.sqrt(np.mean(audio_chunk.astype(np.float32) ** 2)) * 32768

        if energy >= self._energy_threshold:
            self.speech_frame_counter += 1
            self.silence_counter = 0
            self.last_speech_frame = len(self.audio_buffer)
            if self.speech_frame_counter >= self.cfg.min_speech_frames and not self.speech_started:
                self.speech_started = True
        elif self.speech_started:
            self.silence_counter += 1
            if self.silence_counter >= self.cfg.min_silence_frames:
                end_pos = self.last_speech_frame
                pad = int(0.2 * self.cfg.sample_rate)
                start_pos = max(0, end_pos - len(self.audio_buffer) - pad)
                seg = self.audio_buffer[start_pos:end_pos + pad]
                if len(seg) / self.cfg.sample_rate >= self.cfg.min_speech_duration_s:
                    self.reset()
                    return seg
                self.reset()
                return None

        buffer_dur = len(self.audio_buffer) / self.cfg.sample_rate
        if buffer_dur >= self.cfg.max_buffer_duration_s:
            print(f"[VAD] Buffer overflow ({buffer_dur:.1f}s), forced output")
            return self._extract_speech_segment()

        return None

    # ─── Segment classification ──────────────────────────────────

    def _classify_segment(self, audio_chunk: np.ndarray) -> str:
        if len(audio_chunk) < 512:
            return self.SEGMENT_TYPES['SILENCE']

        audio_float = audio_chunk.astype(np.float32)
        if audio_float.max() > 1.0:
            audio_float = audio_float / 32768.0

        rms = np.sqrt(np.mean(audio_float ** 2))
        self.noise_level = rms

        if rms < 0.005:
            return self.SEGMENT_TYPES['SILENCE']

        zcr = np.sum(np.abs(np.diff(np.sign(audio_float)))) / (2 * len(audio_float))
        sf = self._spectral_flatness(audio_float)

        # Music: high RMS, low ZCR, high spectral flatness
        if sf > 0.85 and zcr < 0.15 and rms > 0.08:
            return self.SEGMENT_TYPES['MUSIC']

        if rms > 0.5 or zcr > 0.5:
            return self.SEGMENT_TYPES['NOISE']

        if rms > 0.02:
            return self.SEGMENT_TYPES['SPEECH']

        return self.SEGMENT_TYPES['NOISE']

    @staticmethod
    def _spectral_flatness(audio: np.ndarray) -> float:
        n_fft = 512
        if len(audio) < n_fft:
            return 1.0
        mag = np.abs(np.fft.rfft(audio[:n_fft])) + 1e-10
        return float(np.exp(np.mean(np.log(mag))) / np.mean(mag))

    # ─── Speech extraction helpers ───────────────────────────────

    def _extract_speech_segment(self) -> Optional[np.ndarray]:
        if len(self.audio_buffer) == 0:
            return None
        if not self._should_output_speech():
            self.reset()
            return None
        try:
            if self.model is not None and self.get_speech_timestamps is not None:
                audio_tensor = torch.from_numpy(self.audio_buffer).to(self.device, dtype=self.dtype)
                timestamps = self.get_speech_timestamps(
                    audio_tensor, self.model,
                    sampling_rate=self.cfg.sample_rate,
                    threshold=0.3,
                    min_speech_duration_ms=150,
                    min_silence_duration_ms=300,
                    speech_pad_ms=200
                )
                if timestamps:
                    combined = np.concatenate(
                        [self.audio_buffer[ts['start']:ts['end']] for ts in timestamps]
                    )
                    if len(combined) / self.cfg.sample_rate >= self.cfg.min_speech_duration_s:
                        self.reset()
                        return combined
        except Exception as e:
            print(f"[VAD] Speech extraction error: {e}")
        result = self.audio_buffer.copy()
        self.reset()
        return result if len(result) > 0 else None

    def _should_output_speech(self) -> bool:
        recent = [s['type'] for s in self.segment_history[-10:]]
        speech_n = recent.count(self.SEGMENT_TYPES['SPEECH'])
        noise_n = recent.count(self.SEGMENT_TYPES['NOISE'])
        music_n = recent.count(self.SEGMENT_TYPES['MUSIC'])
        return speech_n >= 3 and speech_n >= noise_n + music_n

    # ─── Public API ──────────────────────────────────────────────

    def check_for_completion(self) -> Optional[np.ndarray]:
        dur = len(self.audio_buffer) / self.cfg.sample_rate
        if dur >= self.cfg.max_buffer_duration_s:
            result = self._extract_speech_segment()
            if result is None or len(result) < int(0.2 * self.cfg.sample_rate):
                result = self.audio_buffer.copy()
                self.reset()
            return result
        return None

    def flush(self) -> Optional[np.ndarray]:
        if len(self.audio_buffer) > 0:
            return self._extract_speech_segment()
        return None

    def has_speech(self) -> bool:
        return self.speech_started or len(self.audio_buffer) > int(self.cfg.sample_rate * 0.5)

    def get_current_segment_type(self) -> str:
        return self.current_segment_type

    def get_segment_statistics(self) -> dict:
        if not self.segment_history:
            return {}
        total_dur = sum(s['duration'] for s in self.segment_history)
        counts = {t: sum(1 for s in self.segment_history if s['type'] == t)
                  for t in self.SEGMENT_TYPES.values()}
        return {
            'total_segments': len(self.segment_history),
            'total_duration': total_dur,
            'segment_type_counts': counts,
            'current_noise_level': self.noise_level,
            'energy_threshold': self._energy_threshold,
            'energy_calibrated': self._energy_calibrated
        }


# Backward-compatible alias
AdvancedVAD = UnifiedVAD
