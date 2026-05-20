import torch
import numpy as np
import os
import sys
from config import SAMPLE_RATE, VAD_SILENCE_THRESHOLD, VAD_MIN_SILENCE_DURATION, VAD_MIN_SPEECH_DURATION, SKIP_VAD

SILERO_VAD_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'models', 'silero_vad')


class SileroVAD:
    def __init__(self):
        self.model = None
        self.utils = None
        self.vad_iterator = None
        self.load_model()
        
        if self.model is not None:
            (self.get_speech_timestamps,
            self.save_audio,
            self.read_audio,
            self.VADIterator,
            self.collect_chunks) = self.utils

            self.vad_iterator = self.VADIterator(
                self.model,
                threshold=VAD_SILENCE_THRESHOLD,
                sampling_rate=SAMPLE_RATE,
                min_silence_duration_ms=int(VAD_MIN_SILENCE_DURATION * 1000),
                speech_pad_ms=200
            )

        self.speech_buffer = []
        self.silence_counter = 0
        self.speech_started = False
        self.sample_duration = 512 / SAMPLE_RATE
        self.last_speech_end = 0
        self.audio_buffer = np.array([], dtype=np.int16)
        self.last_speech_prob = 0.0

    def load_model(self):
        try:
            print("Loading Silero VAD model from local directory...")
            
            src_path = os.path.join(SILERO_VAD_DIR, 'src')
            sys.path.insert(0, src_path)
            
            from silero_vad.utils_vad import (
                init_jit_model,
                get_speech_timestamps,
                save_audio,
                read_audio,
                VADIterator,
                collect_chunks
            )
            
            model_path = os.path.join(src_path, 'silero_vad', 'data', 'silero_vad.jit')
            
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Local Silero VAD model file not found: {model_path}")
            
            self.model = init_jit_model(model_path)
            self.utils = (get_speech_timestamps, save_audio, read_audio, VADIterator, collect_chunks)
            
            print("Successfully loaded Silero VAD from local directory")
            
        except Exception as e:
            print(f"[VAD ERROR] Failed to load Silero VAD from local: {e}")
            import traceback
            traceback.print_exc()
            self.model = None
            self.utils = None

    def is_loaded(self):
        return self.model is not None

    def process_audio(self, audio_chunk):
        if self.model is None:
            return audio_chunk

        self.audio_buffer = np.concatenate([self.audio_buffer, audio_chunk])
        
        audio_float = self.audio_buffer.astype(np.float32) / 32768.0
        complete_chunks = len(audio_float) // 512
        
        for i in range(complete_chunks):
            chunk = audio_float[i*512:(i+1)*512]
            result = self.vad_iterator(chunk, return_seconds=True)
            
            if result is not None:
                if not self.speech_started:
                    print(f"[DEBUG VAD] 检测到语音开始")
                    self.speech_started = True
                    self.silence_counter = 0
                if isinstance(result, dict) and 'end' in result:
                    self.last_speech_end = result['end']
            else:
                if self.speech_started:
                    self.silence_counter += 1
                    silence_duration = self.silence_counter * self.sample_duration

                    if silence_duration >= VAD_MIN_SILENCE_DURATION:
                        total_audio = self.audio_buffer
                        speech_duration = len(total_audio) / SAMPLE_RATE

                        if speech_duration >= VAD_MIN_SPEECH_DURATION:
                            print(f"[DEBUG VAD] 语音片段结束，时长: {speech_duration:.2f}s")
                            self.reset()
                            return total_audio
                        else:
                            print(f"[DEBUG VAD] 语音片段过短，丢弃: {speech_duration:.2f}s")
                            self.reset()
                            return None
        
        if complete_chunks > 0:
            self.audio_buffer = self.audio_buffer[complete_chunks*512:]
        
        return None

    def reset(self):
        self.audio_buffer = np.array([], dtype=np.int16)
        self.speech_buffer = []
        self.silence_counter = 0
        self.speech_started = False
        self.last_speech_end = 0
        if self.vad_iterator:
            self.vad_iterator.reset_states()

    def detect_speech(self, audio_data):
        if self.model is None:
            return []
            
        audio_float = audio_data.astype(np.float32) / 32768.0 if audio_data.dtype == np.int16 else audio_data
        
        speech_timestamps = self.get_speech_timestamps(
            audio_float,
            self.model,
            sampling_rate=SAMPLE_RATE,
            threshold=VAD_SILENCE_THRESHOLD,
            min_silence_duration_ms=int(VAD_MIN_SILENCE_DURATION * 1000)
        )
        return speech_timestamps
