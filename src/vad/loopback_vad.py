import numpy as np
import os
from config import SAMPLE_RATE, VAD_SILENCE_THRESHOLD, VAD_MIN_SILENCE_DURATION, VAD_MIN_SPEECH_DURATION, MIN_AUDIO_ENERGY


class LoopbackVAD:
    def __init__(self):
        self.speech_buffer = []
        self.silence_counter = 0
        self.speech_started = False
        self.sample_duration = 512 / SAMPLE_RATE
        self.audio_buffer = np.array([], dtype=np.int16)
        
        self.energy_threshold = MIN_AUDIO_ENERGY * 0.5
        self.avg_energy = 0.0
        self.energy_history = []
        
        self.noise_floor = 0.0
        self.initial_calibration_done = False
        self.calibration_samples = 0
        
        self.min_speech_frames = int(VAD_MIN_SPEECH_DURATION / self.sample_duration)
        self.min_silence_frames = int(VAD_MIN_SILENCE_DURATION / self.sample_duration)
        self.speech_frame_counter = 0

    def is_loaded(self):
        return True

    def calculate_audio_energy(self, audio_data):
        if len(audio_data) == 0:
            return 0.0
        return np.sqrt(np.mean(np.square(audio_data.astype(np.float32))))

    def update_noise_floor(self, energy):
        if not self.initial_calibration_done:
            self.energy_history.append(energy)
            self.calibration_samples += 1
            
            if self.calibration_samples >= 10:
                self.noise_floor = np.mean(self.energy_history) * 1.1
                self.energy_threshold = max(self.noise_floor + 100, MIN_AUDIO_ENERGY * 0.4)
                self.initial_calibration_done = True
                print(f"[DEBUG Loopback VAD] 校准完成，噪声基底: {self.noise_floor:.2f}, 阈值: {self.energy_threshold:.2f}")
            return
        
        self.energy_history.append(energy)
        if len(self.energy_history) > 15:
            self.energy_history.pop(0)
        
        self.avg_energy = np.mean(self.energy_history) if self.energy_history else 0
        dynamic_threshold = self.avg_energy * 1.3 + 150
        self.energy_threshold = max(self.noise_floor + 50, dynamic_threshold)

    def process_audio(self, audio_chunk):
        if not self.initial_calibration_done:
            self.update_noise_floor(self.calculate_audio_energy(audio_chunk))
            return None
        
        energy = self.calculate_audio_energy(audio_chunk)
        self.update_noise_floor(energy)
        
        if energy >= self.energy_threshold:
            self.speech_frame_counter += 1
            self.silence_counter = 0
            
            if self.speech_frame_counter >= 2:
                self.audio_buffer = np.concatenate([self.audio_buffer, audio_chunk])
                
                if not self.speech_started:
                    self.speech_started = True
                    print(f"[DEBUG Loopback VAD] 检测到语音开始，能量: {energy:.2f}, 阈值: {self.energy_threshold:.2f}")
            
            return None
        else:
            if self.speech_started:
                self.audio_buffer = np.concatenate([self.audio_buffer, audio_chunk])
                self.silence_counter += 1
                
                if self.silence_counter >= self.min_silence_frames:
                    speech_duration = len(self.audio_buffer) / SAMPLE_RATE
                    
                    if speech_duration >= VAD_MIN_SPEECH_DURATION:
                        print(f"[DEBUG Loopback VAD] 语音片段结束，时长: {speech_duration:.2f}s")
                        result = self.audio_buffer.copy()
                        self.reset()
                        return result
                    else:
                        self.reset()
                        return None
            
            self.speech_frame_counter = 0
            return None

    def check_for_completion(self):
        if not self.speech_started or len(self.audio_buffer) == 0:
            return None
        
        audio_duration = len(self.audio_buffer) / SAMPLE_RATE
        
        if audio_duration >= 5.0:
            print(f"[DEBUG Loopback VAD] 强制输出长语音片段，时长: {audio_duration:.2f}s")
            result = self.audio_buffer.copy()
            self.reset()
            return result
        
        return None

    def reset(self):
        self.audio_buffer = np.array([], dtype=np.int16)
        self.speech_buffer = []
        self.silence_counter = 0
        self.speech_started = False
        self.speech_frame_counter = 0

    def get_current_threshold(self):
        return self.energy_threshold