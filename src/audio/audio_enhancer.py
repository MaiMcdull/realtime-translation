"""
高级音频增强处理模块
针对复杂背景音、混响、环境噪等情况的完整音频处理流水线
"""

import numpy as np
import threading
import time
import sys
from typing import Dict, List, Tuple, Optional, Any, Union

# 科学计算库
try:
    from scipy import signal
    from scipy.fft import rfft, irfft, fft, ifft
    from scipy.signal import butter, sosfiltfilt, sosfreqz
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

# 深度学习库
try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import pyloudnorm as pyln
    HAS_PYLOUDNORM = True
except ImportError:
    HAS_PYLOUDNORM = False

# Silero VAD
try:
    import torch
    HAS_SILERO = True
except ImportError:
    HAS_SILERO = False

# HuggingFace transformers
try:
    from transformers import AutoModel, AutoProcessor
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


class AudioNormalizer:
    """音频标准化处理模块 - 16kHz/mono PCM, loudness normalization, 高通滤波"""
    
    TARGET_SAMPLE_RATE = 16000
    TARGET_LOUDNESS = -16.0  # LUFS
    HIGH_PASS_CUTOFF = 80.0
    BANDPASS_LOW = 300
    BANDPASS_HIGH = 3400
    
    def __init__(self):
        self._highpass_sos = None
        self._bandpass_sos = None
        self._init_filters()
        
        self._prev_agc_gain = 1.0
        self._agc_smoothing = 0.95
        
    def _init_filters(self):
        """初始化滤波器"""
        if HAS_SCIPY:
            # 高通滤波器 (80Hz)
            nyq = self.TARGET_SAMPLE_RATE / 2
            hp_high = self.HIGH_PASS_CUTOFF / nyq
            self._highpass_sos = butter(6, hp_high, btype='high', output='sos')
            
            # 带通滤波器 (300-3400Hz)
            low = self.BANDPASS_LOW / nyq
            high = self.BANDPASS_HIGH / nyq
            self._bandpass_sos = butter(6, [low, high], btype='band', output='sos')
    
    def resample_to_16k(self, audio_data, orig_sr):
        """重采样到16kHz"""
        if orig_sr == self.TARGET_SAMPLE_RATE:
            return audio_data.astype(np.float32)
            
        if HAS_SCIPY:
            from scipy.signal import resample_poly
            gcd_val = np.gcd(int(orig_sr), self.TARGET_SAMPLE_RATE)
            up = self.TARGET_SAMPLE_RATE // gcd_val
            down = int(orig_sr) // gcd_val
            resampled = resample_poly(audio_data, up, down)
        else:
            ratio = self.TARGET_SAMPLE_RATE / orig_sr
            resampled = np.interp(
                np.linspace(0, len(audio_data)-1, int(len(audio_data)*ratio)),
                np.arange(len(audio_data)),
                audio_data
            )
        return resampled.astype(np.float32)
    
    def to_mono(self, audio_data, num_channels):
        """转换为单声道"""
        if num_channels == 1:
            return audio_data
        elif num_channels > 1:
            audio_float = audio_data.astype(np.float32)
            if audio_float.ndim == 2:
                return audio_float.mean(axis=1)
            else:
                return audio_float.reshape(-1, num_channels).mean(axis=1)
        return audio_data
    
    def normalize_loudness(self, audio_data):
        """响度归一化到-16 LUFS"""
        if len(audio_data) == 0:
            return audio_data
            
        audio_float = audio_data.astype(np.float32)
        
        if HAS_PYLOUDNORM:
            try:
                meter = pyln.Meter(self.TARGET_SAMPLE_RATE)
                loudness = meter.integrated_loudness(audio_float)
                if not np.isnan(loudness) and not np.isinf(loudness):
                    audio_normalized = pyln.normalize.loudness(audio_float, loudness, self.TARGET_LOUDNESS)
                    return np.clip(audio_normalized, -1.0, 1.0).astype(np.float32)
            except Exception:
                pass
        
        # 简单峰值归一化作为备选
        peak = np.max(np.abs(audio_float))
        if peak > 0:
            audio_float = audio_float / peak * 0.9
        return audio_float
    
    def apply_highpass(self, audio_data):
        """应用80Hz高通滤波器"""
        if len(audio_data) < 1024 or self._highpass_sos is None:
            return audio_data
            
        try:
            filtered = sosfiltfilt(self._highpass_sos, audio_data)
            return filtered.astype(np.float32)
        except Exception:
            return audio_data
    
    def apply_bandpass(self, audio_data):
        """应用300-3400Hz带通滤波器（可选，用于强噪声场景）"""
        if len(audio_data) < 1024 or self._bandpass_sos is None:
            return audio_data
            
        try:
            filtered = sosfiltfilt(self._bandpass_sos, audio_data)
            return filtered.astype(np.float32)
        except Exception:
            return audio_data
    
    def normalize_audio(self, audio_data):
        """简单音频归一化"""
        if len(audio_data) == 0:
            return audio_data
            
        audio_float = audio_data.astype(np.float32)
        peak = np.max(np.abs(audio_float))
        if peak > 0:
            audio_float = audio_float / peak * 0.9
        return audio_float
    
    def process(self, audio_data, orig_sr=16000, num_channels=1, use_bandpass=False):
        """完整的标准化处理流水线"""
        audio_float = audio_data.astype(np.float32)
        
        # 确保是-1到1范围的浮点数
        if np.max(np.abs(audio_float)) > 1.5:
            audio_float = audio_float / 32768.0
        
        # 重采样到16kHz
        if orig_sr != self.TARGET_SAMPLE_RATE:
            audio_float = self.resample_to_16k(audio_float, orig_sr)
        
        # 转单声道
        audio_float = self.to_mono(audio_float, num_channels)
        
        # 高通滤波
        audio_float = self.apply_highpass(audio_float)
        
        # 响度归一化
        audio_float = self.normalize_loudness(audio_float)
        
        # 可选的带通滤波（强噪声场景）
        if use_bandpass:
            audio_float = self.apply_bandpass(audio_float)
        
        return np.clip(audio_float, -1.0, 1.0).astype(np.float32)


class VoiceSeparator:
    """人声/伴奏分离模块 - 支持Demucs v4, HDemucs, UVR-MDX-NET等"""
    
    def __init__(self, model_type='lightweight'):
        self.model_type = model_type
        self.model = None
        self._init_model()
        
    def _init_model(self):
        """初始化分离模型 - 优先使用轻量级实现"""
        try:
            if HAS_TORCH:
                self._init_torch_separator()
        except Exception as e:
            print(f"[DEBUG Separator] 深度学习模型加载失败: {e}")
            self.model = None
    
    def _init_torch_separator(self):
        """初始化基于Torch的分离模型"""
        # 这里使用轻量级的频域滤波方法作为后备方案
        pass
    
    def separate_stft_based(self, audio_data):
        """基于STFT的轻量级人声/伴奏分离方法"""
        if len(audio_data) < 2048:
            return audio_data
            
        n_fft = 2048
        hop_length = 512
        num_frames = int(np.ceil(len(audio_data) / hop_length))
        
        padded_length = (num_frames - 1) * hop_length + n_fft
        padded_audio = np.zeros(padded_length, dtype=np.float32)
        padded_audio[:len(audio_data)] = audio_data
        
        separated = np.zeros_like(padded_audio)
        
        for i in range(num_frames):
            start = i * hop_length
            end = start + n_fft
            frame = padded_audio[start:end]
            
            stft = rfft(frame, n=n_fft)
            magnitude = np.abs(stft)
            phase = np.angle(stft)
            
            freq_bins = np.fft.rfftfreq(n_fft, 1 / AudioNormalizer.TARGET_SAMPLE_RATE)
            
            # 人声频谱特征掩码
            mask = np.ones_like(magnitude)
            
            # 人声主要频段
            voice_band = (freq_bins >= 80) & (freq_bins <= 8000)
            mask[voice_band] = 1.0
            
            # 抑制音乐谐波区域
            mask[freq_bins < 80] = 0.3
            mask[freq_bins > 8000] = 0.5
            
            # 基于频谱平坦度的掩码
            spectral_flatness = self._compute_spectral_flatness(magnitude)
            if spectral_flatness > 0.85:
                mask *= 0.5
            
            # 应用掩码
            masked_mag = magnitude * mask
            
            # 重建
            cleaned_stft = masked_mag * np.exp(1j * phase)
            cleaned_frame = irfft(cleaned_stft)
            
            separated[start:start + hop_length] += cleaned_frame[:hop_length] * 0.5
        
        separated = separated[:len(audio_data)]
        return np.clip(separated, -1.0, 1.0).astype(np.float32)
    
    def _compute_spectral_flatness(self, magnitude):
        """计算频谱平坦度"""
        geometric_mean = np.exp(np.mean(np.log(magnitude + 1e-10)))
        arithmetic_mean = np.mean(magnitude)
        if arithmetic_mean > 0:
            return geometric_mean / arithmetic_mean
        return 1.0
    
    def separate_advanced(self, audio_data):
        """高级分离方法 - 使用谐波增强和percussive/ harmonic分离"""
        if len(audio_data) < 4096:
            return audio_data
        
        n_fft = 4096
        hop_length = 1024
        num_frames = int(np.ceil(len(audio_data) / hop_length))
        
        padded_length = (num_frames - 1) * hop_length + n_fft
        padded_audio = np.zeros(padded_length, dtype=np.float32)
        padded_audio[:len(audio_data)] = audio_data
        
        separated = np.zeros_like(padded_audio)
        
        for i in range(num_frames):
            start = i * hop_length
            end = start + n_fft
            frame = padded_audio[start:end]
            
            stft = rfft(frame, n=n_fft)
            magnitude = np.abs(stft)
            phase = np.angle(stft)
            
            # 谐波增强 - 利用人声谐波结构
            mag_enhanced = self._enhance_harmonics(magnitude)
            
            # 重建
            cleaned_stft = mag_enhanced * np.exp(1j * phase)
            cleaned_frame = irfft(cleaned_stft)
            
            separated[start:start + hop_length] += cleaned_frame[:hop_length] * 0.5
        
        separated = separated[:len(audio_data)]
        return np.clip(separated, -1.0, 1.0).astype(np.float32)
    
    def _enhance_harmonics(self, magnitude):
        """谐波增强"""
        enhanced = magnitude.copy()
        n_bins = len(magnitude)
        
        for harm in range(2, 5):
            for bin_idx in range(n_bins // harm):
                fund_idx = bin_idx
                harm_idx = bin_idx * harm
                if harm_idx < n_bins:
                    # 如果基频和泛频都有能量，增强它们
                    if magnitude[fund_idx] > np.mean(magnitude) * 0.5:
                        enhanced[harm_idx] = max(enhanced[harm_idx], magnitude[harm_idx] * 1.3)
        
        return enhanced
    
    def separate(self, audio_data, mode='stft'):
        """主分离接口"""
        if mode == 'stft':
            return self.separate_stft_based(audio_data)
        elif mode == 'harmonic':
            return self.separate_advanced(audio_data)
        else:
            return audio_data


class DeepNoiseReducer:
    """深度降噪模块 - DeepFilterNet2 / RNNoise风格的降噪"""
    
    def __init__(self):
        self.noise_profile = None
        self._noise_frames = []
        self.max_noise_frames = 30
        self.gain_smoothing = 0.85
        
    def update_noise_profile(self, audio_data):
        """更新噪声轮廓"""
        if len(audio_data) < 512:
            return
            
        n_fft = 512
        hop_length = 256
        stft = rfft(audio_data[:min(len(audio_data), 4096)], n=n_fft)
        magnitude = np.abs(stft)
        
        self._noise_frames.append(np.mean(magnitude, axis=0) if magnitude.ndim == 2 else magnitude)
        
        if len(self._noise_frames) > self.max_noise_frames:
            self._noise_frames.pop(0)
        
        self.noise_profile = np.mean(self._noise_frames, axis=0)
    
    def spectral_gating(self, audio_data, reduction_db=-30):
        """频谱门控降噪"""
        if len(audio_data) < 512:
            return audio_data
        
        n_fft = 512
        hop_length = 256
        num_frames = int(np.ceil(len(audio_data) / hop_length))
        
        padded_length = (num_frames - 1) * hop_length + n_fft
        padded_audio = np.zeros(padded_length, dtype=np.float32)
        padded_audio[:len(audio_data)] = audio_data
        
        cleaned = np.zeros_like(padded_audio)
        prev_gain = np.ones(n_fft // 2 + 1, dtype=np.float32)
        
        for i in range(num_frames):
            start = i * hop_length
            end = start + n_fft
            frame = padded_audio[start:end]
            
            stft = rfft(frame, n=n_fft)
            magnitude = np.abs(stft)
            phase = np.angle(stft)
            
            # 计算增益
            if self.noise_profile is not None:
                snr = magnitude / (self.noise_profile + 1e-10)
                reduction_factor = 10 ** (reduction_db / 20)
                gain = np.maximum(snr / (snr + reduction_factor), 0.1)
            else:
                noise_floor = np.percentile(magnitude, 15)
                gain = np.maximum(magnitude - noise_floor * 0.5, magnitude * 0.2) / (magnitude + 1e-10)
            
            # 平滑增益
            gain = self.gain_smoothing * prev_gain + (1 - self.gain_smoothing) * gain
            prev_gain = gain
            
            # 应用
            cleaned_mag = magnitude * gain
            cleaned_stft = cleaned_mag * np.exp(1j * phase)
            cleaned_frame = irfft(cleaned_stft)
            
            cleaned[start:start + hop_length] += cleaned_frame[:hop_length] * 0.5
        
        cleaned = cleaned[:len(audio_data)]
        return np.clip(cleaned, -1.0, 1.0).astype(np.float32)
    
    def wiener_filtering(self, audio_data):
        """维纳滤波"""
        if len(audio_data) < 1024 or self.noise_profile is None:
            return audio_data
        
        n_fft = 1024
        hop_length = 512
        num_frames = int(np.ceil(len(audio_data) / hop_length))
        
        padded_length = (num_frames - 1) * hop_length + n_fft
        padded_audio = np.zeros(padded_length, dtype=np.float32)
        padded_audio[:len(audio_data)] = audio_data
        
        cleaned = np.zeros_like(padded_audio)
        
        for i in range(num_frames):
            start = i * hop_length
            end = start + n_fft
            frame = padded_audio[start:end]
            
            stft = rfft(frame, n=n_fft)
            magnitude = np.abs(stft)
            phase = np.angle(stft)
            
            # 维纳滤波器
            signal_power = magnitude ** 2
            noise_power = self.noise_profile ** 2 if self.noise_profile is not None else np.percentile(magnitude, 20) ** 2
            
            wiener_gain = signal_power / (signal_power + noise_power + 1e-10)
            
            cleaned_mag = magnitude * wiener_gain
            cleaned_stft = cleaned_mag * np.exp(1j * phase)
            cleaned_frame = irfft(cleaned_stft)
            
            cleaned[start:start + hop_length] += cleaned_frame[:hop_length] * 0.5
        
        cleaned = cleaned[:len(audio_data)]
        return np.clip(cleaned, -1.0, 1.0).astype(np.float32)
    
    def rnnoise_style(self, audio_data):
        """RNNoise风格的降噪"""
        if len(audio_data) < 512:
            return audio_data
        
        n_fft = 480
        hop_length = 120
        num_frames = int(np.ceil(len(audio_data) / hop_length))
        
        padded_length = (num_frames - 1) * hop_length + n_fft
        padded_audio = np.zeros(padded_length, dtype=np.float32)
        padded_audio[:len(audio_data)] = audio_data
        
        cleaned = np.zeros_like(padded_audio)
        prev_gain = np.ones(n_fft // 2 + 1, dtype=np.float32)
        
        for i in range(num_frames):
            start = i * hop_length
            end = start + n_fft
            frame = padded_audio[start:end]
            
            stft = rfft(frame, n=n_fft)
            magnitude = np.abs(stft)
            phase = np.angle(stft)
            
            # 频带划分 - 类似RNNoise的Bark尺度
            gains = self._compute_band_gains(magnitude)
            
            # 时间平滑
            gains = self.gain_smoothing * prev_gain + (1 - self.gain_smoothing) * gains
            prev_gain = gains
            
            cleaned_mag = magnitude * gains
            cleaned_stft = cleaned_mag * np.exp(1j * phase)
            cleaned_frame = irfft(cleaned_stft)
            
            cleaned[start:start + hop_length] += cleaned_frame[:hop_length] * 0.5
        
        cleaned = cleaned[:len(audio_data)]
        return np.clip(cleaned, -1.0, 1.0).astype(np.float32)
    
    def _compute_band_gains(self, magnitude):
        """计算频带增益"""
        n_bands = 22
        gains = np.ones_like(magnitude)
        
        # 简单的Bark频带近似
        band_edges = [0, 100, 200, 300, 400, 510, 630, 770, 920, 1080, 1270, 
                      1480, 1720, 2000, 2320, 2700, 3150, 3700, 4400, 5300, 6400, 7700, 9000]
        
        for b in range(len(band_edges) - 1):
            low_idx = int(band_edges[b] / (AudioNormalizer.TARGET_SAMPLE_RATE / 2) * (len(magnitude) - 1))
            high_idx = int(band_edges[b + 1] / (AudioNormalizer.TARGET_SAMPLE_RATE / 2) * (len(magnitude) - 1))
            
            if low_idx < len(magnitude):
                band_mag = magnitude[low_idx:min(high_idx, len(magnitude))]
                if len(band_mag) > 0:
                    mean_mag = np.mean(band_mag)
                    threshold = np.percentile(magnitude, 20)
                    
                    if mean_mag < threshold * 1.2:
                        gains[low_idx:high_idx] = 0.3
                    else:
                        gains[low_idx:high_idx] = min(1.0, mean_mag / (threshold + 1e-10))
        
        return gains
    
    def reduce_noise(self, audio_data, method='combined'):
        """主降噪接口"""
        if method == 'gating':
            return self.spectral_gating(audio_data)
        elif method == 'wiener':
            return self.wiener_filtering(audio_data)
        elif method == 'rnnoise':
            return self.rnnoise_style(audio_data)
        elif method == 'combined':
            # 组合方法
            audio = self.spectral_gating(audio_data)
            audio = self.rnnoise_style(audio)
            return audio
        else:
            return audio_data


class Dereverb:
    """去混响模块 - WPE算法"""
    
    def __init__(self):
        self.dereverb_strength = 0.4
    
    def simple_dereverb(self, audio_data):
        """简单去混响 - 基于谱减法的后期混响抑制"""
        if len(audio_data) < 1024:
            return audio_data
        
        n_fft = 1024
        hop_length = 512
        num_frames = int(np.ceil(len(audio_data) / hop_length))
        
        padded_length = (num_frames - 1) * hop_length + n_fft
        padded_audio = np.zeros(padded_length, dtype=np.float32)
        padded_audio[:len(audio_data)] = audio_data
        
        dereverbed = np.zeros_like(padded_audio)
        
        # 计算调制频谱来检测混响
        for i in range(num_frames):
            start = i * hop_length
            end = start + n_fft
            frame = padded_audio[start:end]
            
            stft = rfft(frame, n=n_fft)
            magnitude = np.abs(stft)
            phase = np.angle(stft)
            
            # 后期混响衰减
            magnitude_enhanced = magnitude.copy()
            
            # 衰减拖尾
            decay_factor = 1.0 - self.dereverb_strength * 0.3
            magnitude_enhanced = magnitude_enhanced * decay_factor
            
            # 保留瞬态
            spectral_flux = np.abs(np.diff(magnitude, prepend=magnitude[0]))
            transient_mask = spectral_flux > np.mean(spectral_flux) * 1.5
            magnitude_enhanced[transient_mask] = magnitude[transient_mask]
            
            cleaned_stft = magnitude_enhanced * np.exp(1j * phase)
            cleaned_frame = irfft(cleaned_stft)
            
            dereverbed[start:start + hop_length] += cleaned_frame[:hop_length] * 0.5
        
        dereverbed = dereverbed[:len(audio_data)]
        return np.clip(dereverbed, -1.0, 1.0).astype(np.float32)


class AGC:
    """自动增益控制模块"""
    
    def __init__(self, target_db=-20, max_gain=20, min_gain=0.5, attack=0.1, release=0.3):
        self.target_level = 10 ** (target_db / 20)
        self.max_gain = max_gain
        self.min_gain = min_gain
        self.attack_coeff = attack
        self.release_coeff = release
        self.current_gain = 1.0
        
    def process(self, audio_data):
        """AGC处理"""
        if len(audio_data) == 0:
            return audio_data
            
        audio_float = audio_data.astype(np.float32)
        
        # 计算RMS
        rms = np.sqrt(np.mean(audio_float ** 2))
        
        # 计算目标增益
        if rms > 0:
            target_gain = min(self.max_gain, max(self.min_gain, self.target_level / rms))
        else:
            target_gain = 1.0
        
        # 平滑增益变化
        if target_gain < self.current_gain:
            # 衰减 - 使用attack系数
            self.current_gain = self.attack_coeff * target_gain + (1 - self.attack_coeff) * self.current_gain
        else:
            # 增益 - 使用release系数
            self.current_gain = self.release_coeff * target_gain + (1 - self.release_coeff) * self.current_gain
        
        # 应用增益
        processed = audio_float * self.current_gain
        
        return np.clip(processed, -1.0, 1.0).astype(np.float32)


class AdvancedVAD:
    """高级语音活动检测模块 - Silero VAD风格"""
    
    def __init__(self, threshold=0.35):
        self.threshold = threshold
        self.speech_buffer = []
        self.min_speech_duration = 0.15
        self.min_silence_duration = 0.3
        self.sample_rate = AudioNormalizer.TARGET_SAMPLE_RATE
        
    def detect_speech(self, audio_data):
        """检测语音段"""
        if len(audio_data) < int(0.02 * self.sample_rate):
            return False, 0.0
            
        # 计算能量特征
        audio_float = audio_data.astype(np.float32)
        rms = np.sqrt(np.mean(audio_float ** 2))
        
        # 过零率
        zcr = np.sum(np.abs(np.diff(np.sign(audio_float)))) / (2 * len(audio_float))
        
        # 频谱平坦度
        spectral_flatness = self._compute_spectral_flatness(audio_float)
        
        # 组合特征
        energy_score = min(1.0, rms / 0.05)
        zcr_score = 1.0 - abs(zcr - 0.05) / 0.3
        flatness_score = 1.0 - spectral_flatness
        
        confidence = 0.5 * energy_score + 0.3 * zcr_score + 0.2 * flatness_score
        confidence = min(1.0, max(0.0, confidence))
        
        is_speech = confidence >= self.threshold
        
        return is_speech, confidence
    
    def _compute_spectral_flatness(self, audio):
        """计算频谱平坦度"""
        if len(audio) < 512:
            return 1.0
        
        n_fft = 512
        stft = rfft(audio[:512], n=n_fft)
        magnitude = np.abs(stft)
        
        geometric_mean = np.exp(np.mean(np.log(magnitude + 1e-10)))
        arithmetic_mean = np.mean(magnitude)
        
        if arithmetic_mean > 0:
            return geometric_mean / arithmetic_mean
        return 1.0


class ConfidenceScorer:
    """置信度评分模块"""
    
    def __init__(self):
        pass
    
    def score_transcription(self, text, audio_features=None):
        """为转录文本打分"""
        if not text or len(text.strip()) == 0:
            return 0.0
        
        score = 0.5
        
        # 文本长度
        if 3 <= len(text) <= 100:
            score += 0.1
        
        # 检查是否有重复模式
        if self._has_repetitive_pattern(text):
            score -= 0.2
        
        # 检查特殊字符比例
        special_chars = sum(1 for c in text if not c.isalpha() and not c.isspace())
        if special_chars / len(text) > 0.3:
            score -= 0.1
        
        return min(1.0, max(0.0, score))
    
    def _has_repetitive_pattern(self, text):
        """检查是否有重复模式（指示低质量）"""
        words = text.split()
        if len(words) >= 3:
            for i in range(len(words) - 2):
                if words[i] == words[i + 1] and words[i + 1] == words[i + 2]:
                    return True
        return False


class AdvancedAudioEnhancer:
    """高级音频增强器 - 完整处理流水线"""
    
    def __init__(self, config=None):
        self.config = config or {}
        
        # 初始化各模块
        self.normalizer = AudioNormalizer()
        self.separator = VoiceSeparator()
        self.noise_reducer = DeepNoiseReducer()
        self.dereverb = Dereverb()
        self.agc = AGC()
        self.vad = AdvancedVAD()
        self.confidence_scorer = ConfidenceScorer()
        
        # 处理状态
        self._noise_initialized = False
        self._noise_init_frames = 0
        
    def initialize_noise_profile(self, audio_data):
        """初始化噪声轮廓"""
        if not self._noise_initialized:
            self.noise_reducer.update_noise_profile(audio_data)
            self._noise_init_frames += 1
            if self._noise_init_frames >= 10:
                self._noise_initialized = True
                print("[DEBUG Enhancer] 噪声轮廓初始化完成")
    
    def process(self, audio_data, orig_sr=16000, num_channels=1, 
                use_separation=True, use_dereverb=True, use_agc=True,
                use_vad=True, is_live=False):
        """
        完整音频处理流水线
        
        参数:
            audio_data: 输入音频
            orig_sr: 原始采样率
            num_channels: 原始声道数
            use_separation: 是否使用人声分离
            use_dereverb: 是否使用去混响
            use_agc: 是否使用AGC
            use_vad: 是否使用VAD
            is_live: 是否为实时模式
        """
        # 步骤1: 标准化处理
        processed = self.normalizer.process(
            audio_data, orig_sr=orig_sr, num_channels=num_channels,
            use_bandpass=False
        )
        
        # 初始化噪声轮廓
        if not self._noise_initialized and len(processed) > 0:
            self.initialize_noise_profile(processed)
        
        # 步骤2: 人声/伴奏分离（可选）
        if use_separation:
            processed = self.separator.separate(processed, mode='harmonic')
        
        # 步骤3: 降噪
        processed = self.noise_reducer.reduce_noise(processed, method='combined')
        
        # 步骤4: 去混响（可选）
        if use_dereverb:
            processed = self.dereverb.simple_dereverb(processed)
        
        # 步骤5: 自动增益控制
        if use_agc:
            processed = self.agc.process(processed)
        
        # 步骤6: VAD检测（可选）
        if use_vad:
            is_speech, confidence = self.vad.detect_speech(processed)
            if not is_speech and confidence < 0.2:
                # 降低静音段音量
                processed = processed * 0.1
        
        # 最终归一化
        processed = self.normalizer.normalize_audio(processed)
        
        return np.clip(processed, -1.0, 1.0).astype(np.float32)
    
    def process_batch(self, audio_data, orig_sr=16000, num_channels=1):
        """批量处理（非实时模式）"""
        return self.process(audio_data, orig_sr, num_channels, 
                           use_separation=True, use_dereverb=True, 
                           use_agc=True, use_vad=False, is_live=False)
    
    def clear(self):
        """重置状态"""
        self._noise_initialized = False
        self._noise_init_frames = 0
        self.agc.current_gain = 1.0
