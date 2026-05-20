import numpy as np
import librosa
from config import SAMPLE_RATE


class VoiceDetector:
    def __init__(self):
        self.sample_rate = SAMPLE_RATE
        self.min_fundamental_freq = 80
        self.max_fundamental_freq = 300
        self.min_harmonic_ratio = 0.3
        self.min_confidence = 0.5
        
        self.spectral_centroid_history = []
        self.zero_crossing_rate_history = []
        self.energy_history = []

    def detect_fundamental_frequency(self, audio_data):
        """检测基频（人声特征）"""
        if len(audio_data) < 1024:
            return 0.0, 0.0
        
        audio_float = audio_data.astype(np.float32) / 32768.0
        
        f0, _, _ = librosa.pyin(
            audio_float,
            fmin=self.min_fundamental_freq,
            fmax=self.max_fundamental_freq,
            sr=self.sample_rate
        )
        
        valid_f0 = f0[~np.isnan(f0)]
        if len(valid_f0) > 0:
            avg_f0 = np.mean(valid_f0)
            confidence = len(valid_f0) / len(f0)
            return avg_f0, confidence
        return 0.0, 0.0

    def calculate_harmonic_ratio(self, audio_data):
        """计算谐波比（人声谐波特征）"""
        if len(audio_data) < 1024:
            return 0.0
        
        audio_float = audio_data.astype(np.float32) / 32768.0
        
        stft = librosa.stft(audio_float, n_fft=512)
        magnitude = np.abs(stft)
        
        harmonic_ratio = 0.0
        for i in range(1, 5):
            if i * 100 < magnitude.shape[0]:
                harmonic_ratio += np.mean(magnitude[i * 100, :])
        
        return harmonic_ratio / np.mean(magnitude) if np.mean(magnitude) > 0 else 0.0

    def analyze_spectral_features(self, audio_data):
        """分析频谱特征"""
        if len(audio_data) < 512:
            return {'centroid': 0.0, 'zcr': 0.0}
        
        audio_float = audio_data.astype(np.float32) / 32768.0
        
        spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=audio_float, sr=self.sample_rate))
        zero_crossing_rate = np.mean(librosa.feature.zero_crossing_rate(audio_float))
        
        return {
            'centroid': spectral_centroid,
            'zcr': zero_crossing_rate
        }

    def is_voice(self, audio_data):
        """综合判断是否为人声"""
        if len(audio_data) < 1024:
            return False, 0.0
        
        f0, f0_confidence = self.detect_fundamental_frequency(audio_data)
        harmonic_ratio = self.calculate_harmonic_ratio(audio_data)
        features = self.analyze_spectral_features(audio_data)
        
        score = 0.0
        weight_sum = 0.0
        
        if f0 > 0:
            score += f0_confidence * 0.4
            weight_sum += 0.4
        
        if harmonic_ratio > self.min_harmonic_ratio:
            score += min(harmonic_ratio, 1.0) * 0.3
            weight_sum += 0.3
        
        centroid = features['centroid']
        if 1000 < centroid < 4000:
            score += 0.2
            weight_sum += 0.2
        
        if weight_sum > 0:
            confidence = score / weight_sum
        else:
            confidence = 0.0
        
        is_voice = confidence >= self.min_confidence
        
        print(f"[DEBUG VoiceDetector] f0={f0:.1f}Hz, harmonic_ratio={harmonic_ratio:.3f}, "
              f"centroid={centroid:.1f}Hz, confidence={confidence:.3f}, is_voice={is_voice}")
        
        return is_voice, confidence

    def update_statistics(self, audio_data):
        """更新统计信息用于自适应"""
        features = self.analyze_spectral_features(audio_data)
        energy = np.sqrt(np.mean(np.square(audio_data.astype(np.float32))))
        
        self.spectral_centroid_history.append(features['centroid'])
        self.zero_crossing_rate_history.append(features['zcr'])
        self.energy_history.append(energy)
        
        if len(self.spectral_centroid_history) > 30:
            self.spectral_centroid_history.pop(0)
            self.zero_crossing_rate_history.pop(0)
            self.energy_history.pop(0)

    def get_adaptive_threshold(self):
        """获取自适应阈值"""
        if len(self.energy_history) > 0:
            avg_energy = np.mean(self.energy_history)
            std_energy = np.std(self.energy_history) if len(self.energy_history) > 1 else 0
            return avg_energy + std_energy * 2
        return 500