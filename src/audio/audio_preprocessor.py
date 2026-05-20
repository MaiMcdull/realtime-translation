import numpy as np
from scipy import signal
from scipy.fft import rfft, irfft
from config import (
    SAMPLE_RATE, BANDPASS_LOW, BANDPASS_HIGH,
    ENABLE_F0_FEATURE
)


class AudioPreprocessor:
    TARGET_SAMPLE_RATE = 16000
    BANDPASS_LOW = BANDPASS_LOW
    BANDPASS_HIGH = BANDPASS_HIGH

    def __init__(self):
        self._bandpass_b = None
        self._bandpass_a = None
        self._preemph_coef = 0.97
        self._init_filters()

        self.noise_profile = None
        self.noise_frames = []
        self.max_noise_frames = 20
        self.noise_updated = False

        self.speech_detected = False
        self.speech_confidence = 0.0

        self.snr_levels = [0, 5, 10, 15, 20]
        self.noise_types = ['white', 'pink', 'brown', 'music', 'ambient']
        self._noise_manifest = {}

        self.prev_frame_energy = 0.0
        self.noise_floor = 0.001
        
        self.context_buffer = np.array([], dtype=np.float32)
        self.max_context_samples = int(0.2 * self.TARGET_SAMPLE_RATE)

    def _init_filters(self):
        nyquist = self.TARGET_SAMPLE_RATE / 2
        low = self.BANDPASS_LOW / nyquist
        high = self.BANDPASS_HIGH / nyquist
        self._bandpass_b, self._bandpass_a = signal.butter(8, [low, high], btype='band')

        self._notch_b, self._notch_a = signal.iirnotch(50, 30, self.TARGET_SAMPLE_RATE)
        self._notch_b2, self._notch_a2 = signal.iirnotch(100, 30, self.TARGET_SAMPLE_RATE)

    def resample_to_16k(self, audio_data, orig_sr):
        if orig_sr == self.TARGET_SAMPLE_RATE:
            return audio_data

        num_samples = int(len(audio_data) * self.TARGET_SAMPLE_RATE / orig_sr)
        resampled = signal.resample(audio_data, num_samples)
        return resampled.astype(np.float32)

    def normalize_audio(self, audio_data):
        if len(audio_data) == 0:
            return audio_data

        audio_float = audio_data.astype(np.float32)

        if audio_float.max() > 1.0:
            audio_float = audio_float / 32768.0
        else:
            audio_float = audio_float.copy()

        max_val = np.max(np.abs(audio_float))
        if max_val > 0:
            audio_float = audio_float / max_val * 0.9

        current_rms = np.sqrt(np.mean(audio_float ** 2))
        if current_rms > 0 and abs(current_rms - 0.15) > 0.01:
            target_rms = 0.15
            gain = min(6.0, max(0.15, target_rms / current_rms))
            audio_float = audio_float * gain

        return np.clip(audio_float, -1.0, 1.0).astype(np.float32)

    def apply_bandpass_filter(self, audio_data):
        if len(audio_data) < 4:
            return audio_data

        audio_float = audio_data.astype(np.float32)
        if audio_float.max() > 1.0:
            audio_float = audio_float / 32768.0

        try:
            filtered = signal.lfilter(self._bandpass_b, self._bandpass_a, audio_float)
            filtered = signal.lfilter(self._notch_b, self._notch_a, filtered)
            filtered = signal.lfilter(self._notch_b2, self._notch_a2, filtered)
        except Exception:
            filtered = audio_float

        return filtered.astype(np.float32)

    def _estimate_noise(self, audio_float):
        if len(audio_float) < 1024:
            return None

        n_fft = 512
        stft = rfft(audio_float, n=n_fft)
        magnitude = np.abs(stft)

        return np.mean(magnitude)

    def update_noise_profile(self, audio_data):
        if len(audio_data) < 512:
            return

        audio_float = audio_data.astype(np.float32)
        if audio_float.max() > 1.0:
            audio_float = audio_float / 32768.0

        noise_estimate = self._estimate_noise(audio_float)
        if noise_estimate is not None:
            self.noise_frames.append(noise_estimate)
            if len(self.noise_frames) > self.max_noise_frames:
                self.noise_frames.pop(0)
            self.noise_profile = np.mean(self.noise_frames)
            self.noise_updated = True

    def spectral_subtraction(self, audio_data, reduction_factor=0.6):
        if len(audio_data) < 1024:
            return audio_data

        audio_float = audio_data.astype(np.float32)
        if audio_float.max() > 1.0:
            audio_float = audio_float / 32768.0

        n_fft = 512
        hop_length = n_fft // 2
        num_frames = int(np.ceil(len(audio_float) / hop_length))
        
        padded_length = (num_frames - 1) * hop_length + n_fft
        padded_audio = np.zeros(padded_length, dtype=np.float32)
        padded_audio[:len(audio_float)] = audio_float

        cleaned_audio = np.zeros_like(padded_audio)

        for i in range(num_frames):
            start = i * hop_length
            end = start + n_fft
            frame = padded_audio[start:end]
            
            stft = rfft(frame, n=n_fft)
            magnitude = np.abs(stft)
            phase = np.angle(stft)

            if self.noise_profile is not None:
                noise_threshold = self.noise_profile * 1.8
                mask = magnitude > noise_threshold
                magnitude[~mask] = magnitude[~mask] * 0.1
                magnitude[mask] = np.maximum(magnitude[mask] - noise_threshold * reduction_factor, magnitude[mask] * 0.2)
            else:
                noise_floor = np.percentile(magnitude, 10)
                magnitude = np.maximum(magnitude - noise_floor * reduction_factor, magnitude * 0.3)

            cleaned_stft = magnitude * np.exp(1j * phase)
            cleaned_frame = irfft(cleaned_stft)
            cleaned_audio[start:start + hop_length] += cleaned_frame[:hop_length] * 0.5

        cleaned_audio = cleaned_audio[:len(audio_float)]

        return np.clip(cleaned_audio, -1.0, 1.0).astype(np.float32)

    def adaptive_filter(self, audio_data):
        if len(audio_data) < 1024:
            return audio_data

        audio_float = audio_data.astype(np.float32)
        if audio_float.max() > 1.0:
            audio_float = audio_float / 32768.0

        n_fft = 1024
        stft = rfft(audio_float, n=n_fft)
        magnitude = np.abs(stft)
        phase = np.angle(stft)

        freq_bins = np.fft.rfftfreq(n_fft, 1 / self.TARGET_SAMPLE_RATE)

        speech_mask = np.ones_like(magnitude, dtype=np.float32)

        speech_bands = (freq_bins >= 100) & (freq_bins <= 3000)
        mid_bands = (freq_bins > 3000) & (freq_bins <= 5000)
        noise_bands = (freq_bins > 5000) | ((freq_bins < 100) & (freq_bins > 0))

        speech_mask[speech_bands] = 1.0
        speech_mask[mid_bands] = 0.6
        speech_mask[noise_bands] = 0.25

        energy = magnitude ** 2
        spectral_energy = np.mean(energy)
        dynamic_threshold = np.percentile(energy, 65)

        low_energy_mask = energy < dynamic_threshold * 0.2
        speech_mask[low_energy_mask] *= 0.3

        for i in range(1, len(magnitude) - 1):
            ratio = magnitude[i] / (np.mean(magnitude[max(0, i-3):min(len(magnitude), i+4)]) + 1e-8)
            if ratio < 0.2:
                speech_mask[i] *= 0.5

        cleaned_magnitude = magnitude * speech_mask
        cleaned_stft = cleaned_magnitude * np.exp(1j * phase)
        cleaned_audio = irfft(cleaned_stft)

        cleaned_audio = cleaned_audio[:len(audio_float)]

        return np.clip(cleaned_audio, -1.0, 1.0).astype(np.float32)

    def speech_enhancement(self, audio_data):
        if len(audio_data) < 512:
            return audio_data

        audio_float = audio_data.astype(np.float32)
        if audio_float.max() > 1.0:
            audio_float = audio_float / 32768.0

        audio_float = self.apply_preemphasis(audio_float)

        alpha = 0.98
        noise_estimate = np.zeros_like(audio_float)
        noise_estimate[0] = audio_float[0] ** 2
        
        for i in range(1, len(audio_float)):
            noise_estimate[i] = alpha * noise_estimate[i-1] + (1 - alpha) * (audio_float[i] ** 2)

        gain = np.sqrt(np.maximum(noise_estimate * 0.1, audio_float ** 2)) / (np.sqrt(noise_estimate) + 1e-8)
        gain = np.clip(gain, 0.1, 3.0)
        
        enhanced_audio = audio_float * gain

        enhanced_audio = signal.lfilter([1, -0.6], [1], enhanced_audio)

        return np.clip(enhanced_audio, -1.0, 1.0).astype(np.float32)

    def generate_synthetic_noise(self, noise_type, length, sr=16000):
        if noise_type == 'white':
            noise = np.random.randn(length).astype(np.float32)
        elif noise_type == 'pink':
            white = np.random.randn(length).astype(np.float32)
            pink = np.cumsum(white)
            noise = pink / np.max(np.abs(pink))
        elif noise_type == 'brown':
            white = np.random.randn(length).astype(np.float32)
            brown = np.cumsum(white)
            noise = brown / np.max(np.abs(brown))
        elif noise_type == 'music':
            fundamental = 440 * (2 ** (np.random.randint(-12, 12) / 12))
            t = np.linspace(0, length / sr, length)
            noise = np.sin(2 * np.pi * fundamental * t).astype(np.float32)
            harmonics = np.random.randint(2, 5)
            for h in range(2, harmonics + 1):
                noise += 0.3 * np.sin(2 * np.pi * fundamental * h * t + np.random.rand()).astype(np.float32)
            noise += 0.1 * np.random.randn(length).astype(np.float32)
        elif noise_type == 'ambient':
            noise = np.random.randn(length).astype(np.float32) * 0.3
            low_freq = np.sin(2 * np.pi * 60 * np.linspace(0, length / sr, length))
            noise += 0.2 * low_freq.astype(np.float32)
        else:
            noise = np.random.randn(length).astype(np.float32) * 0.1

        return noise / (np.max(np.abs(noise)) + 1e-8)

    def inject_noise_at_snr(self, clean_audio, noise_type='white', target_snr_db=10):
        length = len(clean_audio)
        noise = self.generate_synthetic_noise(noise_type, length)

        clean_rms = np.sqrt(np.mean(clean_audio ** 2))
        noise_rms = np.sqrt(np.mean(noise ** 2))

        if noise_rms > 0:
            snr_linear = 10 ** (target_snr_db / 20)
            required_noise_rms = clean_rms / snr_linear
            noise = noise * (required_noise_rms / noise_rms)

        noisy_audio = clean_audio + noise
        return np.clip(noisy_audio, -1.0, 1.0).astype(np.float32)

    def simple_source_separation(self, audio_data):
        if len(audio_data) < 1024:
            return audio_data

        audio_float = audio_data.astype(np.float32)
        if audio_float.max() > 1.0:
            audio_float = audio_data / 32768.0

        n_fft = 1024
        stft = rfft(audio_float, n=n_fft)
        magnitude = np.abs(stft)
        phase = np.angle(stft)

        freq_bins = np.fft.rfftfreq(n_fft, 1 / self.TARGET_SAMPLE_RATE)

        speech_mask = np.ones_like(magnitude, dtype=np.float32)

        speech_bands = (freq_bins >= 80) & (freq_bins <= 2500)
        mid_bands = (freq_bins > 2500) & (freq_bins <= 4000)
        noise_bands = (freq_bins > 4000) | ((freq_bins < 80) & (freq_bins > 0))

        speech_mask[speech_bands] = 1.0
        speech_mask[mid_bands] = 0.8
        speech_mask[noise_bands] = 0.4

        energy = magnitude ** 2
        spectral_energy = np.mean(energy)
        dynamic_threshold = np.percentile(energy, 70)

        low_energy_mask = energy < dynamic_threshold * 0.3
        speech_mask[low_energy_mask] *= 0.5

        for i in range(len(magnitude) - 1):
            ratio = magnitude[i+1] / (magnitude[i] + 1e-8)
            if ratio > 3.0 or ratio < 0.33:
                speech_mask[i] *= 0.7

        cleaned_magnitude = magnitude * speech_mask
        cleaned_stft = cleaned_magnitude * np.exp(1j * phase)
        cleaned_audio = irfft(cleaned_stft)

        cleaned_audio = cleaned_audio[:len(audio_float)]

        return np.clip(cleaned_audio, -1.0, 1.0).astype(np.float32)

    def apply_preemphasis(self, audio_data):
        if len(audio_data) < 2:
            return audio_data

        audio_float = audio_data.astype(np.float32)
        if audio_float.max() > 1.0:
            audio_float = audio_float / 32768.0

        preemphasized = np.empty_like(audio_float)
        preemphasized[0] = audio_float[0]
        preemphasized[1:] = audio_float[1:] - self._preemph_coef * audio_float[:-1]

        return preemphasized.astype(np.float32)

    def apply_agc(self, audio_data, target_rms=0.15):
        if len(audio_data) == 0:
            return audio_data

        audio_float = audio_data.astype(np.float32)
        if audio_float.max() > 1.0:
            audio_float = audio_float / 32768.0

        rms = np.sqrt(np.mean(audio_float ** 2))
        if rms > 0:
            gain = min(8.0, max(0.1, target_rms / rms))
            audio_float = audio_float * gain

        return np.clip(audio_float, -1.0, 1.0).astype(np.float32)

    def detect_speech_presence(self, audio_data):
        if len(audio_data) < 512:
            return 0.0

        audio_float = audio_data.astype(np.float32)
        if audio_float.max() > 1.0:
            audio_float = audio_float / 32768.0

        zcr = np.sum(np.abs(np.diff(np.sign(audio_float)))) / (2 * len(audio_float))

        spectral_flatness = self._calculate_spectral_flatness(audio_float)

        rms = np.sqrt(np.mean(audio_float ** 2))

        speech_likelihood = 0.0

        if zcr > 0.03 and zcr < 0.4:
            speech_likelihood += 0.3

        if spectral_flatness < 0.7:
            speech_likelihood += 0.4

        if rms > 0.015:
            speech_likelihood += 0.3

        return min(1.0, speech_likelihood)

    def _calculate_spectral_flatness(self, audio_float):
        n_fft = 512
        stft = rfft(audio_float, n=n_fft)
        magnitude = np.abs(stft)

        geometric_mean = np.exp(np.mean(np.log(magnitude + 1e-10)))
        arithmetic_mean = np.mean(magnitude)

        if arithmetic_mean > 0:
            return geometric_mean / arithmetic_mean
        return 1.0

    def compute_f0_pitch(self, audio_data):
        if len(audio_data) < 512:
            return None

        audio_float = audio_data.astype(np.float32)
        if audio_float.max() > 1.0:
            audio_float = audio_float / 32768.0

        autocorr = np.correlate(audio_float, audio_float, mode='full')
        autocorr = autocorr[len(autocorr) // 2:]

        min_lag = int(0.001 * self.TARGET_SAMPLE_RATE)
        max_lag = int(0.02 * self.TARGET_SAMPLE_RATE)

        if max_lag >= len(autocorr):
            max_lag = len(autocorr) - 1

        if min_lag >= len(autocorr):
            return None

        peak_idx = np.argmax(autocorr[min_lag:max_lag]) + min_lag

        if peak_idx > 0:
            f0 = self.TARGET_SAMPLE_RATE / peak_idx
            if 50 < f0 < 500:
                return f0

        return None

    def detect_nonspeech_segments(self, audio_data):
        audio_float = audio_data.astype(np.float32)
        if audio_float.max() > 1.0:
            audio_float = audio_float / 32768.0

        rms = np.sqrt(np.mean(audio_float ** 2))

        zcr = np.sum(np.abs(np.diff(np.sign(audio_float)))) / (2 * len(audio_float))

        spectral_flatness = self._calculate_spectral_flatness(audio_float)

        is_music = False
        if spectral_flatness > 0.9 and zcr < 0.1:
            is_music = True

        is_silence = rms < 0.01

        is_noise = rms > 0.5 or zcr > 0.5

        return {
            'is_speech': not (is_music or is_silence or is_noise),
            'is_music': is_music,
            'is_silence': is_silence,
            'is_noise': is_noise,
            'confidence': self.speech_confidence,
            'rms': float(rms),
            'zcr': float(zcr),
            'spectral_flatness': float(spectral_flatness)
        }

    def process(self, audio_data, orig_sr=16000, inject_noise=False, noise_type='white', target_snr=15):
        if audio_data is None or len(audio_data) == 0:
            return audio_data

        audio_float = audio_data.astype(np.float32)
        if audio_float.max() > 1.0:
            audio_float = audio_float / 32768.0

        if orig_sr != self.TARGET_SAMPLE_RATE:
            audio_float = self.resample_to_16k(audio_float, orig_sr)

        audio_float = self.apply_bandpass_filter(audio_float)

        speech_confidence = self.detect_speech_presence(audio_float)
        self.speech_confidence = speech_confidence

        if speech_confidence < 0.3:
            self.update_noise_profile(audio_float)

        audio_float = self.spectral_subtraction(audio_float)
        audio_float = self.adaptive_filter(audio_float)
        audio_float = self.speech_enhancement(audio_float)

        audio_float = self.normalize_audio(audio_float)
        audio_float = self.apply_agc(audio_float)

        return audio_float

    def process_streaming_chunk(self, audio_chunk, orig_sr=16000):
        return self.process(audio_chunk, orig_sr)

    def analyze_audio_quality(self, audio_data):
        if len(audio_data) == 0:
            return None

        audio_float = audio_data.astype(np.float32)
        if audio_float.max() > 1.0:
            audio_float = audio_float / 32768.0

        rms = np.sqrt(np.mean(audio_float ** 2))
        zcr = np.sum(np.abs(np.diff(np.sign(audio_float)))) / (2 * len(audio_float))

        f0 = self.compute_f0_pitch(audio_float)

        segment_info = self.detect_nonspeech_segments(audio_data)

        return {
            'rms': float(rms),
            'peak_amplitude': float(np.max(np.abs(audio_float))),
            'zero_crossing_rate': float(zcr),
            'energy': float(np.sum(audio_float ** 2)),
            'speech_confidence': self.speech_confidence,
            'f0_pitch': float(f0) if f0 else None,
            'segment_type': 'speech' if segment_info['is_speech'] else ('music' if segment_info['is_music'] else ('silence' if segment_info['is_silence'] else 'noise')),
            'snr_estimate': self._estimate_snr(audio_float)
        }

    def _estimate_snr(self, audio_float):
        if self.noise_profile is not None:
            signal_rms = np.sqrt(np.mean(audio_float ** 2))
            noise_rms = self.noise_profile / 1000
            if noise_rms > 0:
                snr_db = 20 * np.log10(signal_rms / noise_rms)
                return max(0, min(40, snr_db))
        return 20
    
    def light_source_separation(self, audio_data):
        if len(audio_data) < 2048:
            return audio_data
        
        audio_float = audio_data.astype(np.float32)
        if audio_float.max() > 1.0:
            audio_float = audio_float / 32768.0
        
        n_fft = 2048
        hop_length = 512
        num_frames = int(np.ceil(len(audio_float) / hop_length))
        
        padded_length = (num_frames - 1) * hop_length + n_fft
        padded_audio = np.zeros(padded_length, dtype=np.float32)
        padded_audio[:len(audio_float)] = audio_float
        
        separated_audio = np.zeros_like(padded_audio)
        
        for i in range(num_frames):
            start = i * hop_length
            end = start + n_fft
            frame = padded_audio[start:end]
            
            stft = rfft(frame, n=n_fft)
            magnitude = np.abs(stft)
            phase = np.angle(stft)
            
            freq_bins = np.fft.rfftfreq(n_fft, 1 / self.TARGET_SAMPLE_RATE)
            
            speech_mask = np.ones_like(magnitude)
            
            speech_band = (freq_bins >= 80) & (freq_bins <= 3500)
            mid_band = (freq_bins > 3500) & (freq_bins <= 5000)
            music_band = (freq_bins > 5000) | (freq_bins < 80)
            
            speech_mask[speech_band] = 1.0
            speech_mask[mid_band] = 0.7
            speech_mask[music_band] = 0.3
            
            spectral_flatness = self._calculate_frame_spectral_flatness(magnitude)
            
            if spectral_flatness > 0.85:
                speech_mask *= 0.5
            
            energy = magnitude ** 2
            mean_energy = np.mean(energy)
            low_energy_mask = energy < mean_energy * 0.3
            speech_mask[low_energy_mask] *= 0.4
            
            cleaned_magnitude = magnitude * speech_mask
            cleaned_stft = cleaned_magnitude * np.exp(1j * phase)
            cleaned_frame = irfft(cleaned_stft)
            
            separated_audio[start:start + hop_length] += cleaned_frame[:hop_length] * 0.5
        
        separated_audio = separated_audio[:len(audio_float)]
        
        return np.clip(separated_audio, -1.0, 1.0).astype(np.float32)
    
    def _calculate_frame_spectral_flatness(self, magnitude):
        geometric_mean = np.exp(np.mean(np.log(magnitude + 1e-10)))
        arithmetic_mean = np.mean(magnitude)
        if arithmetic_mean > 0:
            return geometric_mean / arithmetic_mean
        return 1.0
    
    def extract_f0_contour(self, audio_data):
        if len(audio_data) < 1024 or not ENABLE_F0_FEATURE:
            return None
        
        audio_float = audio_data.astype(np.float32)
        if audio_float.max() > 1.0:
            audio_float = audio_float / 32768.0
        
        hop_size = 256
        f0_list = []
        
        for i in range(0, len(audio_float) - 1024, hop_size):
            frame = audio_float[i:i + 1024]
            f0 = self.compute_f0_pitch(frame)
            if f0 is not None:
                f0_list.append(f0)
        
        if f0_list:
            return {
                'f0_mean': np.mean(f0_list),
                'f0_std': np.std(f0_list),
                'f0_min': np.min(f0_list),
                'f0_max': np.max(f0_list),
                'f0_contour': f0_list
            }
        return None
    
    def rnn_noise_reduction(self, audio_data):
        if len(audio_data) < 512:
            return audio_data
        
        audio_float = audio_data.astype(np.float32)
        if audio_float.max() > 1.0:
            audio_float = audio_float / 32768.0
        
        n_fft = 512
        hop_length = 256
        num_frames = int(np.ceil(len(audio_float) / hop_length))
        
        padded_length = (num_frames - 1) * hop_length + n_fft
        padded_audio = np.zeros(padded_length, dtype=np.float32)
        padded_audio[:len(audio_float)] = audio_float
        
        cleaned_audio = np.zeros_like(padded_audio)
        
        prev_gain = np.ones(n_fft // 2 + 1, dtype=np.float32)
        alpha = 0.9
        
        for i in range(num_frames):
            start = i * hop_length
            end = start + n_fft
            frame = padded_audio[start:end]
            
            stft = rfft(frame, n=n_fft)
            magnitude = np.abs(stft)
            phase = np.angle(stft)
            
            if self.noise_profile is not None:
                noise_threshold = self.noise_profile * 1.5
                gain = np.maximum(magnitude - noise_threshold, magnitude * 0.2) / (magnitude + 1e-8)
            else:
                noise_floor = np.percentile(magnitude, 15)
                gain = np.maximum(magnitude - noise_floor, magnitude * 0.3) / (magnitude + 1e-8)
            
            smoothed_gain = alpha * prev_gain + (1 - alpha) * gain
            prev_gain = smoothed_gain
            
            cleaned_magnitude = magnitude * smoothed_gain
            cleaned_stft = cleaned_magnitude * np.exp(1j * phase)
            cleaned_frame = irfft(cleaned_stft)
            
            cleaned_audio[start:start + hop_length] += cleaned_frame[:hop_length] * 0.5
        
        cleaned_audio = cleaned_audio[:len(audio_float)]
        
        return np.clip(cleaned_audio, -1.0, 1.0).astype(np.float32)
    
    def process_optimized(self, audio_data, orig_sr=16000):
        if audio_data is None or len(audio_data) == 0:
            return audio_data
        
        audio_float = audio_data.astype(np.float32)
        if audio_float.max() > 1.0:
            audio_float = audio_float / 32768.0
        
        if orig_sr != self.TARGET_SAMPLE_RATE:
            audio_float = self.resample_to_16k(audio_float, orig_sr)
        
        audio_float = self.apply_bandpass_filter(audio_float)
        
        speech_confidence = self.detect_speech_presence(audio_float)
        self.speech_confidence = speech_confidence
        
        if speech_confidence < 0.3:
            self.update_noise_profile(audio_float)
        
        audio_float = self.light_source_separation(audio_float)
        audio_float = self.rnn_noise_reduction(audio_float)
        audio_float = self.speech_enhancement(audio_float)
        audio_float = self.normalize_audio(audio_float)
        audio_float = self.apply_agc(audio_float)
        
        return audio_float
    
    def add_context_buffer(self, audio_data):
        audio_float = audio_data.astype(np.float32)
        if audio_float.max() > 1.0:
            audio_float = audio_float / 32768.0
        
        combined = np.concatenate([self.context_buffer, audio_float])
        
        if len(combined) > self.max_context_samples + len(audio_float):
            self.context_buffer = audio_float[-self.max_context_samples:]
        else:
            self.context_buffer = combined[-self.max_context_samples:]
        
        return combined
