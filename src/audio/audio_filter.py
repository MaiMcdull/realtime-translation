import numpy as np
from config import SAMPLE_RATE


class AudioFilter:
    def __init__(self):
        self.sample_rate = SAMPLE_RATE
        self.min_energy_threshold = 200

    def calculate_energy(self, audio_data):
        if len(audio_data) == 0:
            return 0.0
        return np.sqrt(np.mean(np.square(audio_data.astype(np.float32))))

    def filter_audio(self, audio_data):
        energy = self.calculate_energy(audio_data)
        print(f"[DEBUG Filter] 能量: {energy:.2f}")
        
        if energy < self.min_energy_threshold:
            return False, f"能量过低 ({energy:.2f})"
        
        return True, "通过"

    def filter_transcript(self, text):
        if not text or len(text.strip()) < 2:
            return False, "文本过短"
        
        return True, "通过"