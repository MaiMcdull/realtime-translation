import numpy as np
import os
import torch
import time
import re
from transformers import pipeline
from config import (
    SAMPLE_RATE,
    ASR_MODEL_NAME,
    LOCAL_MODEL_DIR,
    BEAM_SIZE,
    TEMPERATURE,
    CHUNK_SIZE,
    NO_REPEAT_NGRAM_SIZE,
    EARLY_STOPPING,
    LENGTH_PENALTY,
    REPETITION_PENALTY,
    STREAMING_CHUNK_DURATION,
    STREAMING_OVERLAP_DURATION,
    DOMAIN_VOCABULARY
)
from src.asr.text_postprocessor import TextPostprocessor
from src.asr.hotword_booster import HotwordBooster, AdaptiveNoiseGate


NOISE_TOKENS = ['<noise>', '<music>', '<ambient>', '<silence>', '[noise]', '[music]', '[silence]', '[âm nhạc]', '[tiếng ồn]']


class PhoWhisperASR:
    def __init__(self):
        self.pipe = None
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.context_window = []
        self.max_context_len = 5
        self.previous_transcript = ""
        self.postprocessor = TextPostprocessor()
        self.audio_buffer = np.array([], dtype=np.float32)
        self.max_buffer_samples = int(STREAMING_CHUNK_DURATION * SAMPLE_RATE * 1.5)
        self._init_domain_vocabulary()

        self.hotword_booster: HotwordBooster = None
        self.noise_gate = AdaptiveNoiseGate()
        self._last_confidence = 0.0

        self.load_model()

        if self.is_loaded():
            self.warm_up()
            self._init_hotword_booster()

    def _init_domain_vocabulary(self):
        self.domain_words = set(DOMAIN_VOCABULARY)

    def _init_hotword_booster(self):
        """Initialize hotword booster with domain vocabulary."""
        try:
            self.hotword_booster = HotwordBooster(self.pipe.tokenizer, default_boost=5.0)
            hotwords = list(DOMAIN_VOCABULARY)
            # Also load from JSON
            import json
            data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'data')
            vocab_path = os.path.join(data_dir, 'domain_vocabulary.json')
            if os.path.exists(vocab_path):
                self.hotword_booster.load_from_json(vocab_path)
            else:
                self.hotword_booster.load_hotwords(hotwords)
        except Exception as e:
            print(f"[ASR] Hotword booster init failed: {e}")
            self.hotword_booster = None

    def load_model(self):
        try:
            model_path = LOCAL_MODEL_DIR

            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Local model directory not found: {model_path}")
            
            if len(os.listdir(model_path)) == 0:
                raise FileNotFoundError(f"Local model directory is empty: {model_path}")

            print(f"[ASR] Loading PhoWhisper model from local: {model_path}")
            model_name = model_path

            print(f"[ASR] Using device: {self.device}")

            torch_dtype = torch.float16 if self.device == "cuda:0" else torch.float32

            self.pipe = pipeline(
                "automatic-speech-recognition",
                model=model_name,
                max_new_tokens=256,
                chunk_length_s=CHUNK_SIZE,
                batch_size=16,
                return_timestamps=False,
                device=self.device,
                torch_dtype=torch_dtype
            )

            print(f"[ASR] Successfully loaded PhoWhisper model on {self.device}")
            print(f"[ASR] Configuration: chunk_length_s={CHUNK_SIZE}, batch_size=16, max_new_tokens=256")

        except Exception as e:
            print(f"[ASR ERROR] Failed to load PhoWhisper model: {e}")
            import traceback
            traceback.print_exc()
            self.pipe = None

    def warm_up(self):
        try:
            print("[ASR] Warming up model...")

            if self.pipe.tokenizer and self.pipe.tokenizer.pad_token_id is None:
                self.pipe.tokenizer.pad_token_id = self.pipe.model.config.eos_token_id
                print("[ASR] Fixed pad_token issue")

            warm_up_audio = np.random.randn(int(SAMPLE_RATE * 2.0)).astype(np.float32)

            forced_decoder_ids = self.pipe.tokenizer.get_decoder_prompt_ids(language="vi", task="transcribe")
            
            start = time.time()
            for _ in range(3):
                self.pipe(warm_up_audio, generate_kwargs={"forced_decoder_ids": forced_decoder_ids})
            elapsed = time.time() - start

            print(f"[ASR] Warm-up completed in {elapsed:.2f}s")
        except Exception as e:
            print(f"[ASR WARNING] Warm-up failed: {e}")

    def is_loaded(self):
        return self.pipe is not None

    def _detect_noise_transcript(self, text):
        text_lower = text.lower().strip()

        if text_lower in ['[âm nhạc]', '[music]', '[noise]', '[âm thanh]', '[sound]', 'mmm', 'uhhh', 'uhm', 'ahh', 'ohh', '[silence]', '[tiếng ồn]']:
            return True

        if re.match(r'^[a-z\s]+$', text_lower) and len(text_lower) < 5:
            common_words = ['tôi', 'bạn', 'anh', 'chị', 'em', 'ông', 'bà', 'cô', 'họ', 'chúng', 'nó', 'nhà', 'về', 'đi', 'là', 'của', 'với', 'và', 'còn', 'mà']
            if text_lower not in common_words:
                return True

        if text_lower.startswith('[') and text_lower.endswith(']'):
            return True

        return False

    def _filter_noise_tokens(self, text):
        for token in NOISE_TOKENS:
            text = text.replace(token, '')
        return text

    def _detect_segment_type(self, text):
        text_lower = text.lower()

        if self._detect_noise_transcript(text):
            return 'noise'

        if text_lower.startswith('[âm nhạc]') or text_lower.startswith('[music]'):
            return 'music'

        if text_lower.startswith('[tiếng ồn]') or text_lower.startswith('[noise]'):
            return 'noise'

        vowel_count = sum(1 for c in text_lower if c in 'aeiouàáảãạèéẻẽẹìíỉĩịòóỏõọùúủũụỳýỷỹỵâấẩẫậêếểễệôốổỗộơớởỡợưứửữự')
        zcr_estimate = vowel_count / max(len(text_lower), 1)

        if zcr_estimate < 0.1 and len(text_lower) < 10:
            return 'noise'

        return 'speech'

    def _apply_context_memory(self, current_text):
        if not current_text.strip():
            return current_text

        if self.previous_transcript:
            last_words = self.previous_transcript.split()[-3:] if self.previous_transcript.split() else []
            current_words = current_text.split()

            if last_words and current_words:
                for i in range(min(len(last_words), len(current_words)), 0, -1):
                    if ' '.join(last_words[-i:]) == ' '.join(current_words[:i]):
                        current_text = ' '.join(current_words[i:])
                        break

        self.previous_transcript = current_text

        return current_text

    def _clean_transcript(self, text):
        text = self._filter_noise_tokens(text)

        if self._detect_noise_transcript(text):
            return ""

        segment_type = self._detect_segment_type(text)
        if segment_type == 'noise':
            return ""

        text = re.sub(r'<\|[\w\|]+\|>', '', text)

        text = text.replace("  ", " ").strip()
        text = text.replace(" . ", ". ").replace(" , ", ", ")

        text = re.sub(r'^\s*[\.,!?]\s*', '', text)
        text = re.sub(r'\s*[\.,!?]\s*$', '', text)

        return text

    def transcribe(self, audio_data, return_segment_type=False, use_postprocessing=True):
        if self.pipe is None:
            return "[Model not loaded]"

        if audio_data is None or len(audio_data) == 0:
            return ""

        audio_float = audio_data.astype(np.float32)

        audio_duration = len(audio_float) / SAMPLE_RATE

        # Adaptive noise gate update
        rms = float(np.sqrt(np.mean(audio_float ** 2)))
        self.noise_gate.update(rms)

        if audio_duration < 0.25:
            print(f"[ASR DEBUG] Audio too short ({audio_duration:.2f}s), skipping")
            return ""

        # Adjust decode params based on audio quality
        gate_factor = self.noise_gate.get_gate_factor(rms)
        adaptive_beam = max(4, min(BEAM_SIZE, int(BEAM_SIZE * gate_factor + 3)))

        try:
            forced_decoder_ids = self.pipe.tokenizer.get_decoder_prompt_ids(language="vi", task="transcribe")

            generate_kwargs = {
                "forced_decoder_ids": forced_decoder_ids,
                "condition_on_prev_tokens": True,
                "num_beams": adaptive_beam,
                "temperature": 0.01,
                "no_repeat_ngram_size": NO_REPEAT_NGRAM_SIZE,
                "early_stopping": EARLY_STOPPING,
                "length_penalty": 1.5,
                "repetition_penalty": 1.2,
                "do_sample": False,
                "max_new_tokens": 256
            }

            result = self.pipe(
                audio_float,
                generate_kwargs=generate_kwargs
            )

            text = result.get("text", "").strip()

            # Multi-factor confidence score
            self._last_confidence = self._compute_confidence(audio_float, text, gate_factor)
            print(f"[ASR] Confidence: {self._last_confidence:.2f}")

            text = self._enhanced_clean(text)

            segment_type = self._detect_segment_type(text)

            # Set hotword context based on detected domain
            if self.hotword_booster and segment_type == 'speech':
                detected_domain = self._detect_domain_from_text(text)
                if detected_domain:
                    self.hotword_booster.set_context_domain(detected_domain)

            text = self._clean_transcript(text)

            if use_postprocessing:
                text = self.postprocessor.process(text)

            text = self._apply_context_memory(text)

            if return_segment_type:
                return text, segment_type

            return text

        except Exception as e:
            print(f"[ASR ERROR] Transcription failed: {e}")
            import traceback
            traceback.print_exc()
            return ""
    
    def _enhanced_clean(self, text):
        """增强文本清理"""
        if not text:
            return text
            
        # 去除多余空格
        text = re.sub(r'\s+', ' ', text).strip()
        
        # 修复常见的越南语字符错误
        text = text.replace('`', '')
        text = text.replace("''", '"')
        text = text.replace('""', '"')
        
        # 修复连字符问题
        text = re.sub(r'-+', '-', text)
        
        # 修复重复标点
        text = re.sub(r'([.,!?])\1+', r'\1', text)
        
        # 修复单词间的标点
        text = re.sub(r'(\w)\.(\w)', r'\1. \2', text)
        
        # 移除开头的标点
        text = re.sub(r'^[.,!?;:]+', '', text)
        
        # 移除结尾的标点（保留一个）
        text = re.sub(r'[.,!?;:]+$', '', text)
        
        return text.strip()

    def transcribe_streaming(self, audio_chunk, is_final=False):
        self.audio_buffer = np.concatenate([self.audio_buffer, audio_chunk.astype(np.float32)])
        
        if len(self.audio_buffer) > self.max_buffer_samples:
            self.audio_buffer = self.audio_buffer[-self.max_buffer_samples:]
        
        result = ""
        
        if len(self.audio_buffer) >= int(STREAMING_CHUNK_DURATION * SAMPLE_RATE * 0.8) or is_final:
            result = self.transcribe(self.audio_buffer)
            
            if is_final:
                self.audio_buffer = np.array([], dtype=np.float32)
                self.previous_transcript = ""
            else:
                overlap_samples = int(STREAMING_OVERLAP_DURATION * SAMPLE_RATE)
                if len(self.audio_buffer) > overlap_samples:
                    self.audio_buffer = self.audio_buffer[-overlap_samples:]

        return result

    def transcribe_with_overlap(self, audio_data, chunk_duration=None, overlap_duration=None):
        if chunk_duration is None:
            chunk_duration = STREAMING_CHUNK_DURATION
        if overlap_duration is None:
            overlap_duration = STREAMING_OVERLAP_DURATION
            
        if audio_data is None or len(audio_data) == 0:
            return ""

        chunk_samples = int(chunk_duration * SAMPLE_RATE)
        overlap_samples = int(overlap_duration * SAMPLE_RATE)

        audio_float = audio_data.astype(np.float32)
        total_samples = len(audio_float)
        results = []

        position = 0
        while position < total_samples:
            end_position = min(position + chunk_samples, total_samples)
            chunk = audio_float[position:end_position]

            if len(chunk) < int(0.5 * SAMPLE_RATE):
                break

            text = self.transcribe(chunk)
            if text and not self._detect_noise_transcript(text):
                results.append(text)

            if end_position >= total_samples:
                break

            position = end_position - overlap_samples
            if position < 0:
                position = 0

        if results:
            combined = results[0]
            for result in results[1:]:
                combined = self.postprocessor.process_streaming(result, combined)
            return combined
        return ""

    def get_audio_features(self, audio_data):
        if audio_data is None or len(audio_data) == 0:
            return None

        audio_float = audio_data.astype(np.float32)
        if audio_float.max() > 1.0:
            audio_float = audio_float / 32768.0

        rms = np.sqrt(np.mean(audio_float ** 2))
        zcr = np.sum(np.abs(np.diff(np.sign(audio_float)))) / (2 * len(audio_float))

        n_fft = 512
        stft = np.abs(np.fft.rfft(audio_float[:n_fft] if len(audio_float) >= n_fft else audio_float))
        spectral_centroid = np.sum(np.arange(len(stft)) * stft) / (np.sum(stft) + 1e-8)

        return {
            'rms': float(rms),
            'zcr': float(zcr),
            'spectral_centroid': float(spectral_centroid),
            'duration': len(audio_float) / SAMPLE_RATE
        }

    def _compute_confidence(self, audio_float: np.ndarray, text: str, gate_factor: float) -> float:
        """
        Multi-factor ASR confidence:
        - Audio quality (gate_factor): 25%
        - Vietnamese character ratio: 35%
        - Text duration appropriateness: 25%
        - Post-processing correction rate: 15%
        """
        score = 0.0

        # 1. Audio quality (0-1 from noise gate)
        score += 0.25 * gate_factor

        # 2. Vietnamese character ratio (higher = more likely valid text)
        if text:
            viet_chars = sum(1 for c in text if ord(c) > 127 or c in 'àáảãạâấẩẫậăắẳẵặèéẻẽẹêếểễệìíỉĩịòóỏõọôốổỗộơớởỡợùúủũụưứửữựỳýỷỹỵđĐ')
            total = len(text)
            viet_ratio = min(1.0, viet_chars / max(1, total) * 1.5)
            score += 0.35 * viet_ratio
        else:
            score += 0.0  # No text = zero for this factor

        # 3. Duration appropriateness: Vietnamese speech ~3-6 chars/sec
        duration = len(audio_float) / SAMPLE_RATE
        chars_per_sec = len(text) / max(0.1, duration) if text else 0
        if 2.0 <= chars_per_sec <= 8.0:
            duration_score = 1.0
        elif chars_per_sec < 2.0:
            duration_score = chars_per_sec / 2.0
        else:
            duration_score = max(0.0, 1.0 - (chars_per_sec - 8.0) / 10.0)
        score += 0.25 * duration_score

        # 4. Post-processing correction rate (fewer corrections = higher confidence)
        correction_penalty = 0.0
        # estimate: if the raw text needed heavy post-processing, it was less reliable
        raw_text = text
        processed = self.postprocessor.process(raw_text) if raw_text else ""
        if raw_text and processed:
            raw_words = set(raw_text.lower().split())
            proc_words = set(processed.lower().split())
            if raw_words:
                overlap = len(raw_words & proc_words) / len(raw_words)
                correction_penalty = (1.0 - overlap) * 0.5
        score += 0.15 * max(0.0, 1.0 - correction_penalty)

        return float(min(1.0, max(0.0, score)))

    def _detect_domain_from_text(self, text: str) -> str:
        """Detect the likely domain from text content for hotword context."""
        text_lower = text.lower()
        domain_keywords = {
            'education': ['trường', 'đại học', 'giáo sư', 'sinh viên', 'tuyển sinh', 'học', 'thi', 'gaokao'],
            'politics': ['chính phủ', 'quốc hội', 'chính sách', 'bầu cử', 'ngoại giao', 'đảng'],
            'sports': ['bóng đá', 'vận động', 'giải', 'vô địch', 'huy chương', 'world cup'],
            'technology': ['công nghệ', 'drone', 'máy học', 'trí tuệ', 'số hóa', 'internet'],
            'food': ['phở', 'bánh', 'cơm', 'nhà hàng', 'quán', 'món'],
            'religion': ['chùa', 'phật', 'thánh', 'kinh', 'cầu nguyện', 'nhà thờ'],
            'culture': ['truyền thống', 'lễ hội', 'nghệ thuật', 'âm nhạc', 'văn học', 'di sản'],
        }
        scores = {}
        for domain, keywords in domain_keywords.items():
            score = sum(1 for kw in keywords if kw in text_lower)
            if score > 0:
                scores[domain] = score
        if scores:
            return max(scores, key=scores.get)
        return ""

    def get_last_confidence(self) -> float:
        return self._last_confidence

    def close(self):
        if self.pipe:
            del self.pipe
            self.pipe = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print("[ASR] CUDA cache cleared")
