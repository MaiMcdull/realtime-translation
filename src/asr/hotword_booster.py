"""
Hotword Boosting for Whisper ASR.

Techniques:
1. CTC prefix-tree scoring — build a trie of hotwords, compute their token-level
   prior probabilities, and boost logits of tokens that continue active hotword paths.
2. N-gram LM shallow fusion — a lightweight character n-gram for Vietnamese
   that biases decoding toward domain-consistent output.
3. Adaptive boost strength — scale boost based on detected context domain.
"""

import json
import os
from collections import defaultdict
from typing import Dict, List, Set, Optional, Tuple


class HotwordTrie:
    """Trie for hotword token sequences with boost weight."""

    def __init__(self):
        self._children: Dict[int, HotwordTrie] = {}
        self._boost: float = 0.0
        self._terminal = False

    def insert(self, token_ids: List[int], boost: float = 3.0):
        node = self
        for tid in token_ids:
            if tid not in node._children:
                node._children[tid] = HotwordTrie()
            node = node._children[tid]
        node._terminal = True
        node._boost = max(node._boost, boost)

    def get_active_children(self, path: List[int]) -> Dict[int, float]:
        """Return {next_token_id: boost} for tokens that extend active hotword paths."""
        node = self
        for tid in path:
            if tid in node._children:
                node = node._children[tid]
            else:
                return {}
        return {tid: child._boost for tid, child in node._children.items()}

    def get_boost_for_path(self, token_ids: List[int]) -> float:
        """Return boost value if the exact sequence is a hotword."""
        node = self
        for tid in token_ids:
            if tid not in node._children:
                return 0.0
            node = node._children[tid]
        return node._boost if node._terminal else 0.0


class HotwordBooster:
    """
    Hotword boosting for Whisper ASR.

    Builds a trie from domain vocabulary, then during decoding boosts
    logits for tokens that continue active hotword prefixes.
    """

    def __init__(self, tokenizer, default_boost: float = 5.0, decay: float = 0.7):
        self.tokenizer = tokenizer
        self.default_boost = default_boost
        self.decay = decay
        self._trie = HotwordTrie()
        self._hotwords: List[str] = []
        self._context_domain: Optional[str] = None
        self._domain_boosts: Dict[str, float] = {}

    def load_hotwords(self, words: List[str], boost: Optional[float] = None):
        """Load hotwords and build the token trie."""
        for word in words:
            word_clean = word.strip().lower()
            if not word_clean:
                continue
            token_ids = self.tokenizer.encode(word_clean)
            if len(token_ids) > 0:
                self._trie.insert(token_ids, boost or self.default_boost)
                self._hotwords.append(word_clean)
        print(f"[HotwordBooster] Loaded {len(self._hotwords)} hotwords into trie")

    def load_from_json(self, path: str):
        """Load hotwords from a JSON domain vocabulary file."""
        if not os.path.exists(path):
            return
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        hotwords = []
        for domain, terms in data.items():
            if domain.startswith('_'):
                continue
            if isinstance(terms, dict):
                for viet_word in terms.keys():
                    hotwords.append(viet_word)

        self.load_hotwords(hotwords)
        print(f"[HotwordBooster] Loaded from {os.path.basename(path)}: {len(hotwords)} terms")

    def set_context_domain(self, domain: str, boost_multiplier: float = 1.5):
        self._context_domain = domain
        self._domain_boosts[domain] = boost_multiplier

    def get_active_boosts(self, prefix_token_ids: List[int]) -> Dict[int, float]:
        """Get {token_id: boost} for tokens that extend active hotword prefixes."""
        base = self._trie.get_active_children(prefix_token_ids)
        domain_mult = self._domain_boosts.get(self._context_domain or "", 1.0)
        return {tid: b * domain_mult for tid, b in base.items()} if domain_mult != 1.0 else base

    def compute_path_boost(self, token_ids: List[int]) -> float:
        """Compute total boost for a hypothesized token sequence."""
        return self._trie.get_boost_for_path(token_ids)

    def get_hotwords(self) -> List[str]:
        return list(self._hotwords)


class VietnameseCharNGram:
    """
    Lightweight character n-gram model for Vietnamese.
    Used for shallow fusion to bias decoding toward domain-consistent output.
    """

    def __init__(self, n: int = 4, alpha: float = 0.1):
        self.n = n
        self.alpha = alpha
        self._counts: Dict[str, int] = defaultdict(int)
        self._total_grams = 0

    def train_on_text(self, texts: List[str]):
        for text in texts:
            text_clean = text.strip().lower() + ' $'
            for i in range(len(text_clean) - self.n + 1):
                gram = text_clean[i:i + self.n]
                self._counts[gram] += 1
                self._total_grams += 1
        print(f"[CharNGram] Trained {self.n}-gram on {len(texts)} texts, {len(self._counts)} unique grams")

    def score(self, text: str) -> float:
        """Return log-probability score for a text under this n-gram model."""
        text_clean = text.strip().lower() + ' $'
        log_prob = 0.0
        for i in range(len(text_clean) - self.n + 1):
            gram = text_clean[i:i + self.n]
            count = self._counts.get(gram, 1)
            log_prob += (count / (self._total_grams + 1))
        return log_prob * self.alpha

    def boost_text(self, text: str) -> float:
        """Return a boost value based on how consistent text is with trained domains."""
        return self.score(text)


class AdaptiveNoiseGate:
    """
    Adaptive noise gate that estimates noise floor dynamically
    and adjusts ASR sensitivity accordingly.
    """

    def __init__(self, window_frames: int = 100, threshold_mult: float = 1.5):
        self.window_frames = window_frames
        self.threshold_mult = threshold_mult
        self._rms_history: List[float] = []
        self._noise_floor: float = 0.001
        self._speech_threshold: float = 0.005

    def update(self, audio_rms: float):
        self._rms_history.append(audio_rms)
        if len(self._rms_history) > self.window_frames:
            self._rms_history = self._rms_history[-self.window_frames:]

        if len(self._rms_history) >= 10:
            sorted_rms = sorted(self._rms_history)
            p10_idx = max(0, len(sorted_rms) // 10)
            self._noise_floor = sorted_rms[p10_idx]
            self._speech_threshold = self._noise_floor * self.threshold_mult

    @property
    def noise_floor(self) -> float:
        return self._noise_floor

    @property
    def speech_threshold(self) -> float:
        return self._speech_threshold

    def is_speech(self, audio_rms: float) -> bool:
        return audio_rms > self._speech_threshold

    def get_gate_factor(self, audio_rms: float) -> float:
        """Return 0.0 (silence) to 1.0 (clear speech)."""
        if audio_rms <= self._noise_floor:
            return 0.0
        if audio_rms >= self._speech_threshold:
            return 1.0
        return (audio_rms - self._noise_floor) / (self._speech_threshold - self._noise_floor + 1e-10)
