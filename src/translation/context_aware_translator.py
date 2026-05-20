"""
SmartContextTranslator — wraps QwenTranslator with context-window translation
and backtrack refinement. Delegates all API calls to QwenTranslator.
"""

import time
from typing import Dict, List, Tuple, Optional, Any


class TranslationHistory:
    """Translation history with context-prompt generation."""

    def __init__(self, max_history: int = 10, target_lang: str = "zh"):
        self.max_history = max_history
        self.target_lang = target_lang
        self.records: List[Dict] = []

    def set_target_language(self, lang: str):
        self.target_lang = lang

    def add(self, source: str, target: str):
        self.records.append({
            'index': len(self.records),
            'source': source,
            'target': target,
            'is_refined': False,
            'original_target': target
        })
        if len(self.records) > self.max_history:
            self.records = self.records[-self.max_history:]

    def update(self, index: int, new_target: str) -> bool:
        for record in self.records:
            if record['index'] == index:
                if not record['is_refined']:
                    record['original_target'] = record['target']
                record['target'] = new_target
                record['is_refined'] = True
                return True
        return False

    def get_all(self) -> List[Dict]:
        return self.records

    def get_context_prompt(self) -> str:
        if not self.records:
            return ""
        parts = []
        if self.target_lang == "zh":
            for r in self.records:
                mark = "（已优化）" if r['is_refined'] else ""
                parts.append(f"{r['index'] + 1}. 越南语: {r['source']}")
                parts.append(f"   中文: {r['target']}{mark}\n")
        else:
            for r in self.records:
                mark = " (refined)" if r['is_refined'] else ""
                parts.append(f"{r['index'] + 1}. Vietnamese: {r['source']}")
                parts.append(f"   English: {r['target']}{mark}\n")
        return "\n".join(parts)

    def clear(self):
        self.records = []


class SmartContextTranslator:
    """
    Context-aware translator that wraps QwenTranslator.
    Delegates all API calls — no duplicated HTTP logic.
    """

    def __init__(self, base_translator: Any):
        self.base_translator = base_translator
        self.target_language = getattr(base_translator, 'target_language', "zh")
        self.history = TranslationHistory(max_history=10, target_lang=self.target_language)
        self.last_refine_time = 0.0
        self.refine_cooldown = 15.0
        self.min_sentences_for_refine = 3
        self.total_translations = 0

        print(f"[SmartContextTranslator] Initialized, target={self.target_language}, cooldown={self.refine_cooldown}s")

    def set_target_language(self, lang: str):
        self.target_language = lang
        self.history.set_target_language(lang)
        self.history.clear()
        self.total_translations = 0

    def translate(self, vietnamese_text: str) -> Tuple[str, List[Dict]]:
        """Main translate entry. Returns (translation, [refinements])."""
        if not vietnamese_text or not vietnamese_text.strip():
            return "", []

        context = self.history.get_context_prompt() or None
        translation = self.base_translator.translate(vietnamese_text, context_text=context)
        self.total_translations += 1

        self.history.add(vietnamese_text, translation)

        refinements = []
        now = time.time()
        if (len(self.history.records) >= self.min_sentences_for_refine
                and now - self.last_refine_time > self.refine_cooldown):
            print(f"[SmartContextTranslator] Triggering refinement check...")
            refinements = self._try_refine_history()
            if refinements:
                self.last_refine_time = now

        return translation, refinements

    def _try_refine_history(self) -> List[Dict]:
        if len(self.history.records) < 3:
            return []

        has_refinement, applied = self.base_translator.refine_translations()
        if not has_refinement:
            return []

        results = []
        for corr in applied:
            idx = corr.get('index')
            new_text = corr.get('refined')
            old_text = corr.get('original')
            if self.history.update(idx, new_text):
                results.append({
                    'index': idx,
                    'source': self.history.records[idx]['source'] if idx < len(self.history.records) else "",
                    'original': old_text,
                    'refined': new_text
                })
        return results

    def clear_history(self):
        self.history.clear()
