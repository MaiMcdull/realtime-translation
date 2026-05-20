import requests
import json
import re
from typing import Optional, List, Dict, Tuple
from config import QWEN_API_KEY, QWEN_API_BASE, QWEN_MODEL, TARGET_LANGUAGES, DEFAULT_TARGET_LANGUAGE
from src.asr.asr_error_patterns import preprocess_for_translation
from src.translation.prompts import SYSTEM_PROMPTS, REFINE_PROMPTS


class TranslationRecord:
    def __init__(self, source_text, target_text, index):
        self.source_text = source_text
        self.target_text = target_text
        self.index = index
        self.is_refined = False
        self.original_target = target_text


class QwenTranslator:
    """Base Qwen API translator with conversation history and backtrack refinement."""

    def __init__(self, target_language=None):
        self.api_key = QWEN_API_KEY
        self.api_base = QWEN_API_BASE
        self.timeout = 15.0
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        })

        self.conversation_history = []
        self.max_history_length = 10

        self.translation_records: List[TranslationRecord] = []
        self.max_records = 15

        self.enable_refinement = True
        self.refinement_threshold = 3

        self.target_language = target_language if target_language else DEFAULT_TARGET_LANGUAGE
        if self.target_language not in TARGET_LANGUAGES:
            print(f"[WARNING] Unsupported target language '{target_language}', using '{DEFAULT_TARGET_LANGUAGE}'")
            self.target_language = DEFAULT_TARGET_LANGUAGE

        print(f"[QwenTranslator] Initialized, target: {TARGET_LANGUAGES[self.target_language]['name']}")

    def set_target_language(self, lang_code):
        if lang_code in TARGET_LANGUAGES:
            old = self.target_language
            self.target_language = lang_code
            self.clear_history()
            print(f"[QwenTranslator] Language switched: {TARGET_LANGUAGES[old]['name']} -> {TARGET_LANGUAGES[lang_code]['name']}")
            return True
        print(f"[ERROR] Unsupported language: {lang_code}")
        return False

    def get_target_language(self):
        return self.target_language

    def _clean_input_text(self, text):
        if not text or text.strip() == "":
            return ""
        text = preprocess_for_translation(text)
        if len(text) < 2:
            return ""
        if len(text.split()) > 50:
            text = " ".join(text.split()[:50])
        return text

    def _add_to_history(self, role, content):
        self.conversation_history.append({"role": role, "content": content})
        if len(self.conversation_history) > self.max_history_length * 2:
            self.conversation_history = self.conversation_history[-self.max_history_length * 2:]

    def translate(self, text, context_text=None) -> str:
        """Translate Vietnamese text. Optionally include prior context."""
        cleaned = self._clean_input_text(text)
        if not cleaned:
            return ""

        if len(cleaned.split()) > 50:
            cleaned = " ".join(cleaned.split()[:50])

        system_prompt = SYSTEM_PROMPTS[self.target_language]
        messages = [{"role": "system", "content": system_prompt}]

        for item in self.conversation_history:
            messages.append(item)

        if context_text:
            if self.target_language == "zh":
                messages.append({"role": "user", "content": f"前面的上下文：\n{context_text}"})

            else:
                messages.append({"role": "user", "content": f"Previous context:\n{context_text}"})

        if self.target_language == "zh":
            user_content = f"请将以下越南语文本翻译成中文，保持原文含义准确且流畅自然：\n\n{cleaned}"
        else:
            user_content = cleaned

        messages.append({"role": "user", "content": user_content})

        payload = {
            "model": QWEN_MODEL,
            "messages": messages,
            "temperature": 0.05,
            "max_tokens": 200,
            "top_p": 1.0,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0
        }

        try:
            response = self.session.post(
                f"{self.api_base}/chat/completions",
                json=payload,
                timeout=self.timeout
            )
            if response.status_code == 200:
                data = response.json()
                translation = data["choices"][0]["message"]["content"].strip()
                self._save_translation_record(cleaned, translation)
                self._add_to_history("user", cleaned)
                self._add_to_history("assistant", translation)
                return translation
            else:
                try:
                    err_body = response.json()
                except Exception:
                    err_body = response.text[:200]
                print(f"[Translation API Error] status={response.status_code}, body={err_body}")
                return f"[API Error {response.status_code}]"
        except requests.exceptions.Timeout:
            return "[Translation Timeout]"
        except Exception as e:
            print(f"[Translation Error] {e}")
            return f"[Translation Failed: {str(e)[:40]}]"

    def _save_translation_record(self, source_text, target_text):
        index = len(self.translation_records)
        record = TranslationRecord(source_text, target_text, index)
        self.translation_records.append(record)
        if len(self.translation_records) > self.max_records:
            self.translation_records = self.translation_records[-self.max_records:]

    def should_refine(self):
        return self.enable_refinement and len(self.translation_records) >= self.refinement_threshold

    def refine_translations(self) -> Tuple[bool, List[Dict]]:
        if not self.should_refine() or len(self.translation_records) < 2:
            return False, []

        print(f"[DEBUG] Refinement check: {len(self.translation_records)} records")
        context_text = self._build_refinement_context()

        messages = [
            {"role": "system", "content": REFINE_PROMPTS[self.target_language]},
            {"role": "user", "content": context_text}
        ]

        payload = {
            "model": QWEN_MODEL,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 400,
            "top_p": 1.0,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0
        }

        try:
            response = self.session.post(
                f"{self.api_base}/chat/completions",
                json=payload,
                timeout=20.0
            )
            if response.status_code == 200:
                data = response.json()
                result_text = data["choices"][0]["message"]["content"].strip()
                result = self._parse_refinement_result(result_text)
                if result.get("needs_refinement", False):
                    refined_list = result.get("refined_translations", [])
                    if refined_list:
                        print(f"[DEBUG] Found {len(refined_list)} refinements")
                        return True, self._apply_refinements(refined_list)
                print(f"[DEBUG] No refinement needed")
                return False, []
            else:
                try:
                    err_body = response.json()
                except Exception:
                    err_body = response.text[:200]
                print(f"[Refine API Error] status={response.status_code}, body={err_body}")
                return False, []
        except Exception as e:
            print(f"[Refine Error] {e}")
            return False, []

    def _build_refinement_context(self):
        parts = []
        lang_name = TARGET_LANGUAGES[self.target_language]["name"]
        if self.target_language == "zh":
            parts.append("以下是已翻译的越南语文本和对应的中文翻译：\n")
            for i, r in enumerate(self.translation_records):
                parts.append(f"[{i}] 越南语原文：{r.source_text}")
                parts.append(f"    中文翻译：{r.target_text}\n")
            parts.append("\n请根据最新的上下文，检查之前的翻译是否需要优化或修正。")
            parts.append("特别关注：1. 代词指代是否准确 2. 专业术语翻译是否一致 3. 整体语境是否连贯")
        else:
            parts.append(f"Here are the Vietnamese texts and their {lang_name} translations:\n")
            for i, r in enumerate(self.translation_records):
                parts.append(f"[{i}] Vietnamese: {r.source_text}")
                parts.append(f"    {lang_name}: {r.target_text}\n")
            parts.append("\nReview previous translations for accuracy, pronoun references, and terminology consistency.")
        return "\n".join(parts)

    def _parse_refinement_result(self, text):
        text = text.strip()
        start = text.find('{')
        end = text.rfind('}')
        if start == -1 or end == -1:
            return {"needs_refinement": False, "refined_translations": []}
        return json.loads(text[start:end + 1])

    def _apply_refinements(self, refined_list):
        applied = []
        for refinement in refined_list:
            idx = refinement.get("index", -1)
            refined_text = refinement.get("refined", "")
            for record in self.translation_records:
                if record.index == idx and record.target_text != refined_text:
                    if not record.is_refined:
                        record.original_target = record.target_text
                    record.target_text = refined_text
                    record.is_refined = True
                    applied.append({
                        "index": idx,
                        "original": record.original_target,
                        "refined": refined_text
                    })
                    print(f"[DEBUG] Refined record {idx}: {record.original_target} -> {refined_text}")
                    break
        self._update_conversation_history()
        return applied

    def _update_conversation_history(self):
        self.conversation_history = []
        for record in self.translation_records:
            self._add_to_history("user", record.source_text)
            self._add_to_history("assistant", record.target_text)

    def get_all_translations(self):
        return [
            {"index": r.index, "source": r.source_text, "target": r.target_text,
             "is_refined": r.is_refined, "original_target": r.original_target}
            for r in self.translation_records
        ]

    def get_refined_translations(self):
        return [
            {"index": r.index, "source": r.source_text,
             "original": r.original_target, "refined": r.target_text}
            for r in self.translation_records if r.is_refined
        ]

    def clear_history(self):
        self.conversation_history = []
        self.translation_records = []

    def close(self):
        self.session.close()
