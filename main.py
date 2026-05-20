import sys
import re
import threading
import time
import queue
import numpy as np
from PyQt6.QtWidgets import QApplication, QMessageBox

from src.audio.audio_recorder import AudioRecorder
from src.vad.advanced_vad import AdvancedVAD
from src.asr.pho_whisper import PhoWhisperASR
from src.translation.qwen_translator import QwenTranslator
from src.translation.context_aware_translator import SmartContextTranslator
from src.ui.main_window import TranslationWindow
from src.audio.audio_preprocessor import AudioPreprocessor
from config import SKIP_VAD, VAD_USE_LOOPBACK, CHUNK_SIZE, DEFAULT_TARGET_LANGUAGE

try:
    import pyloudnorm as pyln
    print("[DEBUG Audio] 使用 pyloudnorm 进行响度归一化")
    HAS_PYLOUDNORM = True
except ImportError:
    print("[DEBUG Audio] pyloudnorm 不可用，使用简单 RMS 缩放")
    HAS_PYLOUDNORM = False


class RealTimeTranslator:
    TARGET_LUFS = -18.0
    SAMPLE_RATE = 16000
    MIN_ENERGY_THRESHOLD = 0.001
    MAX_SILENCE_DURATION = 3.0
    LOOP_INTERVAL = 0.05        # 20Hz — fast enough for VAD, light on CPU
    WAVEFORM_DEBOUNCE = 0.06   # ~15Hz max for waveform repaints

    def __init__(self, window):
        self.window = window
        self.audio_recorder = AudioRecorder()
        self.audio_preprocessor = AudioPreprocessor()

        try:
            self.vad = AdvancedVAD()
            self.vad_loaded = self.vad.is_loaded()
        except Exception as e:
            print(f"Failed to load Advanced VAD: {e}")
            self.vad = None
            self.vad_loaded = False

        self.asr = PhoWhisperASR()

        initial_language = window.get_selected_language() if hasattr(window, 'get_selected_language') else DEFAULT_TARGET_LANGUAGE

        try:
            self.base_translator = QwenTranslator(target_language=initial_language)
            self.translator = SmartContextTranslator(self.base_translator)
            self.translator_loaded = True
            print(f"[RealTimeTranslator] SmartContextTranslator 初始化完成！目标语言: {initial_language}")
        except Exception as e:
            print(f"Failed to initialize translator: {e}")
            self.translator = None
            self.translator_loaded = False

        self.is_running = False

        # ── Threads ──
        self._capture_thread = None   # audio capture + VAD (fast, 20Hz)
        self._worker_thread = None    # ASR + translation (slow, sequential)

        # ── Queue: capture thread → worker thread ──
        self._speech_queue = queue.Queue(maxsize=20)

        # ── Audio buffer (list-based to avoid np.append copies) ──
        self._audio_chunks = []
        self._buffer_lock = threading.Lock()
        self._has_new_audio = False
        self.max_buffer_duration = CHUNK_SIZE * 2

        # ── Silence tracking ──
        self._silence_start_time = 0
        self._has_recent_speech = False
        self.last_process_time = time.time()
        self.min_process_interval = 1.0

        # ── Transcript state (only touched by worker thread) ──
        self._pending_transcript = ""

        # ── Waveform debounce ──
        self._last_waveform_time = 0

    def _int16_to_float32(self, audio_data):
        if audio_data.dtype == np.int16:
            return audio_data.astype(np.float32) / 32768.0
        return audio_data.astype(np.float32)

    def _calculate_audio_energy(self, audio_data):
        if len(audio_data) == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(audio_data))))

    def normalize_loudness(self, audio_data):
        if len(audio_data) == 0:
            return audio_data

        audio_float = self._int16_to_float32(audio_data)

        if HAS_PYLOUDNORM:
            try:
                meter = pyln.Meter(self.SAMPLE_RATE)
                lufs = meter.integrated_loudness(audio_float)
                audio_normalized = pyln.normalize.loudness(audio_float, lufs, self.TARGET_LUFS)
                audio_normalized = np.clip(audio_normalized, -1.0, 1.0)
                return audio_normalized.astype(np.float32)
            except Exception:
                pass

        rms = float(np.sqrt(np.mean(audio_float ** 2)))
        if rms > 0:
            target_rms = 10 ** (self.TARGET_LUFS / 20) / 1.414
            gain = min(4.0, max(0.1, target_rms / rms))
            audio_float = audio_float * gain

        return np.clip(audio_float, -1.0, 1.0).astype(np.float32)

    # ═══════════════════════════════════════════════════════════════
    # Start / Stop / Pause
    # ═══════════════════════════════════════════════════════════════

    def start(self):
        if not self.is_running:
            if not SKIP_VAD and not self.vad_loaded:
                self.window.status_signal.emit("VAD未加载")
                return

            selected_device = self.window.get_selected_device()
            print(f"[DEBUG] 选择的音频设备: {selected_device}")
            if selected_device is not None:
                self.audio_recorder.set_device(selected_device)

            try:
                self.is_running = True
                self.audio_recorder.start_recording(use_loopback=VAD_USE_LOOPBACK)
                print(f"[DEBUG] 录音已启动")
                self.window.status_signal.emit("正在录音...")

                # Capture thread — light: audio read, VAD, dispatch
                self._capture_thread = threading.Thread(target=self._capture_loop, name="capture")
                self._capture_thread.daemon = True
                self._capture_thread.start()

                # Worker thread — heavy: ASR + translation
                self._worker_thread = threading.Thread(target=self._worker_loop, name="worker")
                self._worker_thread.daemon = True
                self._worker_thread.start()

                print(f"[DEBUG] 双线程已启动 (capture + worker)")
            except Exception as e:
                print(f"Failed to start recording: {e}")
                self.is_running = False
                self.window.status_signal.emit(f"录音启动失败: {str(e)}")
                QMessageBox.warning(self.window, "警告", f"无法启动录音设备: {str(e)}")

    def pause(self):
        self.audio_recorder.pause_recording()
        self.window.status_signal.emit("已暂停")

    def resume(self):
        self.audio_recorder.resume_recording()
        self.window.status_signal.emit("正在录音...")

    def stop(self):
        self.is_running = False

        # Flush remaining audio through VAD
        if self.vad:
            remaining_audio = self.vad.flush()
            if remaining_audio is not None and len(remaining_audio) > 0:
                self._speech_queue.put(remaining_audio, block=False)

        # Drain audio buffer
        self._flush_audio_buffer()

        # Signal worker to exit
        self._speech_queue.put(None, block=False)

        self.audio_recorder.stop_recording()
        self.window.status_signal.emit("已停止")

        # Wait for threads
        for t in (self._capture_thread, self._worker_thread):
            if t and t.is_alive():
                t.join(timeout=2)

        # Finalize
        if self._pending_transcript.strip():
            try:
                translation, _ = self.translator.translate(self._pending_transcript)
                self.window.append_signal.emit(self._pending_transcript, translation)
            except Exception:
                pass
            self._pending_transcript = ""

    # ═══════════════════════════════════════════════════════════════
    # Capture loop — fast, never blocks on ASR or translation
    # ═══════════════════════════════════════════════════════════════

    def _capture_loop(self):
        print(f"[Capture] 音频采集线程启动")
        while self.is_running:
            if self.audio_recorder.is_paused_status():
                time.sleep(self.LOOP_INTERVAL)
                continue

            audio_chunk = self.audio_recorder.read_audio()
            if audio_chunk is None or len(audio_chunk) == 0:
                time.sleep(self.LOOP_INTERVAL)
                continue

            audio_float = self._int16_to_float32(audio_chunk)

            # Waveform — debounced
            now = time.time()
            if now - self._last_waveform_time >= self.WAVEFORM_DEBOUNCE:
                energy = self._calculate_audio_energy(audio_float)
                self.window.update_waveform(energy)
                self._last_waveform_time = now

            # Energy / silence tracking
            energy = float(np.sqrt(np.mean(np.square(audio_float))))
            if energy < self.MIN_ENERGY_THRESHOLD:
                if self._has_recent_speech:
                    self._silence_start_time = max(self._silence_start_time, time.time())
            else:
                self._has_recent_speech = True
                self._silence_start_time = 0

            # Buffer: list append (O(1)) instead of np.append (O(n))
            with self._buffer_lock:
                self._audio_chunks.append(audio_float)
                total = sum(len(c) for c in self._audio_chunks)
                max_samples = int(self.SAMPLE_RATE * self.max_buffer_duration * 2)
                while total > max_samples and self._audio_chunks:
                    total -= len(self._audio_chunks[0])
                    self._audio_chunks.pop(0)
                self._has_new_audio = True

            # VAD — dispatch speech segments to worker queue
            if not SKIP_VAD and self.vad_loaded:
                speech_audio = self.vad.process_audio(audio_float)
                if speech_audio is not None and len(speech_audio) > 0:
                    self._speech_queue.put(speech_audio, block=False)

                forced_audio = self.vad.check_for_completion()
                if forced_audio is not None and len(forced_audio) > 0:
                    self._speech_queue.put(forced_audio, block=False)

            # Buffer-based processing (when VAD is disabled)
            self._check_and_dispatch_buffer()

            time.sleep(self.LOOP_INTERVAL)

    def _check_and_dispatch_buffer(self):
        if not SKIP_VAD:
            return

        current_time = time.time()
        with self._buffer_lock:
            total = sum(len(c) for c in self._audio_chunks)
            buffer_duration = total / self.SAMPLE_RATE

        silence_duration = current_time - self._silence_start_time if self._silence_start_time > 0 else 0

        if self._has_new_audio and self._has_recent_speech:
            should_dispatch = False
            if silence_duration >= self.MAX_SILENCE_DURATION:
                should_dispatch = True
                self._has_recent_speech = False
            elif (current_time - self.last_process_time >= self.min_process_interval and
                  buffer_duration >= 2.0):
                should_dispatch = True

            if should_dispatch:
                self.last_process_time = current_time
                self._flush_audio_buffer()

    def _flush_audio_buffer(self):
        with self._buffer_lock:
            if not self._audio_chunks:
                return
            audio_data = np.concatenate(self._audio_chunks)
            self._audio_chunks = []
            self._has_new_audio = False

        if len(audio_data) / self.SAMPLE_RATE >= 0.3:
            self._speech_queue.put(audio_data, block=False)

    # ═══════════════════════════════════════════════════════════════
    # Worker loop — ASR + translation, sequential, non-blocking to capture
    # ═══════════════════════════════════════════════════════════════

    def _worker_loop(self):
        print(f"[Worker] ASR/翻译工作线程启动")
        while self.is_running:
            try:
                audio_data = self._speech_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if audio_data is None:
                break

            try:
                self._process_speech_segment(audio_data)
            except Exception as e:
                print(f"[Worker ERROR] 处理语音片段失败: {e}")
                import traceback
                traceback.print_exc()

        print(f"[Worker] 工作线程退出")

    def _process_speech_segment(self, audio_data):
        audio_duration = len(audio_data) / self.SAMPLE_RATE
        if audio_duration < 0.3:
            return

        audio_float = self._int16_to_float32(audio_data)
        energy = self._calculate_audio_energy(audio_float)
        if energy < self.MIN_ENERGY_THRESHOLD:
            return

        self.window.status_signal.emit("正在识别...")
        audio_normalized = self.normalize_loudness(audio_float)

        # ── ASR ──
        t0 = time.time()
        text = self.asr.transcribe(audio_normalized)
        print(f"[Worker] ASR耗时: {(time.time()-t0)*1000:.0f}ms")

        if not text or len(text.strip()) < 2:
            self.window.status_signal.emit("就绪")
            return

        text_stripped = text.strip()
        print(f"[Worker] 识别: {text_stripped}")

        conf = self.asr.get_last_confidence()
        self.window.update_confidence(conf)

        self._pending_transcript = self._merge_transcripts(self._pending_transcript, text_stripped)
        completed_sentences, remaining_text = self._split_sentences_by_punctuation(self._pending_transcript)

        if not completed_sentences:
            self.window.status_signal.emit("就绪")
            return

        combined_text = ' '.join(completed_sentences)
        print(f"[Worker] 处理文本: {combined_text}")

        self.window.status_signal.emit("正在翻译...")

        # ── Translation ──
        t0 = time.time()
        translation, refinements = self.translator.translate(combined_text)
        print(f"[Worker] 翻译耗时: {(time.time()-t0)*1000:.0f}ms")

        self.window.append_signal.emit(combined_text, translation)

        if refinements:
            print(f"[Worker] 回溯修正: {len(refinements)} 项")
            self.window.refine_signal.emit(refinements)

        self._pending_transcript = remaining_text
        self.window.status_signal.emit("就绪")

    # ═══════════════════════════════════════════════════════════════
    # Text utilities (unchanged)
    # ═══════════════════════════════════════════════════════════════

    def _merge_transcripts(self, existing, new):
        if not existing:
            return new
        existing = existing.strip()
        new = new.strip()
        if not new:
            return existing
        max_overlap = min(len(existing), len(new)) // 2
        for i in range(max_overlap, 0, -1):
            if existing[-i:].lower() == new[:i].lower():
                return existing + new[i:]
        if existing and not existing.endswith(('.', '!', '?', '。', '！', '？')):
            return existing + ' ' + new
        return existing + ' ' + new

    def _split_sentences_by_punctuation(self, text):
        VIETNAMESE_PUNCTUATION = '.!?。！？;:…'
        sentences = re.split(r'(?<=[.!?。！？;:…])\s+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        completed_sentences = []
        remaining_text = ""
        for i, sentence in enumerate(sentences):
            if i < len(sentences) - 1:
                completed_sentences.append(sentence)
            elif any(char in sentence for char in VIETNAMESE_PUNCTUATION) or len(sentence.split()) >= 20:
                completed_sentences.append(sentence)
            else:
                remaining_text = sentence
        return completed_sentences, remaining_text

    def close(self):
        self.stop()
        self.audio_recorder.close()
        self.asr.close()
        if hasattr(self, 'base_translator') and hasattr(self.base_translator, 'close'):
            self.base_translator.close()
        elif self.translator:
            self.translator.clear()


def main():
    try:
        app = QApplication(sys.argv)
        print("[DEBUG] QApplication initialized")

        window = TranslationWindow()
        print("[DEBUG] TranslationWindow created")

        translator = RealTimeTranslator(window)

        devices = translator.audio_recorder.get_devices()
        window.populate_devices(devices)

        print(f"[DEBUG] VAD loaded: {translator.vad_loaded}")
        print(f"[DEBUG] ASR loaded: {translator.asr.is_loaded()}")
        print(f"[DEBUG] Translator loaded: {translator.translator_loaded}")

        if not translator.vad_loaded:
            QMessageBox.warning(window, "警告", "VAD 加载失败，将跳过语音活动检测")
        if not translator.asr.is_loaded():
            QMessageBox.warning(window, "警告", "PhoWhisper 模型加载失败，请检查网络连接")
        if not translator.translator_loaded:
            QMessageBox.warning(window, "警告", "翻译服务初始化失败，请检查网络连接")

    except Exception as e:
        print(f"[ERROR] Main exception: {str(e)}")
        import traceback
        traceback.print_exc()
        QMessageBox.critical(None, "错误", f"初始化失败: {str(e)}")
        sys.exit(1)

    def on_start():
        translator.start()

    def on_pause():
        translator.pause()

    def on_resume():
        translator.resume()

    def on_stop():
        translator.stop()

    def on_clear_history():
        if translator.translator:
            translator.translator.clear()
            print("[DEBUG] 翻译历史已清除")

    def on_language_changed(lang_code):
        if translator.base_translator:
            translator.base_translator.set_target_language(lang_code)
            if hasattr(translator.translator, 'set_target_language'):
                translator.translator.set_target_language(lang_code)
            else:
                translator.translator.clear()
            print(f"[DEBUG] 翻译器目标语言已切换: {lang_code}")

    window.start_btn.clicked.connect(on_start)
    window.stop_btn.clicked.connect(on_stop)
    window.pause_signal.connect(on_pause)
    window.resume_signal.connect(on_resume)
    window.clear_history_signal.connect(on_clear_history)
    window.language_changed_signal.connect(on_language_changed)

    window.show()

    def close_app():
        translator.close()
        app.quit()

    app.aboutToQuit.connect(close_app)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
