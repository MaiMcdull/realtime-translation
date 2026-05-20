"""
Enhanced Translation Window — waveform viz, confidence display, theme toggle, export.
"""

import sys
import threading
from datetime import datetime
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QTextEdit, QLabel, QProgressBar, QComboBox,
    QStatusBar, QFileDialog, QSlider, QSplitter
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, pyqtSlot, QRectF
from PyQt6.QtGui import (
    QIcon, QTextCursor, QTextCharFormat, QColor, QPainter,
    QPen, QBrush, QLinearGradient, QFont
)
from config import TARGET_LANGUAGES, DEFAULT_TARGET_LANGUAGE


# ── Theme definitions ─────────────────────────────────────────

LIGHT_THEME = """
QMainWindow { background-color: #fafafa; }
QTextEdit {
    background-color: #ffffff; border: 1px solid #ddd;
    border-radius: 6px; padding: 8px; font-size: 14px;
}
QLabel { color: #333; }
QPushButton { border-radius: 6px; padding: 8px 20px; font-size: 13px; font-weight: bold; }
QComboBox {
    padding: 6px 12px; border: 1px solid #ccc; border-radius: 4px;
    background: #fff; font-size: 13px;
}
QStatusBar { background: #e8e8e8; color: #555; }
QSlider::groove:horizontal {
    height: 4px; background: #ddd; border-radius: 2px;
}
QSlider::handle:horizontal { width: 14px; height: 14px; background: #4CAF50; border-radius: 7px; margin: -5px 0; }
"""

DARK_THEME = """
QMainWindow { background-color: #1e1e2e; }
QTextEdit {
    background-color: #2a2a3e; border: 1px solid #444;
    border-radius: 6px; padding: 8px; font-size: 14px; color: #cdd6f4;
}
QLabel { color: #cdd6f4; }
QPushButton { border-radius: 6px; padding: 8px 20px; font-size: 13px; font-weight: bold; }
QComboBox {
    padding: 6px 12px; border: 1px solid #555; border-radius: 4px;
    background: #313244; color: #cdd6f4; font-size: 13px;
}
QComboBox QAbstractItemView {
    background: #313244; color: #cdd6f4; selection-background-color: #45475a;
}
QStatusBar { background: #313244; color: #a6adc8; }
QSlider::groove:horizontal {
    height: 4px; background: #444; border-radius: 2px;
}
QSlider::handle:horizontal { width: 14px; height: 14px; background: #89b4fa; border-radius: 7px; margin: -5px 0; }
"""


# ── Waveform widget ────────────────────────────────────────────

class WaveformWidget(QWidget):
    """Real-time audio waveform visualization."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(60)
        self.setMaximumHeight(80)
        self._levels = [0.0] * 50
        self._max_level = 0.0
        self._decay = 0.85

    def set_level(self, rms: float):
        """Push a new RMS level. 0.0 to 1.0 range."""
        normalized = min(1.0, rms * 5.0)
        self._levels.pop(0)
        self._levels.append(normalized)
        self._max_level = max(self._max_level * self._decay, normalized)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        h = self.height()
        bar_w = max(2, w / len(self._levels) - 2)
        is_dark = self.parent() and getattr(self.parent(), '_dark_mode', False)
        color = QColor("#89b4fa") if is_dark else QColor("#4CAF50")
        painter.setBrush(QBrush(color))
        painter.setPen(Qt.PenStyle.NoPen)
        mid = h / 2
        for i, lvl in enumerate(self._levels):
            x = i * (w / len(self._levels))
            bar_h = lvl * mid * 0.9
            rect = QRectF(x, mid - bar_h, bar_w, bar_h * 2)
            painter.drawRoundedRect(rect, 1, 1)
        painter.end()


# ── Confidence bar ─────────────────────────────────────────────

class ConfidenceBar(QWidget):
    """Simple confidence meter."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(16)
        self.setMaximumHeight(20)
        self._confidence = 0.0

    def set_confidence(self, value: float):
        self._confidence = max(0.0, min(1.0, value))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        h = self.height()
        painter.setPen(Qt.PenStyle.NoPen)

        # Background
        painter.setBrush(QBrush(QColor("#ddd")))
        painter.drawRoundedRect(QRectF(0, 0, w, h), 4, 4)

        # Fill
        if self._confidence >= 0.8:
            color = QColor("#4CAF50")
        elif self._confidence >= 0.5:
            color = QColor("#FF9800")
        else:
            color = QColor("#f44336")

        painter.setBrush(QBrush(color))
        painter.drawRoundedRect(QRectF(0, 0, w * self._confidence, h), 4, 4)

        # Label
        painter.setPen(QColor("#333"))
        painter.setFont(QFont("sans-serif", 9))
        painter.drawText(QRectF(0, 0, w, h), Qt.AlignmentFlag.AlignCenter,
                         f"ASR Confidence: {self._confidence:.0%}")
        painter.end()


# ── Main window ────────────────────────────────────────────────

class TranslationWindow(QMainWindow):
    update_signal = pyqtSignal(str, str)
    append_signal = pyqtSignal(str, str)
    status_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(int)
    pause_signal = pyqtSignal()
    resume_signal = pyqtSignal()
    clear_history_signal = pyqtSignal()
    refine_signal = pyqtSignal(list)
    language_changed_signal = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Real-time Translation — Vietnamese → Multi-language")
        self.setGeometry(100, 100, 960, 720)

        self.current_target_language = DEFAULT_TARGET_LANGUAGE
        self._dark_mode = False
        self.source_lines = []
        self.target_lines = []
        self._session_start = None
        self._export_dir = ""

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout(self.central_widget)
        self.layout.setSpacing(8)
        self.layout.setContentsMargins(12, 12, 12, 12)

        self.setup_ui()
        self._connect_signals()
        self._apply_theme()

        self.is_recording = False
        self.is_paused = False

    # ── UI setup ──────────────────────────────────────────────

    def setup_ui(self):
        # ── Top bar: device, language, theme, font size ────────
        top = QHBoxLayout()
        self.device_label = QLabel("Device:")
        self.device_label.setStyleSheet("font-weight: bold;")
        top.addWidget(self.device_label)

        self.device_combo = QComboBox()
        self.device_combo.setMinimumWidth(200)
        top.addWidget(self.device_combo)

        top.addSpacing(15)
        self.language_label = QLabel("Target:")
        self.language_label.setStyleSheet("font-weight: bold;")
        top.addWidget(self.language_label)

        self.language_combo = QComboBox()
        self.language_combo.setMinimumWidth(120)
        for lang_code, lang_info in TARGET_LANGUAGES.items():
            self.language_combo.addItem(lang_info["name"], lang_code)
        idx = self.language_combo.findData(DEFAULT_TARGET_LANGUAGE)
        if idx >= 0:
            self.language_combo.setCurrentIndex(idx)
        self.language_combo.currentIndexChanged.connect(self._on_language_changed)
        top.addWidget(self.language_combo)

        top.addStretch()

        self.font_slider = QSlider(Qt.Orientation.Horizontal)
        self.font_slider.setRange(10, 24)
        self.font_slider.setValue(14)
        self.font_slider.setFixedWidth(80)
        self.font_slider.setToolTip("Font Size")
        self.font_slider.valueChanged.connect(self._on_font_changed)
        top.addWidget(QLabel("A-"))
        top.addWidget(self.font_slider)
        top.addWidget(QLabel("A+"))

        self.theme_btn = QPushButton("Dark")
        self.theme_btn.setFixedWidth(60)
        self.theme_btn.clicked.connect(self._toggle_theme)
        top.addWidget(self.theme_btn)

        self.export_btn = QPushButton("Export")
        self.export_btn.setFixedWidth(70)
        self.export_btn.clicked.connect(self._export_history)
        top.addWidget(self.export_btn)

        self.layout.addLayout(top)

        # ── Waveform + confidence ──────────────────────────────
        self.waveform = WaveformWidget(self)
        self.layout.addWidget(self.waveform)

        self.confidence_bar = ConfidenceBar(self)
        self.layout.addWidget(self.confidence_bar)

        # ── Hint label ─────────────────────────────────────────
        hint = QLabel("Corrected translations are shown in green italic")
        hint.setStyleSheet("color: #888; font-size: 11px; padding: 2px;")
        self.layout.addWidget(hint)

        # ── Text panels ────────────────────────────────────────
        text_splitter = QSplitter(Qt.Orientation.Horizontal)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(QLabel("Vietnamese (Source):"))
        self.source_text = QTextEdit()
        self.source_text.setReadOnly(True)
        self.source_text.setPlaceholderText("Listening...")
        left_layout.addWidget(self.source_text)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.target_label = QLabel(f"{TARGET_LANGUAGES[DEFAULT_TARGET_LANGUAGE]['name']} (Target):")
        right_layout.addWidget(self.target_label)
        self.target_text = QTextEdit()
        self.target_text.setReadOnly(True)
        self.target_text.setPlaceholderText("Translation...")
        right_layout.addWidget(self.target_text)

        text_splitter.addWidget(left_panel)
        text_splitter.addWidget(right_panel)
        self.layout.addWidget(text_splitter, stretch=1)

        # ── Control buttons ────────────────────────────────────
        ctrl = QHBoxLayout()

        self.start_btn = QPushButton("Start")
        self.start_btn.clicked.connect(self.on_start)
        ctrl.addWidget(self.start_btn)

        self.pause_btn = QPushButton("Pause")
        self.pause_btn.clicked.connect(self.on_pause)
        self.pause_btn.setEnabled(False)
        ctrl.addWidget(self.pause_btn)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.on_stop)
        self.stop_btn.setEnabled(False)
        ctrl.addWidget(self.stop_btn)

        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self.on_clear)
        ctrl.addWidget(self.clear_btn)

        ctrl.addStretch()
        self.session_label = QLabel("Session: --:--")
        self.session_label.setStyleSheet("font-weight: bold; font-size: 13px;")
        ctrl.addWidget(self.session_label)

        self.layout.addLayout(ctrl)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.layout.addWidget(self.progress_bar)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

        # Session timer
        self._session_timer = QTimer()
        self._session_timer.timeout.connect(self._update_session_time)
        self._session_timer.start(1000)

    def _connect_signals(self):
        self.update_signal.connect(self.update_translation)
        self.append_signal.connect(self.append_translation)
        self.status_signal.connect(self.update_status)
        self.progress_signal.connect(self.update_progress)
        self.refine_signal.connect(self.apply_refinements)

    # ── Theme ──────────────────────────────────────────────────

    def _apply_theme(self):
        self.setStyleSheet(DARK_THEME if self._dark_mode else LIGHT_THEME)

    def _toggle_theme(self):
        self._dark_mode = not self._dark_mode
        self.theme_btn.setText("Light" if self._dark_mode else "Dark")
        self._apply_theme()
        self.waveform.update()

    # ── Font size ──────────────────────────────────────────────

    def _on_font_changed(self, size):
        font_css = f"font-size: {size}px;"
        for widget in (self.source_text, self.target_text):
            current = widget.styleSheet()
            import re
            cleaned = re.sub(r'font-size:\s*\d+px;', '', current)
            widget.setStyleSheet(cleaned + font_css)

    # ── Export ─────────────────────────────────────────────────

    def _export_history(self):
        if not self.source_lines:
            self.status_bar.showMessage("Nothing to export")
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Translation", f"translation_{ts}.csv",
            "CSV (*.csv);;Text (*.txt)"
        )
        if not path:
            return
        try:
            if path.endswith('.csv'):
                import csv
                with open(path, 'w', encoding='utf-8-sig', newline='') as f:
                    w = csv.writer(f)
                    w.writerow(['Index', 'Vietnamese', 'Target', 'Refined'])
                    for i, (src, tgt) in enumerate(zip(self.source_lines, self.target_lines)):
                        w.writerow([i, src, tgt.get('text', ''), tgt.get('is_refined', False)])
            else:
                with open(path, 'w', encoding='utf-8') as f:
                    f.write("=== Translation Session ===\n")
                    f.write(f"Date: {datetime.now().isoformat()}\n\n")
                    for i, (src, tgt) in enumerate(zip(self.source_lines, self.target_lines)):
                        tag = " [REFINED]" if tgt.get('is_refined') else ""
                        f.write(f"[{i}] VI: {src}\n    EN: {tgt.get('text', '')}{tag}\n\n")
            self.status_bar.showMessage(f"Exported to {path}")
        except Exception as e:
            self.status_bar.showMessage(f"Export failed: {e}")

    # ── Waveform update (called from main loop) ─────────────────

    def update_waveform(self, rms: float):
        self.waveform.set_level(rms)

    def update_confidence(self, value: float):
        self.confidence_bar.set_confidence(value)

    # ── Public API ─────────────────────────────────────────────

    def populate_devices(self, devices):
        self.device_combo.clear()
        for device in devices:
            self.device_combo.addItem(device["name"], device["index"])

    def get_selected_device(self):
        return self.device_combo.currentData()

    def get_selected_language(self):
        return self.current_target_language

    # ── Event handlers ─────────────────────────────────────────

    def _on_language_changed(self, index):
        if index < 0:
            return
        lang_code = self.language_combo.currentData()
        if lang_code and lang_code in TARGET_LANGUAGES:
            self.current_target_language = lang_code
            name = TARGET_LANGUAGES[lang_code]["name"]
            self.target_label.setText(f"{name} (Target):")
            if self.is_recording:
                self.status_bar.showMessage(f"Language switched to: {name}")
            self.language_changed_signal.emit(lang_code)
            self.source_text.clear()
            self.target_text.clear()
            self.source_lines = []
            self.target_lines = []
            self.clear_history_signal.emit()
            if self.is_recording:
                self.status_bar.showMessage(f"Target: {name}")

    def on_start(self):
        self.is_recording = True
        self.is_paused = False
        self._session_start = datetime.now()
        self.start_btn.setEnabled(False)
        self.pause_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.device_combo.setEnabled(False)
        self.language_combo.setEnabled(False)
        self.status_bar.showMessage("Recording...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)

    def on_pause(self):
        if self.is_paused:
            self.is_paused = False
            self.pause_btn.setText("Pause")
            self.status_bar.showMessage("Recording...")
            self.resume_signal.emit()
        else:
            self.is_paused = True
            self.pause_btn.setText("Resume")
            self.status_bar.showMessage("Paused")
            self.pause_signal.emit()

    def on_stop(self):
        self.is_recording = False
        self.is_paused = False
        self._session_start = None
        self.start_btn.setEnabled(True)
        self.pause_btn.setEnabled(False)
        self.pause_btn.setText("Pause")
        self.stop_btn.setEnabled(False)
        self.device_combo.setEnabled(True)
        self.language_combo.setEnabled(True)
        self.status_bar.showMessage("Stopped")
        self.progress_bar.setVisible(False)

    def on_clear(self):
        self.source_text.clear()
        self.target_text.clear()
        self.source_lines = []
        self.target_lines = []
        self.clear_history_signal.emit()

    # ── Session timer ──────────────────────────────────────────

    def _update_session_time(self):
        if self.is_recording and self._session_start and not self.is_paused:
            elapsed = datetime.now() - self._session_start
            mm = int(elapsed.total_seconds() // 60)
            ss = int(elapsed.total_seconds() % 60)
            self.session_label.setText(f"Session: {mm:02d}:{ss:02d}")

    # ── Text display ───────────────────────────────────────

    def _rebuild_text_display(self):
        """Full rebuild — used only for refinements that modify existing lines."""
        self.source_text.clear()
        self.target_text.clear()
        for line in self.source_lines:
            self.source_text.append(line)
        cursor = self.target_text.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        for i, line_info in enumerate(self.target_lines):
            if line_info.get("is_refined", False):
                fmt = QTextCharFormat()
                fmt.setForeground(QColor("#2E7D32"))
                fmt.setBackground(QColor("#E8F5E9"))
                fmt.setFontItalic(True)
                cursor.insertText(f"[{i}] {line_info['text']} (corrected)\n", fmt)
            else:
                cursor.insertText(f"[{i}] {line_info['text']}\n")

    def _append_source_line(self, text):
        """Incremental append — fast path for normal flow."""
        self.source_text.append(text)

    def _append_target_line(self, index, text, is_refined=False):
        """Incremental append — fast path for normal flow."""
        cursor = self.target_text.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if is_refined:
            fmt = QTextCharFormat()
            fmt.setForeground(QColor("#2E7D32"))
            fmt.setBackground(QColor("#E8F5E9"))
            fmt.setFontItalic(True)
            cursor.insertText(f"[{index}] {text} (corrected)\n", fmt)
        else:
            cursor.insertText(f"[{index}] {text}\n")

    # ── Slots ──────────────────────────────────────────────────

    @pyqtSlot(str, str)
    def update_translation(self, source, target):
        idx = len(self.source_lines)
        self.source_lines.append(source)
        self.target_lines.append({"text": target, "is_refined": False})
        self._append_source_line(source)
        self._append_target_line(idx, target)

    @pyqtSlot(str, str)
    def append_translation(self, source, target):
        idx = len(self.source_lines)
        self.source_lines.append(source)
        self.target_lines.append({"text": target, "is_refined": False})
        self._append_source_line(source)
        self._append_target_line(idx, target)

    @pyqtSlot(list)
    def apply_refinements(self, refinements):
        has_updates = False
        for ref in refinements:
            idx = ref.get("index", -1)
            refined_text = ref.get("refined", "")
            original_text = ref.get("original", "")
            if 0 <= idx < len(self.target_lines):
                self.target_lines[idx]["text"] = refined_text
                self.target_lines[idx]["is_refined"] = True
                has_updates = True
                print(f"[UI] Refined #{idx}: '{original_text}' -> '{refined_text}'")
        if has_updates:
            self._rebuild_text_display()
            self.status_bar.showMessage(f"Refined {len(refinements)} translation(s)")
            QTimer.singleShot(3000, lambda: self.status_bar.showMessage("Ready"))

    @pyqtSlot(str)
    def update_status(self, status):
        self.status_bar.showMessage(status)

    @pyqtSlot(int)
    def update_progress(self, value):
        self.progress_bar.setValue(value)
