"""Optional local Voice control panel (Phase 11 Part 11.1).

Design rules:
- Starts Idle with microphone CLOSED (no background listening).
- Explicit **Start listening** and **Stop** controls with a visible mic state badge.
- Deliberate device picker, Hindi/English/Auto language selector, editable
  transcript, and **Discard** button.
- Completely isolated from OS input control and core startup.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from aeris.services.speech import (
    SUPPORTED_LANGUAGES,
    FakeAudioRecorder,
    LocalWhisperTranscriber,
    MicState,
    SpeechSessionController,
)
from aeris.ui.theme import (
    COLOR_STATE_OFF,
    COLOR_STATE_ON,
    COLOR_STATE_PAUSED,
    COLOR_STOP_BG,
    build_stylesheet,
)


class VoiceControlPanel(QFrame):
    """Optional microphone UI with visible state, editable transcript & Discard."""

    transcript_changed = Signal(str)
    discarded = Signal()

    def __init__(
        self,
        controller: SpeechSessionController | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.controller = (
            controller
            if controller is not None
            else SpeechSessionController(FakeAudioRecorder(devices=()), LocalWhisperTranscriber())
        )
        self.setObjectName("PageCard")
        self.setAccessibleName("AERIS Optional Voice Panel")
        self.setStyleSheet(build_stylesheet())
        self._build_ui()
        self.refresh_devices()
        self._refresh_state()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(10)

        # Header: title + visible mic state badge.
        header = QHBoxLayout()
        header.setSpacing(10)
        title = QLabel("Local Voice Question (Optional — Audio Stays Local)", self)
        title.setObjectName("PreviewTitle")
        header.addWidget(title)
        header.addStretch(1)

        self.mic_state_badge = QLabel("Mic: Idle", self)
        self.mic_state_badge.setObjectName("CameraBadge")
        self.mic_state_badge.setAccessibleName("Microphone state indicator")
        header.addWidget(self.mic_state_badge)
        outer.addLayout(header)

        # Device + language row.
        sel_row = QHBoxLayout()
        sel_row.setSpacing(8)
        self.device_combo = QComboBox(self)
        self.device_combo.setObjectName("CameraCombo")
        self.device_combo.setAccessibleName("Select microphone device")
        sel_row.addWidget(self.device_combo, 2)

        self.refresh_btn = QPushButton("Refresh Mics", self)
        self.refresh_btn.setObjectName("SecondaryButton")
        self.refresh_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.refresh_btn.clicked.connect(self.refresh_devices)
        sel_row.addWidget(self.refresh_btn)

        self.language_combo = QComboBox(self)
        self.language_combo.setObjectName("CameraCombo")
        self.language_combo.setAccessibleName("Select transcription language")
        for code, label in SUPPORTED_LANGUAGES:
            self.language_combo.addItem(label, code)
        self.language_combo.currentIndexChanged.connect(self._on_language_changed)
        sel_row.addWidget(self.language_combo, 1)
        outer.addLayout(sel_row)

        # Explicit Start / Stop / Discard controls.
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self.start_btn = QPushButton("Start listening", self)
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.setAccessibleName("Start listening on selected microphone")
        self.start_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.start_btn.clicked.connect(self.start_listening)
        btn_row.addWidget(self.start_btn)

        self.stop_btn = QPushButton("Stop", self)
        self.stop_btn.setObjectName("StopButton")
        self.stop_btn.setAccessibleName("Stop listening and transcribe locally")
        self.stop_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.stop_btn.clicked.connect(self.stop_listening)
        btn_row.addWidget(self.stop_btn)

        self.discard_btn = QPushButton("Discard", self)
        self.discard_btn.setObjectName("SecondaryButton")
        self.discard_btn.setAccessibleName("Discard transcript and release microphone")
        self.discard_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.discard_btn.clicked.connect(self.discard_transcript)
        btn_row.addWidget(self.discard_btn)

        btn_row.addStretch(1)
        outer.addLayout(btn_row)

        # Editable transcript box (user may edit or discard before any future sharing).
        self.transcript_edit = QPlainTextEdit(self)
        self.transcript_edit.setObjectName("KeyboardDraftEdit")
        self.transcript_edit.setAccessibleName("Editable voice transcript")
        self.transcript_edit.setPlaceholderText("Your local transcript will appear here — edit or discard anytime…")
        self.transcript_edit.setMinimumHeight(100)
        self.transcript_edit.textChanged.connect(self._on_transcript_edited)
        outer.addWidget(self.transcript_edit, 1)

        self.status_label = QLabel("Audio stays local — no background listening, no saved recordings.", self)
        self.status_label.setObjectName("MutedNote")
        self.status_label.setWordWrap(True)
        outer.addWidget(self.status_label)

    def refresh_devices(self) -> None:
        self.device_combo.clear()
        devices = self.controller.list_devices()
        if not devices:
            self.device_combo.addItem("No microphone detected", "")
            return
        for dev in devices:
            self.device_combo.addItem(dev.label, dev.device_id)

    def _on_language_changed(self) -> None:
        code = self.language_combo.currentData()
        if isinstance(code, str) and code:
            self.controller.set_language(code)

    def _on_transcript_edited(self) -> None:
        text = self.transcript_edit.toPlainText()
        self.controller.set_transcript(text)
        self.transcript_changed.emit(text)

    def _refresh_state(self) -> None:
        st = self.controller.state
        color = {
            MicState.IDLE: COLOR_STATE_OFF,
            MicState.LISTENING: COLOR_STATE_ON,
            MicState.TRANSCRIBING: COLOR_STATE_PAUSED,
            MicState.READY: COLOR_STATE_ON,
            MicState.CANCELLED: COLOR_STATE_PAUSED,
            MicState.ERROR: COLOR_STOP_BG,
        }.get(st, COLOR_STATE_OFF)
        self.mic_state_badge.setText(f"Mic: {st.value}")
        self.mic_state_badge.setStyleSheet(f"color: {color}; font-weight: 700;")
        self.status_label.setText(self.controller.last_message)
        self.start_btn.setEnabled(st not in (MicState.LISTENING, MicState.TRANSCRIBING))
        self.stop_btn.setEnabled(st is MicState.LISTENING)

    def start_listening(self) -> tuple[bool, str]:
        device_id = str(self.device_combo.currentData() or "")
        ok, msg = self.controller.start_listening(device_id)
        self._refresh_state()
        return ok, msg

    def stop_listening(self, *, wait_timeout_s: float | None = 5.0):
        res = self.controller.stop_and_transcribe(wait_timeout_s=wait_timeout_s)
        if res is not None and res.ok:
            self.transcript_edit.blockSignals(True)
            self.transcript_edit.setPlainText(res.text)
            self.transcript_edit.blockSignals(False)
            self.transcript_changed.emit(res.text)
        self._refresh_state()
        return res

    def discard_transcript(self) -> None:
        self.controller.discard()
        self.transcript_edit.blockSignals(True)
        self.transcript_edit.clear()
        self.transcript_edit.blockSignals(False)
        self._refresh_state()
        self.discarded.emit()
