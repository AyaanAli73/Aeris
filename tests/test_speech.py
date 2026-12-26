"""Deterministic & offscreen Qt tests for Phase 11 Part 11.1: local speech."""

from __future__ import annotations

import os
import sys
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from aeris.services.speech import (
    FakeAudioRecorder,
    FakeWhisperTranscriber,
    LocalWhisperTranscriber,
    MicState,
    SpeechErrorKind,
    SpeechSessionController,
)
from aeris.ui.voice import VoiceControlPanel


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def test_fake_record_stop_releases_mic_and_transcribes_locally() -> None:
    rec = FakeAudioRecorder()
    tr = FakeWhisperTranscriber(transcript_text="Which day had the most visits?")
    ctrl = SpeechSessionController(rec, tr)

    assert ctrl.state is MicState.IDLE
    ok, _ = ctrl.start_listening("mic-0")
    assert ok is True and ctrl.state is MicState.LISTENING and rec.is_open is True

    res = ctrl.stop_and_transcribe(wait_timeout_s=2.0)
    assert res is not None and res.ok is True
    assert res.text == "Which day had the most visits?"
    assert ctrl.state is MicState.READY
    assert rec.is_open is False and rec.release_count == 1
    assert tr.call_count == 1


def test_cancel_ignores_stale_result_and_timeout_releases_mic() -> None:
    # 1. Cancel mid-transcription ignores stale result.
    rec = FakeAudioRecorder()
    slow_tr = FakeWhisperTranscriber(transcript_text="STALE TEXT", delay_s=0.30)
    ctrl = SpeechSessionController(rec, slow_tr)
    ctrl.start_listening("mic-0")
    ctrl.stop_and_transcribe(wait_timeout_s=None)  # background thread running
    assert ctrl.state is MicState.TRANSCRIBING
    assert rec.release_count == 1

    ctrl.discard()
    assert ctrl.state is MicState.IDLE
    assert ctrl.transcript == ""
    ctrl.shutdown()
    assert ctrl.transcript == ""  # stale text NEVER overwrote discarded state!

    # 2. Timeout returns TIMEOUT and releases mic cleanly.
    rec2 = FakeAudioRecorder()
    very_slow = FakeWhisperTranscriber(delay_s=2.0)
    ctrl2 = SpeechSessionController(rec2, very_slow)
    ctrl2.start_listening("mic-0")
    out = ctrl2.stop_and_transcribe(wait_timeout_s=0.05)
    assert out is not None and out.ok is False and out.error_kind is SpeechErrorKind.TIMEOUT
    assert rec2.is_open is False and rec2.release_count == 1
    ctrl2.shutdown()


def test_denied_permission_no_device_and_missing_model() -> None:
    # Permission denied.
    denied = SpeechSessionController(
        FakeAudioRecorder(start_error=SpeechErrorKind.PERMISSION_DENIED),
        FakeWhisperTranscriber(),
    )
    ok, _ = denied.start_listening("mic-0")
    assert ok is False and denied.last_error is SpeechErrorKind.PERMISSION_DENIED

    # No device.
    nodev = SpeechSessionController(FakeAudioRecorder(devices=()), FakeWhisperTranscriber())
    ok2, _ = nodev.start_listening("mic-0")
    assert ok2 is False and nodev.last_error is SpeechErrorKind.NO_DEVICE

    # Missing local Whisper model isolated cleanly from startup.
    missing = LocalWhisperTranscriber(model_path=None)
    avail, kind, _ = missing.is_available()
    assert avail is False and kind is SpeechErrorKind.MODEL_MISSING


def test_voice_panel_edit_discard_and_language_offscreen_qt() -> None:
    had_cv2 = "cv2" in sys.modules
    app = _ensure_app()
    rec = FakeAudioRecorder()
    tr = FakeWhisperTranscriber(transcript_text="Kaunse din sabse zyada visits hue?")
    ctrl = SpeechSessionController(rec, tr)
    panel = VoiceControlPanel(controller=ctrl)
    panel.resize(760, 420)
    panel.show()
    app.processEvents()

    assert "Idle" in panel.mic_state_badge.text()

    # Select Hindi, start, stop -> editable transcript appears.
    panel.language_combo.setCurrentIndex(2)  # hi
    assert ctrl.language == "hi"
    panel.start_btn.click()
    assert "Listening" in panel.mic_state_badge.text()
    panel.stop_listening(wait_timeout_s=2.0)
    assert panel.transcript_edit.toPlainText() == "Kaunse din sabse zyada visits hue?"
    assert "Ready" in panel.mic_state_badge.text()

    # Acceptance criterion: user can edit OR discard the question.
    panel.transcript_edit.setPlainText("Which day had the most visits?")
    app.processEvents()
    assert ctrl.transcript == "Which day had the most visits?"

    panel.discard_btn.click()
    app.processEvents()
    assert panel.transcript_edit.toPlainText() == ""
    assert ctrl.transcript == ""

    assert ("cv2" in sys.modules) == had_cv2
    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules
    panel.close()
    ctrl.shutdown()
