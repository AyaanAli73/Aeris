"""Deterministic & offscreen Qt tests for Phase 14 Part 14.5: privacy controls."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from aeris.control.session import SessionState
from aeris.services.database import open_aeris_database
from aeris.services.diagnostics import (
    DiagnosticLog,
    PrivacyPermissions,
    is_shortcut_allowed,
)
from aeris.services.profiles import UserProfile
from aeris.ui.privacy import PrivacyControlPanel


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def test_sentinels_excluded_from_diagnostic_summary_and_export(tmp_path: Path) -> None:
    had_cv2 = "cv2" in sys.modules
    sentinels = (
        "SENTINEL_DRAFT_SECRET",
        "SENTINEL_TRANSCRIPT_TEXT",
        "AIza_SENTINEL_KEY_999",
        "sk-SENTINEL_TOKEN_111",
        "C:\\Users\\SENTINEL_PERSON\\private.mp4",
    )

    log = DiagnosticLog()
    log.record("frame_processed", count=10, duration_ms=12.4, reason_code="ok")
    for s in sentinels:
        log.record(s, count=1, reason_code=s)

    extra = {
        "draft": sentinels[0],
        "transcript": sentinels[1],
        "api_key": sentinels[2],
        "audio": b"raw_audio_bytes",
        "video": b"raw_video_bytes",
        "file_path": sentinels[4],
        "valid_frame_count": 42,
    }
    export_path = tmp_path / "diag.json"
    ok, reason = log.export_redacted_json(export_path, extra_fields=extra)
    assert ok and reason == "exported"

    raw_text = export_path.read_text(encoding="utf-8")
    for s in sentinels:
        assert s not in raw_text
    assert "raw_audio_bytes" not in raw_text
    assert "raw_video_bytes" not in raw_text
    assert '"valid_frame_count": 42' in raw_text
    assert '"contains_personal_content": false' in raw_text
    assert '"contains_credentials": false' in raw_text
    assert ("cv2" in sys.modules) == had_cv2


def test_independent_controls_revocation_hidden_modes_and_phase14_check(tmp_path: Path) -> None:
    released = {"cam": 0, "mic": 0, "cloud": 0}
    perms = PrivacyPermissions(
        on_release_camera=lambda: released.__setitem__("cam", released["cam"] + 1),
        on_release_mic=lambda: released.__setitem__("mic", released["mic"] + 1),
        on_invalidate_cloud=lambda: released.__setitem__("cloud", released["cloud"] + 1),
    )

    # All start OFF.
    assert not (
        perms.camera_enabled
        or perms.microphone_enabled
        or perms.screen_crop_enabled
        or perms.cloud_online_enabled
    )

    # Camera & mic release independently on OFF.
    perms.set_camera(True)
    perms.set_microphone(True)
    perms.set_camera(False)
    assert released["cam"] == 1 and released["mic"] == 0
    perms.set_microphone(False)
    assert released["mic"] == 1

    # Cloud disabled mid-request invalidates pending approval immediately.
    perms.set_screen_crop(True)
    perms.set_cloud_online(True)
    ok, epoch, _ = perms.approve_single_cloud_request("tok-1")
    assert ok and perms.is_cloud_approval_valid("tok-1", epoch) is True
    perms.set_cloud_online(False)
    assert perms.is_cloud_approval_valid("tok-1", epoch) is False
    assert released["cloud"] == 1

    # Shortcuts for hidden/unselected modes never trigger actions.
    enabled_modes = frozenset({"practice", "keyboard", "slides"})
    assert is_shortcut_allowed("practice", enabled_modes) is True
    assert is_shortcut_allowed("media", enabled_modes) is False
    assert is_shortcut_allowed("viewer_3d", enabled_modes) is False

    # Phase 14 completion check: new & saved profile start Paused & offline.
    db_path = tmp_path / "p14.sqlite"
    opened = open_aeris_database(db_path)
    assert opened.restored_session_state is SessionState.PAUSED
    opened.db.save_profile(UserProfile(profile_id="student", name="Student"))
    opened.db.close()

    reopened = open_aeris_database(db_path)
    assert reopened.restored_session_state is SessionState.PAUSED
    assert reopened.db.restores_action_permission() is False
    reopened.db.close()


def test_privacy_control_panel_ui_and_log_delete() -> None:
    app = _ensure_app()
    log = DiagnosticLog()
    log.record("click_target", count=3, duration_ms=5.2, reason_code="ok")
    panel = PrivacyControlPanel(diagnostic_log=log)
    panel.resize(860, 560)
    panel.show()
    app.processEvents()

    for w in (
        panel.camera_cb,
        panel.mic_cb,
        panel.crop_cb,
        panel.cloud_cb,
        panel.preview_btn,
        panel.export_btn,
        panel.delete_logs_btn,
        panel.disable_all_btn,
    ):
        assert w.focusPolicy() == Qt.FocusPolicy.StrongFocus
        assert bool(w.accessibleName())

    panel.camera_cb.setChecked(True)
    panel.cloud_cb.setChecked(True)
    panel.preview_btn.click()
    assert "click_target" in panel.summary_preview.toPlainText()

    panel.disable_all_btn.click()
    assert not panel.camera_cb.isChecked()
    assert not panel.cloud_cb.isChecked()

    panel.delete_logs_btn.click()
    assert panel.summary_preview.toPlainText() == ""

    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules
    panel.close()
