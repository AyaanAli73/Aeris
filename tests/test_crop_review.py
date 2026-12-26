"""Deterministic & offscreen Qt tests for Phase 11 Part 11.3: crop review."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from aeris.services.screen_selection import (
    CropReviewSession,
    clip_and_normalize_rect,
    render_sample_chart,
)
from aeris.ui.review import CropReviewPanel


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def test_clipping_negative_coords_zero_size_and_pixel_isolation() -> None:
    _ensure_app()
    chart = render_sample_chart(640, 360)

    # Negative coords clipped cleanly to (0, 0, 200, 150).
    b_neg, r_neg = clip_and_normalize_rect(-50, -30, 200, 150, source_width=640, source_height=360)
    assert r_neg == "ok" and b_neg is not None
    assert (b_neg.left, b_neg.top, b_neg.width, b_neg.height) == (0, 0, 200, 150)

    # Reversed drag normalizes cleanly.
    b_rev, _ = clip_and_normalize_rect(300, 200, 100, 80, source_width=640, source_height=360)
    assert b_rev is not None and (b_rev.left, b_rev.top, b_rev.width, b_rev.height) == (100, 80, 200, 120)

    # Zero-size region rejected.
    b_zero, r_zero = clip_and_normalize_rect(100, 100, 100, 200, source_width=640, source_height=360)
    assert b_zero is None and r_zero == "zero_size_region"

    # Crop only contains intended pixels & excludes desktop/webcam/audio.
    sess = CropReviewSession()
    payload, reason = sess.prepare_crop(
        chart, 48, 48, 592, 330, selection_id="sel-1", question="Which day had the most visits?"
    )
    assert reason == "ok" and payload is not None
    assert payload.selection.includes_full_desktop is False
    assert payload.selection.includes_webcam is False
    assert payload.selection.includes_audio is False
    reopened = QImage.fromData(payload.crop_png_bytes, "PNG")
    assert reopened.width() == 544 and reopened.height() == 282
    assert reopened.pixelColor(0, 0) == chart.pixelColor(48, 48)


def test_edit_after_approval_monitor_change_cancel_and_send_once() -> None:
    had_cv2 = "cv2" in sys.modules
    app = _ensure_app()
    chart = render_sample_chart(640, 360)
    sess = CropReviewSession()
    payload, _ = sess.prepare_crop(
        chart, 40, 40, 580, 320, selection_id="sel-2", source_id="sample_chart", monitor_id="mon-1", question="Peak day?"
    )
    assert payload is not None

    # Monitor/window change discards crop & revokes consent.
    assert sess.approve() is True
    assert sess.notify_context_changed("other_window", "mon-2") is True
    assert sess.payload is None
    assert sess.can_send_once()[0] is False

    # UI review test: editing text invalidates approval; Cancel yields zero sends.
    payload2, _ = sess.prepare_crop(
        chart, 40, 40, 580, 320, selection_id="sel-3", question="Which day had the most visits?"
    )
    assert payload2 is not None
    panel = CropReviewPanel(session=sess)
    panel.resize(640, 520)
    panel.show()
    app.processEvents()

    sent: list[object] = []
    panel.send_once_requested.connect(sent.append)
    panel.load_payload(payload2)
    assert panel.send_btn.isEnabled() is False

    # Approve, then edit text -> approval MUST be invalidated!
    panel.consent_checkbox.setChecked(True)
    assert panel.send_btn.isEnabled() is True
    panel.question_edit.setPlainText("Modified question?")
    app.processEvents()
    assert panel.consent_checkbox.isChecked() is False
    assert panel.send_btn.isEnabled() is False

    # Acceptance criterion: Cancel discards crop with ZERO network requests.
    panel.cancel_btn.click()
    assert sent == []
    assert sess.payload is None

    # Re-load, approve, send once -> single emission, then disabled.
    payload3, _ = sess.prepare_crop(
        chart, 40, 40, 580, 320, selection_id="sel-4", question="Which day had the most visits?"
    )
    assert payload3 is not None
    panel.load_payload(payload3)
    panel.consent_checkbox.setChecked(True)
    panel.send_btn.click()
    assert len(sent) == 1
    assert panel.send_btn.isEnabled() is False
    assert sess.payload is None

    assert ("cv2" in sys.modules) == had_cv2
    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules
    panel.close()
