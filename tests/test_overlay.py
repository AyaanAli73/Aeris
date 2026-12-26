"""Deterministic & offscreen Qt tests for Phase 14 Part 14.2: status strip."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtWidgets import QApplication

from aeris.control.resume import LOST_GUIDANCE_MESSAGE
from aeris.control.session import SessionMode, SessionState
from aeris.ui.dashboard import AerisDashboard
from aeris.ui.overlay import StatusStripOverlay, clamp_strip_position, sanitize_action_label


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def test_status_strip_all_states_lost_message_stale_and_privacy() -> None:
    had_cv2 = "cv2" in sys.modules
    app = _ensure_app()
    strip = StatusStripOverlay()
    strip.show()
    app.processEvents()

    # Check every state pairs colour + text badge.
    for st in (
        SessionState.PAUSED,
        SessionState.SEARCHING,
        SessionState.READY,
        SessionState.ACTIVE,
        SessionState.LOST,
        SessionState.STOPPED,
    ):
        strip.update_status(st, mode=SessionMode.PRACTICE, last_action="Click Target A")
        assert "[" in strip.state_label.text() and "]" in strip.state_label.text()
        if st is SessionState.ACTIVE:
            assert strip.shows_active_green is True
        else:
            assert strip.shows_active_green is False

    # On Lost, exact recovery phrase appears & no green Active signal remains.
    strip.update_status(SessionState.LOST, mode=SessionMode.SLIDES, reason="marker_occluded")
    assert LOST_GUIDANCE_MESSAGE in strip.guidance_label.text()
    assert strip.shows_active_green is False
    assert "Slides" in strip.mode_label.text()

    # Stale diagnostic clears green Active immediately.
    strip.update_status(SessionState.ACTIVE, mode=SessionMode.PRACTICE, stale=True)
    assert strip.shows_active_green is False
    assert "[STALE]" in strip.state_label.text()

    # Private draft/key/path strings never leak onto the strip.
    assert sanitize_action_label("draft: secret password") == "Action hidden (privacy)"
    assert sanitize_action_label("AIzaSyFakeKey123456") == "Action hidden (privacy)"
    assert sanitize_action_label("C:\\Users\\Alice\\file.txt") == "Action hidden (privacy)"
    assert sanitize_action_label("Next Slide") == "Next Slide"

    assert ("cv2" in sys.modules) == had_cv2
    strip.close()


def test_status_strip_clamping_minimize_main_window_and_stop_focus() -> None:
    app = _ensure_app()
    dash = AerisDashboard()
    dash.show()
    strip = StatusStripOverlay()
    strip.show()
    stop_hits = [0]
    strip.stop_requested.connect(lambda: stop_hits.__setitem__(0, stop_hits[0] + 1))

    # Minimising the main window leaves the status strip visible & reachable.
    dash.showMinimized()
    app.processEvents()
    assert strip.isVisible() is True

    # Reposition clamping across small & normal displays.
    small = QRect(0, 0, 800, 600)
    clamped_hi = clamp_strip_position(QPoint(5000, 4000), (360, 80), small)
    assert clamped_hi.x() <= 800 - 360 and clamped_hi.y() <= 600 - 80
    clamped_lo = clamp_strip_position(QPoint(-200, -100), (360, 80), small)
    assert clamped_lo == QPoint(0, 0)

    moved = strip.move_clamped(QPoint(9999, 9999), small)
    assert moved.x() >= 0 and moved.x() <= small.right()

    # Physical Stop stays keyboard-focusable and emits without a gesture.
    assert strip.stop_btn.focusPolicy() == Qt.FocusPolicy.StrongFocus
    assert bool(strip.stop_btn.accessibleName())
    strip.stop_btn.click()
    assert stop_hits[0] == 1

    strip.close()
    dash.close()
