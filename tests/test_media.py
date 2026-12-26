"""Deterministic & offscreen Qt tests for Phase 13 Part 13.1: media viewer."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from aeris.control.media_actions import (
    MediaActionController,
    MediaActionKind,
    MediaPlaybackState,
    MediaTarget,
)
from aeris.control.session import SessionMode, SessionState
from aeris.ui.media import FakeMediaBackend, MediaViewerPanel


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def test_pinch_play_pause_single_fire_and_wrong_mode_blocked() -> None:
    had_cv2 = "cv2" in sys.modules
    app = _ensure_app()
    backend = FakeMediaBackend()
    panel = MediaViewerPanel(backend=backend)
    panel.resize(900, 560)
    panel.show()
    app.processEvents()

    assert backend.affects_system_volume is False
    ok, _ = panel.load_file("authorized_silent_test.mp4")
    assert ok and backend.state() is MediaPlaybackState.PAUSED

    # Wrong mode must NOT toggle playback, and a pinch carried across mode boundary must not fire.
    ev_wrong = panel.handle_gesture_step(
        target=MediaTarget.PLAY_PAUSE_BUTTON,
        pinch_active=True,
        pointer_x=0.2,
        epoch=1,
        session_state=SessionState.ACTIVE,
        mode=SessionMode.PRACTICE,
        lock_valid=True,
    )
    assert ev_wrong.kind is MediaActionKind.NONE and ev_wrong.reason == "wrong_mode"
    assert backend.play_count == 0
    ev_carry = panel.handle_gesture_step(
        target=MediaTarget.PLAY_PAUSE_BUTTON,
        pinch_active=True,
        pointer_x=0.2,
        epoch=1,
        session_state=SessionState.ACTIVE,
        mode=SessionMode.MEDIA,
        lock_valid=True,
    )
    assert ev_carry.kind is MediaActionKind.NONE and backend.play_count == 0
    panel.handle_gesture_step(
        target=MediaTarget.PLAY_PAUSE_BUTTON,
        pinch_active=False,
        pointer_x=0.2,
        epoch=1,
        session_state=SessionState.ACTIVE,
        mode=SessionMode.MEDIA,
        lock_valid=True,
    )
    assert backend.play_count == 0

    # One short pinch on Play/Pause fires ONCE on release; holding does not repeat.
    ev_down = panel.handle_gesture_step(
        target=MediaTarget.PLAY_PAUSE_BUTTON,
        pinch_active=True,
        pointer_x=0.2,
        epoch=1,
        session_state=SessionState.ACTIVE,
        mode=SessionMode.MEDIA,
        lock_valid=True,
    )
    assert ev_down.kind is MediaActionKind.NONE and backend.play_count == 0
    ev_hold = panel.handle_gesture_step(
        target=MediaTarget.PLAY_PAUSE_BUTTON,
        pinch_active=True,
        pointer_x=0.2,
        epoch=1,
        session_state=SessionState.ACTIVE,
        mode=SessionMode.MEDIA,
        lock_valid=True,
    )
    assert ev_hold.kind is MediaActionKind.NONE and backend.play_count == 0
    ev_rel = panel.handle_gesture_step(
        target=MediaTarget.PLAY_PAUSE_BUTTON,
        pinch_active=False,
        pointer_x=0.2,
        epoch=1,
        session_state=SessionState.ACTIVE,
        mode=SessionMode.MEDIA,
        lock_valid=True,
    )
    assert ev_rel.kind is MediaActionKind.TOGGLE_PLAY_PAUSE
    assert ev_rel.affects_system_volume is False
    assert backend.play_count == 1 and backend.state() is MediaPlaybackState.PLAYING

    # Second short pinch pauses once.
    panel.handle_gesture_step(target=MediaTarget.PLAY_PAUSE_BUTTON, pinch_active=True, pointer_x=0.2, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.MEDIA, lock_valid=True)
    panel.handle_gesture_step(target=MediaTarget.PLAY_PAUSE_BUTTON, pinch_active=False, pointer_x=0.2, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.MEDIA, lock_valid=True)
    assert backend.pause_count == 1 and backend.state() is MediaPlaybackState.PAUSED

    assert ("cv2" in sys.modules) == had_cv2
    panel.close()


def test_volume_handle_bounds_release_loss_and_stop() -> None:
    app = _ensure_app()
    backend = FakeMediaBackend()
    ctrl = MediaActionController(initial_volume=0.50, volume_sensitivity=1.0)
    panel = MediaViewerPanel(backend=backend, controller=ctrl)
    panel.load_file("authorized_silent_test.mp4")

    # Grab handle and drag up past max -> clamped to 1.0 (100%).
    panel.handle_gesture_step(target=MediaTarget.VOLUME_HANDLE, pinch_active=True, pointer_x=0.50, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.MEDIA, lock_valid=True)
    ev_max = panel.handle_gesture_step(target=MediaTarget.VOLUME_HANDLE, pinch_active=True, pointer_x=1.40, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.MEDIA, lock_valid=True)
    assert ev_max.kind is MediaActionKind.VOLUME_CHANGE and ev_max.volume == 1.0
    assert panel.volume_slider.value() == 100
    assert ev_max.affects_system_volume is False

    # Drag down past min -> clamped to 0.0 (0%).
    ev_min = panel.handle_gesture_step(target=MediaTarget.VOLUME_HANDLE, pinch_active=True, pointer_x=-0.50, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.MEDIA, lock_valid=True)
    assert ev_min.volume == 0.0 and panel.volume_slider.value() == 0

    # Release stops volume updates immediately even if pointer keeps moving.
    ev_rel = panel.handle_gesture_step(target=MediaTarget.VOLUME_HANDLE, pinch_active=False, pointer_x=0.80, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.MEDIA, lock_valid=True)
    assert ev_rel.kind is MediaActionKind.VOLUME_RELEASE
    vol_after_release = backend.volume()
    hist_len = len(backend.volume_history)
    panel.handle_gesture_step(target=MediaTarget.VOLUME_HANDLE, pinch_active=False, pointer_x=0.99, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.MEDIA, lock_valid=True)
    assert backend.volume() == vol_after_release and len(backend.volume_history) == hist_len

    # Tracking loss while dragging immediately releases handle.
    panel.handle_gesture_step(target=MediaTarget.VOLUME_HANDLE, pinch_active=True, pointer_x=0.50, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.MEDIA, lock_valid=True)
    ev_loss = panel.handle_gesture_step(target=MediaTarget.VOLUME_HANDLE, pinch_active=True, pointer_x=0.70, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.MEDIA, lock_valid=False)
    assert ev_loss.kind is MediaActionKind.VOLUME_RELEASE
    assert not ctrl.is_dragging_volume

    # Stop button stops playback and releases drag.
    panel.handle_gesture_step(target=MediaTarget.VOLUME_HANDLE, pinch_active=True, pointer_x=0.50, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.MEDIA, lock_valid=True)
    panel.stop_btn.click()
    assert not ctrl.is_dragging_volume
    assert backend.stop_count >= 1
    assert backend.state() is MediaPlaybackState.STOPPED

    # Keyboard accessibility check.
    for w in (panel.open_btn, panel.play_pause_btn, panel.stop_btn, panel.volume_slider):
        assert w.focusPolicy() == Qt.FocusPolicy.StrongFocus
        assert bool(w.accessibleName())
    panel.close()


def test_file_load_failure_shows_error_and_blocks_play() -> None:
    app = _ensure_app()
    backend = FakeMediaBackend(fail_load_reason="unsupported_codec")
    panel = MediaViewerPanel(backend=backend)
    ok, reason = panel.load_file("broken.mp4")
    assert not ok and reason == "unsupported_codec"
    assert backend.state() is MediaPlaybackState.ERROR
    assert "error" in panel.status_label.text().lower()

    panel.play_pause_btn.click()
    assert backend.play_count == 0
    assert "error" in panel.status_label.text().lower()
    app.processEvents()
    panel.close()
