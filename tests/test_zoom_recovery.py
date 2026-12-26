"""Deterministic & offscreen Qt tests for Phase 13 Part 13.5: zoom recovery."""

from __future__ import annotations

import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from aeris.control.media_actions import MediaPlaybackState, MediaTarget
from aeris.control.session import SessionMode, SessionState
from aeris.control.two_hands import TwoHandZoomController
from aeris.control.viewer_gestures import OneHandViewerController
from aeris.ui.media import FakeMediaBackend, MediaViewerPanel
from aeris.ui.model_viewer import INITIAL_VIEWER_STATE, ModelViewerPanel
from aeris.vision.types import HandObservation, LandmarkPoint, MarkerCorner, MarkerObservation

FRAME_W = 1000.0
FRAME_H = 1000.0


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def _hand(wx: float, wy: float) -> HandObservation:
    pts = []
    for i in range(21):
        if i == 0:
            pts.append(LandmarkPoint(wx, wy, 0.0))
        elif i == 5:
            pts.append(LandmarkPoint(wx - 0.04, wy - 0.08, 0.0))
        elif i == 17:
            pts.append(LandmarkPoint(wx + 0.04, wy - 0.08, 0.0))
        else:
            pts.append(LandmarkPoint(wx + (i % 5 - 2) * 0.015, wy - 0.04 - (i // 5) * 0.02, 0.0))
    return HandObservation(landmarks=tuple(pts))


def _marker(mid: int, cx: float, cy: float) -> MarkerObservation:
    h = 12.0
    corners = (
        MarkerCorner(cx - h, cy - h),
        MarkerCorner(cx + h, cy - h),
        MarkerCorner(cx + h, cy + h),
        MarkerCorner(cx - h, cy + h),
    )
    return MarkerObservation(mid, corners, cx, cy, 576.0, 96.0, 1.0)


def test_marker_loss_freezes_blocks_jump_on_return_and_rearms_cleanly() -> None:
    had_cv2 = "cv2" in sys.modules
    app = _ensure_app()
    ctrl = TwoHandZoomController(initial_zoom=1.0)
    panel = ModelViewerPanel(use_webengine=False)
    panel.attach_two_hand_controller(ctrl)
    panel.resize(820, 560)
    panel.show()
    app.processEvents()

    # 1. Establish 200 px baseline and zoom to 260 px -> 1.30x.
    r0 = ctrl.step([_hand(0.40, 0.50), _hand(0.60, 0.50)], [_marker(7, 400, 500), _marker(23, 600, 500)], FRAME_W, FRAME_H, two_hand_mode_enabled=True, zoom_active=True, epoch=1, sequence=1, timestamp_s=1.0, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D)
    panel.apply_two_hand_result(r0)
    r1 = ctrl.step([_hand(0.37, 0.50), _hand(0.63, 0.50)], [_marker(7, 370, 500), _marker(23, 630, 500)], FRAME_W, FRAME_H, two_hand_mode_enabled=True, zoom_active=True, epoch=1, sequence=2, timestamp_s=1.1, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D)
    panel.apply_two_hand_result(r1)
    assert math.isclose(panel.current_state().zoom, 1.30, abs_tol=1e-6)

    # 2. Remove marker ID 23 -> model FREEZES at 1.30x (no reset, no emit).
    r_loss = ctrl.step([_hand(0.37, 0.50), _hand(0.63, 0.50)], [_marker(7, 370, 500)], FRAME_W, FRAME_H, two_hand_mode_enabled=True, zoom_active=True, epoch=1, sequence=3, timestamp_s=1.2, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D)
    panel.apply_two_hand_result(r_loss)
    assert not r_loss.emitted and ctrl.awaiting_rearm is True
    assert math.isclose(panel.current_state().zoom, 1.30, abs_tol=1e-6)
    assert "frozen" in panel.note_label.text().lower()

    # 3. Marker returns at a MUCH different distance (400 px) with already-closed pinch -> NO JUMP!
    r_ret = ctrl.step([_hand(0.30, 0.50), _hand(0.70, 0.50)], [_marker(7, 300, 500), _marker(23, 700, 500)], FRAME_W, FRAME_H, two_hand_mode_enabled=True, zoom_active=True, epoch=1, sequence=4, timestamp_s=1.3, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D)
    panel.apply_two_hand_result(r_ret)
    assert not r_ret.emitted and r_ret.reason == "frozen_awaiting_rearm"
    assert math.isclose(panel.current_state().zoom, 1.30, abs_tol=1e-6)

    # 4. Explicit rearm establishes a fresh 400 px baseline from current 1.30x zoom.
    panel.rearm_two_hand_btn.click()
    assert ctrl.awaiting_rearm is False
    r_new0 = ctrl.step([_hand(0.30, 0.50), _hand(0.70, 0.50)], [_marker(7, 300, 500), _marker(23, 700, 500)], FRAME_W, FRAME_H, two_hand_mode_enabled=True, zoom_active=True, epoch=1, sequence=5, timestamp_s=1.4, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D)
    panel.apply_two_hand_result(r_new0)
    assert not r_new0.emitted and math.isclose(r_new0.baseline_distance_px or 0.0, 400.0, abs_tol=1e-6)

    r_new1 = ctrl.step([_hand(0.28, 0.50), _hand(0.72, 0.50)], [_marker(7, 280, 500), _marker(23, 720, 500)], FRAME_W, FRAME_H, two_hand_mode_enabled=True, zoom_active=True, epoch=1, sequence=6, timestamp_s=1.5, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D)
    panel.apply_two_hand_result(r_new1)
    assert math.isclose(panel.current_state().zoom, 1.30 * (440.0 / 400.0), abs_tol=1e-5)

    # 5. Duplicate tag freezes again without changing displayed zoom.
    frozen_z = panel.current_state().zoom
    r_dup = ctrl.step([_hand(0.28, 0.50), _hand(0.72, 0.50)], [_marker(7, 280, 500), _marker(23, 720, 500), _marker(23, 730, 500)], FRAME_W, FRAME_H, two_hand_mode_enabled=True, zoom_active=True, epoch=1, sequence=7, timestamp_s=1.6, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D)
    panel.apply_two_hand_result(r_dup)
    assert not r_dup.emitted and r_dup.reason == "duplicate_marker_id_23"
    assert math.isclose(panel.current_state().zoom, frozen_z, abs_tol=1e-6)

    assert ("cv2" in sys.modules) == had_cv2
    panel.close()


def test_one_hand_slider_stop_reset_and_phase13_completion_check() -> None:
    app = _ensure_app()
    # One-hand user zooms via large slider, stops, resets, and switches off two-hand mode cleanly.
    ctrl = TwoHandZoomController(initial_zoom=1.0)
    viewer = ModelViewerPanel(use_webengine=False)
    viewer.attach_two_hand_controller(ctrl)
    viewer.resize(820, 560)
    viewer.show()
    app.processEvents()

    for w in (viewer.zoom_slider, viewer.stop_btn, viewer.rearm_two_hand_btn, viewer.reset_btn):
        assert w.focusPolicy() == Qt.FocusPolicy.StrongFocus
        assert bool(w.accessibleName())

    viewer.zoom_slider.setValue(225)
    assert math.isclose(viewer.current_state().zoom, 2.25, abs_tol=1e-6)
    assert math.isclose(ctrl.zoom, 2.25, abs_tol=1e-6)
    assert "2.25x" in viewer.zoom_label.text()

    viewer.stop_btn.click()
    assert "stopped" in viewer.note_label.text().lower()
    assert math.isclose(viewer.current_state().zoom, 2.25, abs_tol=1e-6)

    # Rotate + Move with one hand never leaks to desktop pointer or slides.
    one_hand = OneHandViewerController(tool="rotate")
    one_hand.step(pointer_xy=(0.5, 0.5), pinch_active=True, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D, lock_valid=True)
    rot_res = one_hand.step(pointer_xy=(0.65, 0.45), pinch_active=True, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D, lock_valid=True)
    assert rot_res.emitted and not rot_res.dispatches_desktop_pointer and not rot_res.changes_slides
    assert viewer.send_command(rot_res.command).ok

    # Reset restores exact starting pose & slider.
    viewer.reset_btn.click()
    assert viewer.current_state().zoom == INITIAL_VIEWER_STATE.zoom
    assert viewer.current_state().rot_y == INITIAL_VIEWER_STATE.rot_y
    assert viewer.zoom_slider.value() == 100
    assert "does not measure exact physical depth" in viewer.note_label.text().lower()

    # Playback check in Media viewer (Phase 13 completion check).
    media = MediaViewerPanel(backend=FakeMediaBackend())
    assert media.load_file("authorized_silent_test.mp4")[0] is True
    media.handle_gesture_step(target=MediaTarget.PLAY_PAUSE_BUTTON, pinch_active=True, pointer_x=0.2, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.MEDIA, lock_valid=True)
    media.handle_gesture_step(target=MediaTarget.PLAY_PAUSE_BUTTON, pinch_active=False, pointer_x=0.2, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.MEDIA, lock_valid=True)
    assert media.backend.state() is MediaPlaybackState.PLAYING
    assert media.backend.affects_system_volume is False

    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules
    media.close()
    viewer.close()
