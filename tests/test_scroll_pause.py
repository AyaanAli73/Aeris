"""Deterministic tests for AERIS Phase 8 Part 8.4: scrolling & open-palm pause."""

from __future__ import annotations

import os
import sys

import pytest

from aeris.config import DEFAULT_SETTINGS
from aeris.control.actions import ActionCoordinator, QueuedAction
from aeris.control.calibration import ReachRange
from aeris.control.scroll_pause import (
    DEFAULT_OPEN_PALM_PAUSE_S,
    ScrollPauseController,
    ScrollPausePose,
    classify_open_palm_pose,
    classify_two_finger_scroll_pose,
)
from aeris.control.session import ControlEvent, ControlStateMachine, SessionState, create_session
from aeris.outputs.input_ledger import InputKind, InputLedger, RecordingFakeAdapter
from aeris.vision.types import HandObservation, LandmarkPoint

FRAME_W = 1000.0
FRAME_H = 1000.0


def _make_pose_hand(
    *,
    tip_y: float = 0.25,
    index_ext: bool = False,
    middle_ext: bool = False,
    ring_ext: bool = False,
    pinky_ext: bool = False,
) -> HandObservation:
    # Translate the whole hand rigidly so fingers stay properly extended at every tip_y.
    offset_y = tip_y - 0.25
    wrist_y = 0.80 + offset_y
    base_y = 0.55 + offset_y
    pts: list[LandmarkPoint] = [LandmarkPoint(0.50, wrist_y, 0.0) for _ in range(21)]
    pts[0] = LandmarkPoint(0.50, wrist_y, 0.0)
    pts[1] = LandmarkPoint(0.42, 0.72 + offset_y, 0.0)
    pts[2] = LandmarkPoint(0.36, 0.62 + offset_y, 0.0)
    pts[3] = LandmarkPoint(0.32, 0.56 + offset_y, 0.0)
    pts[4] = LandmarkPoint(0.28, 0.50 + offset_y, 0.0)

    def _finger(mcp: int, pip: int, dip: int, tip: int, x: float, extended: bool) -> None:
        pts[mcp] = LandmarkPoint(x, base_y, 0.0)
        if extended:
            pts[pip] = LandmarkPoint(x, tip_y + 0.16, 0.0)
            pts[dip] = LandmarkPoint(x, tip_y + 0.08, 0.0)
            pts[tip] = LandmarkPoint(x, tip_y, 0.0)
        else:
            # Curled: tip closer to wrist than PIP.
            pts[pip] = LandmarkPoint(x, base_y - 0.10, 0.0)
            pts[dip] = LandmarkPoint(x, base_y - 0.02, 0.0)
            pts[tip] = LandmarkPoint(x, base_y + 0.05, 0.0)

    _finger(5, 6, 7, 8, 0.40, index_ext)
    _finger(9, 10, 11, 12, 0.47, middle_ext)
    _finger(13, 14, 15, 16, 0.54, ring_ext)
    _finger(17, 18, 19, 20, 0.61, pinky_ext)
    return HandObservation(landmarks=tuple(pts))


def _scroll_hand(tip_y: float) -> HandObservation:
    return _make_pose_hand(tip_y=tip_y, index_ext=True, middle_ext=True)


def _palm_hand() -> HandObservation:
    return _make_pose_hand(tip_y=0.22, index_ext=True, middle_ext=True, ring_ext=True, pinky_ext=True)


def _neutral_hand() -> HandObservation:
    return _make_pose_hand(tip_y=0.25)


def test_scroll_tremors_directions_delta_cap_pose_exit_and_pinch_conflict() -> None:
    reach = ReachRange(min_x=0.2, max_x=0.8, min_y=0.0, max_y=1.0, center_x=0.5, center_y=0.5)
    ctrl = ScrollPauseController(
        reach_range=reach,
        dead_zone=0.02,
        scroll_step=0.05,
        max_delta=0.25,
        max_steps_per_frame=3,
        natural_scroll=True,
    )

    assert classify_two_finger_scroll_pose(_scroll_hand(0.30), frame_width=FRAME_W, frame_height=FRAME_H)[0] is True
    assert classify_open_palm_pose(_palm_hand(), frame_width=FRAME_W, frame_height=FRAME_H)[0] is True

    # Engage scroll pose at y = 0.50.
    r0 = ctrl.update(_scroll_hand(0.50), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=1, timestamp_s=1.00)
    assert r0.pose is ScrollPausePose.SCROLL
    assert r0.scroll_steps == 0
    assert r0.suppress_click is True

    # Small tremor (0.01 <= dead_zone 0.02) produces zero scroll and suppresses click.
    tremor = ctrl.update(_scroll_hand(0.51), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=2, timestamp_s=1.03)
    assert tremor.scroll_steps == 0
    assert tremor.suppress_click is True
    assert tremor.reason == "scroll_dead_zone"

    # Hand moves UP (0.51 -> 0.40, delta -0.11): natural scroll produces positive scroll-up steps (+2).
    up = ctrl.update(_scroll_hand(0.40), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=3, timestamp_s=1.06)
    assert up.scroll_steps == 2
    assert up.suppress_click is True

    # Hand moves DOWN (0.40 -> 0.52, delta +0.12): produces negative scroll-down steps (-2).
    down = ctrl.update(_scroll_hand(0.52), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=4, timestamp_s=1.09)
    assert down.scroll_steps == -2
    assert down.suppress_click is True

    # Huge single-frame jump (0.52 -> 0.05) capped to max_steps_per_frame (+3).
    spike = ctrl.update(_scroll_hand(0.05), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=5, timestamp_s=1.12)
    assert spike.scroll_steps == 3

    # Pinch conflict inside scroll pose suppresses BOTH scroll and click.
    conflict = ctrl.update(_scroll_hand(0.20), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=6, timestamp_s=1.15, pinch_active=True)
    assert conflict.scroll_steps == 0
    assert conflict.suppress_click is True
    assert conflict.reason == "pinch_conflict_suppressed"

    # Exiting scroll pose stops scrolling immediately and clears state.
    exit_res = ctrl.update(_neutral_hand(), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=7, timestamp_s=1.18)
    assert exit_res.pose is ScrollPausePose.NONE
    assert exit_res.scroll_steps == 0
    assert exit_res.suppress_click is False
    assert exit_res.scroll_accumulator == 0.0


def test_open_palm_999ms_1000ms_interruption_and_release_active_drag() -> None:
    sm = ControlStateMachine(create_session(DEFAULT_SETTINGS, epoch=1))
    sm.transition(ControlEvent.START)
    sm.transition(ControlEvent.LOCK_ACQUIRED, selected_hand="ID 07")
    sm.transition(ControlEvent.ENABLE_ACTIVE, neutral_pose=True, user_approved=True)

    adapter = RecordingFakeAdapter()
    ledger = InputLedger(adapter)
    coord = ActionCoordinator(sm, ledger)

    # Simulate an active drag holding left_button plus a pending queued action.
    assert ledger.press_owned("drag-1", "left_button", InputKind.MOUSE_BUTTON, epoch=1) is True
    assert coord.enqueue(QueuedAction("q1", "click", 1, 1, "pending click")) is True

    ctrl = ScrollPauseController(pause_dwell_s=DEFAULT_OPEN_PALM_PAUSE_S, coordinator=coord)

    # Start open palm at t = 2.000, hold to t = 2.500, then interrupt -> progress resets to 0.
    p0 = ctrl.update(_palm_hand(), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=1, timestamp_s=2.000)
    assert p0.pause_progress == 0.0 and p0.suppress_click is True
    p_mid = ctrl.update(_palm_hand(), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=2, timestamp_s=2.500)
    assert p_mid.pause_progress == pytest.approx(0.5)
    assert p_mid.pause_triggered is False

    interrupted = ctrl.update(_neutral_hand(), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=3, timestamp_s=2.550)
    assert interrupted.pause_progress == 0.0
    assert sm.session.state is SessionState.ACTIVE

    # Restart open palm at t = 3.000.
    ctrl.update(_palm_hand(), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=4, timestamp_s=3.000)
    p999 = ctrl.update(_palm_hand(), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=5, timestamp_s=3.999)
    assert p999.pause_triggered is False
    assert p999.pause_progress == pytest.approx(0.999)
    assert sm.session.state is SessionState.ACTIVE
    assert ledger.is_owned("left_button") is True

    # At exactly 1000 ms: fires ONE PAUSE (not STOP), cancels queue, releases drag!
    p1000 = ctrl.update(_palm_hand(), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=6, timestamp_s=4.000)
    assert p1000.pause_triggered is True
    assert p1000.pause_progress == 1.0
    assert p1000.suppress_click is True
    assert p1000.released_inputs == ("left_button",)
    assert sm.session.state is SessionState.PAUSED  # never substitutes for STOPPED
    assert ledger.owned_inputs() == ()
    assert coord.pending_count() == 0
    assert adapter.events == [
        ("down", "left_button", "mouse_button"),
        ("up", "left_button", "mouse_button"),
    ]

    # Repeated held open-palm frame does NOT trigger a second PAUSE event.
    p_repeat = ctrl.update(_palm_hand(), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=7, timestamp_s=4.200)
    assert p_repeat.pause_triggered is False
    assert ctrl.pause_event_count == 1


def test_overlay_pause_progress_ring_offscreen_qt() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    had_cv2 = "cv2" in sys.modules
    from PySide6.QtWidgets import QApplication

    from aeris.ui.overlay import ResumeOverlay

    app = QApplication.instance() or QApplication([])
    overlay = ResumeOverlay()
    overlay.show()
    app.processEvents()

    overlay.set_pause_progress(0.5)
    assert overlay.pause_ring.progress() == pytest.approx(0.5)
    assert "50%" in overlay.pause_status_label.text()

    overlay.set_pause_progress(1.0, paused=True)
    assert overlay.pause_ring.progress() == pytest.approx(1.0)
    assert "PAUSED" in overlay.pause_status_label.text()

    overlay.set_pause_progress(0.0)
    assert overlay.pause_ring.progress() == 0.0
    assert "idle" in overlay.pause_status_label.text()

    assert ("cv2" in sys.modules) == had_cv2
    overlay.close()
