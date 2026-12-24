"""Deterministic fake-clock tests for AERIS Phase 5 Part 5.4: lock stability."""

from __future__ import annotations

from aeris.control.hand_lock import (
    HandLockTracker,
    select_control_hand,
)
from aeris.control.session import SessionState
from aeris.vision.types import (
    LANDMARKS_PER_HAND,
    HandObservation,
    LandmarkPoint,
    MarkerCorner,
    MarkerObservation,
)

FW, FH = 640.0, 480.0


def _hand_at(wx: float, wy: float, palm_w: float = 100.0) -> HandObservation:
    pts = [LandmarkPoint(0.5, 0.5, 0.0) for _ in range(LANDMARKS_PER_HAND)]
    pts[0] = LandmarkPoint(wx / FW, wy / FH, 0.0)
    pts[5] = LandmarkPoint((wx - palm_w / 2.0) / FW, (wy - 80.0) / FH, 0.0)
    pts[17] = LandmarkPoint((wx + palm_w / 2.0) / FW, (wy - 80.0) / FH, 0.0)
    return HandObservation(landmarks=tuple(pts))


def _marker_at(cx: float, cy: float, marker_id: int = 7) -> MarkerObservation:
    corners = (
        MarkerCorner(cx - 20, cy - 20),
        MarkerCorner(cx + 20, cy - 20),
        MarkerCorner(cx + 20, cy + 20),
        MarkerCorner(cx - 20, cy + 20),
    )
    return MarkerObservation(marker_id, corners, cx, cy, 1600.0, 160.0, 1.0)


def test_399ms_stays_searching_400ms_becomes_ready_not_active() -> None:
    tracker = HandLockTracker(initial_epoch=1, acquire_hold_s=0.400)
    assert tracker.begin_searching(1).state is SessionState.SEARCHING

    hand = _hand_at(200.0, 200.0)
    marker = _marker_at(200.0, 230.0)
    assoc = select_control_hand([hand], [marker], FW, FH)

    s0 = tracker.update(assoc, epoch=1, sequence=1, timestamp_s=10.000, frame_width=FW, frame_height=FH)
    assert s0.state is SessionState.SEARCHING
    assert s0.selected_hand is None

    s399 = tracker.update(assoc, epoch=1, sequence=2, timestamp_s=10.399, frame_width=FW, frame_height=FH)
    assert s399.state is SessionState.SEARCHING
    assert s399.selected_hand is None

    s400 = tracker.update(assoc, epoch=1, sequence=3, timestamp_s=10.400, frame_width=FW, frame_height=FH)
    assert s400.state is SessionState.READY
    assert s400.selected_hand is hand
    assert s400.marker_id == 7
    assert SessionState.ACTIVE not in tracker.transitions


def test_interrupted_acquisition_resets_timer() -> None:
    tracker = HandLockTracker(initial_epoch=1, acquire_hold_s=0.400)
    tracker.begin_searching(1)
    hand = _hand_at(200.0, 200.0)
    marker = _marker_at(200.0, 230.0)
    good = select_control_hand([hand], [marker], FW, FH)
    missing = select_control_hand([hand], [], FW, FH)

    tracker.update(good, 1, 1, 10.000, FW, FH)
    tracker.update(good, 1, 2, 10.200, FW, FH)
    s_miss = tracker.update(missing, 1, 3, 10.300, FW, FH)
    assert s_miss.state is SessionState.SEARCHING
    assert s_miss.pending_gesture_reset is True

    tracker.update(good, 1, 4, 10.350, FW, FH)
    assert tracker.update(good, 1, 5, 10.650, FW, FH).state is SessionState.SEARCHING
    assert tracker.update(good, 1, 6, 10.750, FW, FH).state is SessionState.READY


def test_lost_tag_continuity_conflict_reordered_and_stale_after_reset() -> None:
    tracker = HandLockTracker(initial_epoch=1, acquire_hold_s=0.400)
    tracker.begin_searching(1)
    hand = _hand_at(200.0, 200.0)
    distractor = _hand_at(500.0, 200.0)
    marker = _marker_at(200.0, 230.0)

    good = select_control_hand([hand, distractor], [marker], FW, FH)
    tracker.update(good, 1, 1, 1.0, FW, FH)
    s_ready = tracker.update(good, 1, 2, 1.4, FW, FH)
    assert s_ready.state is SessionState.READY
    assert s_ready.selected_hand is hand

    # Reordered old sequence ignored.
    s_old = tracker.update(select_control_hand([], [], FW, FH), 1, 1, 1.5, FW, FH)
    assert s_old.state is SessionState.READY

    # Lost tag -> immediately LOST, clears selection, resets pending gesture.
    s_lost = tracker.update(select_control_hand([distractor], [], FW, FH), 1, 3, 1.6, FW, FH)
    assert s_lost.state is SessionState.LOST
    assert s_lost.selected_hand is None
    assert s_lost.pending_gesture_reset is True

    # Recovery must go LOST -> SEARCHING -> READY (never direct ACTIVE).
    s_rec1 = tracker.update(good, 1, 4, 1.7, FW, FH)
    assert s_rec1.state is SessionState.SEARCHING
    assert s_rec1.selected_hand is None
    s_rec2 = tracker.update(good, 1, 5, 2.1, FW, FH)
    assert s_rec2.state is SessionState.READY
    assert SessionState.ACTIVE not in tracker.transitions
    assert tracker.transitions == [
        SessionState.PAUSED,
        SessionState.SEARCHING,
        SessionState.READY,
        SessionState.LOST,
        SessionState.SEARCHING,
        SessionState.READY,
    ]

    # Reset to epoch 2 ignores stale epoch-1 frame.
    tracker.reset(epoch=2, paused=False)
    s_stale = tracker.update(good, epoch=1, sequence=99, timestamp_s=3.0, frame_width=FW, frame_height=FH)
    assert s_stale.state is SessionState.SEARCHING
    assert s_stale.selected_hand is None
