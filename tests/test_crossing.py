"""Deterministic crossing and 10-trial distraction tests (Phase 5 Part 5.5).

Uses the inert practice event sink — no webcam, no OS input, no raw video.
Synthetic outcomes verify software rules only; physical volunteer trials are
tracked as Pending in docs/hand-lock-trials.md.
"""

from __future__ import annotations

from aeris.control.hand_lock import (
    AssociationStatus,
    HandLockTracker,
    select_control_hand,
)
from aeris.control.session import SessionState
from aeris.outputs.practice import InertPracticeEventSink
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


def _acquire_ready(
    tracker: HandLockTracker,
    hand: HandObservation,
    marker: MarkerObservation,
    epoch: int,
    start_seq: int,
    start_t: float,
) -> tuple[int, float]:
    tracker.begin_searching(epoch)
    assoc = select_control_hand([hand], [marker], FW, FH)
    snap = tracker.update(assoc, epoch, start_seq, start_t, FW, FH)
    assert snap.state is SessionState.SEARCHING
    snap2 = tracker.update(assoc, epoch, start_seq + 1, start_t + 0.45, FW, FH)
    assert snap2.state is SessionState.READY
    assert snap2.selected_hand is hand
    return start_seq + 2, start_t + 0.50


def test_wave_unmarked_hand_keeps_lock_on_marked_hand() -> None:
    tracker = HandLockTracker(initial_epoch=1, acquire_hold_s=0.400)
    sink = InertPracticeEventSink()
    marked = _hand_at(200.0, 220.0)
    marker = _marker_at(200.0, 250.0)
    seq, t = _acquire_ready(tracker, marked, marker, epoch=1, start_seq=1, start_t=1.0)

    # Wave unmarked distractor along far right positions.
    for dx in (480.0, 520.0, 440.0, 390.0, 560.0):
        distractor = _hand_at(dx, 220.0)
        assoc = select_control_hand(
            [distractor, marked],
            [marker],
            FW,
            FH,
            previous_wrist_px=tracker.last_wrist_px,
        )
        snap = tracker.update(assoc, epoch=1, sequence=seq, timestamp_s=t, frame_width=FW, frame_height=FH)
        assert assoc.status is AssociationStatus.MATCHED
        assert snap.state is SessionState.READY
        assert snap.selected_hand is marked
        seq += 1
        t += 0.05

    assert sink.event_count() == 0


def test_cross_hands_and_remove_marked_hand_causes_zero_unwanted_actions() -> None:
    tracker = HandLockTracker(initial_epoch=1, acquire_hold_s=0.400)
    sink = InertPracticeEventSink()
    marked = _hand_at(200.0, 220.0)
    marker = _marker_at(200.0, 250.0)
    seq, t = _acquire_ready(tracker, marked, marker, epoch=1, start_seq=1, start_t=1.0)

    # Hands cross directly over the marker -> ambiguous -> LOST.
    crossing_bystander = _hand_at(205.0, 220.0)
    cross_assoc = select_control_hand(
        [marked, crossing_bystander],
        [marker],
        FW,
        FH,
        previous_wrist_px=tracker.last_wrist_px,
    )
    snap_cross = tracker.update(cross_assoc, 1, seq, t, FW, FH)
    assert cross_assoc.status is AssociationStatus.AMBIGUOUS
    assert snap_cross.state is SessionState.LOST
    assert snap_cross.selected_hand is None
    assert (
        sink.maybe_emit(
            epoch=1,
            sequence=seq,
            allow_action=cross_assoc.allow_action,
            lock_state_value=snap_cross.state.value,
            has_selected_hand=snap_cross.selected_hand is not None,
            lock_epoch=snap_cross.epoch,
            reason=cross_assoc.reason,
            marker_id=snap_cross.marker_id,
        )
        is False
    )

    # Remove marked hand; keep unmarked hand visible for 10 frames.
    for step in range(1, 11):
        seq += 1
        t += 0.05
        lone_assoc = select_control_hand([crossing_bystander], [], FW, FH, sleeve_scores=[1.0])
        snap = tracker.update(lone_assoc, 1, seq, t, FW, FH)
        assert snap.selected_hand is None
        emitted = sink.maybe_emit(
            epoch=1,
            sequence=seq,
            allow_action=lone_assoc.allow_action,
            lock_state_value=snap.state.value,
            has_selected_hand=snap.selected_hand is not None,
            lock_epoch=snap.epoch,
            reason=lone_assoc.reason,
            marker_id=snap.marker_id,
        )
        assert emitted is False

    assert sink.event_count() == 0

    # Return marked hand (closed pinch pose represented by same valid wrist + marker).
    seq += 1
    t += 0.05
    re_assoc = select_control_hand([marked], [marker], FW, FH)
    snap_s1 = tracker.update(re_assoc, 1, seq, t, FW, FH)
    assert snap_s1.state is SessionState.SEARCHING
    seq += 1
    t += 0.45
    snap_s2 = tracker.update(re_assoc, 1, seq, t, FW, FH)
    assert snap_s2.state is SessionState.READY
    assert snap_s2.selected_hand is marked


def test_ten_distraction_trials_zero_unwanted_actions_and_reacquire_ready() -> None:
    unwanted_actions = 0
    reacquired_ready = 0

    for trial in range(1, 11):
        tracker = HandLockTracker(initial_epoch=trial, acquire_hold_s=0.400)
        sink = InertPracticeEventSink()
        marked = _hand_at(200.0, 220.0)
        marker = _marker_at(200.0, 250.0)
        seq, t = _acquire_ready(tracker, marked, marker, epoch=trial, start_seq=1, start_t=1.0)

        # Simulate distraction (either hidden tag or close crossing bystander).
        if trial % 2 == 0:
            distract_assoc = select_control_hand([_hand_at(202.0, 220.0)], [], FW, FH, sleeve_scores=[1.0])
        else:
            distract_assoc = select_control_hand([marked, _hand_at(204.0, 220.0)], [marker], FW, FH)

        snap_lost = tracker.update(distract_assoc, trial, seq, t, FW, FH)
        if sink.maybe_emit(
            epoch=trial,
            sequence=seq,
            allow_action=distract_assoc.allow_action,
            lock_state_value=snap_lost.state.value,
            has_selected_hand=snap_lost.selected_hand is not None,
            lock_epoch=snap_lost.epoch,
            reason=distract_assoc.reason,
            marker_id=snap_lost.marker_id,
        ):
            unwanted_actions += 1

        # Reacquire marked hand cleanly after interruption.
        re_assoc = select_control_hand([marked], [marker], FW, FH)
        s1 = tracker.update(re_assoc, trial, seq + 1, t + 0.05, FW, FH)
        assert s1.state is SessionState.SEARCHING
        s2 = tracker.update(re_assoc, trial, seq + 2, t + 0.50, FW, FH)
        if s2.state is SessionState.READY:
            reacquired_ready += 1

    assert unwanted_actions == 0
    assert reacquired_ready == 10
