"""Deterministic tests for AERIS Phase 8 Part 8.2: left & right click cycles."""

from __future__ import annotations

import math

import pytest

from aeris.control.gestures import ClickButton, ClickCycleDetector
from aeris.control.session import SessionMode
from aeris.outputs.practice import PracticeClickDispatcher
from aeris.vision.types import HandObservation, LandmarkPoint

FRAME_W = 1000.0
FRAME_H = 1000.0


def _make_dual_pinch_hand(
    *,
    index_tip: tuple[float, float] = (0.40, 0.25),
    left_ratio: float = 0.50,
    right_ratio: float = 0.50,
) -> HandObservation:
    """Build a synthetic 21-landmark hand with exact thumb-index & thumb-middle ratios."""
    pts: list[LandmarkPoint] = [LandmarkPoint(0.50, 0.80, 0.0) for _ in range(21)]
    pts[0] = LandmarkPoint(0.50, 0.80, 0.0)
    pts[5] = LandmarkPoint(0.40, 0.50, 0.0)
    pts[17] = LandmarkPoint(0.60, 0.50, 0.0)  # palm width = 0.20 (200 px)
    palm_w = 0.20

    # Place thumb tip at fixed anchor (ix - left_dx, iy).
    ix, iy = index_tip
    thumb_x = ix - left_ratio * palm_w
    thumb_y = iy
    pts[4] = LandmarkPoint(thumb_x, thumb_y, 0.0)
    pts[8] = LandmarkPoint(ix, iy, 0.0)
    # Place middle tip horizontally to the right of thumb at exact right_ratio * palm_w.
    pts[12] = LandmarkPoint(thumb_x + right_ratio * palm_w, thumb_y, 0.0)

    # Reasonable non-degenerate joints.
    pts[1] = LandmarkPoint(0.42, 0.72, 0.0)
    pts[2] = LandmarkPoint(0.37, 0.62, 0.0)
    pts[3] = LandmarkPoint(thumb_x, thumb_y + 0.08, 0.0)
    pts[6] = LandmarkPoint(ix, iy + 0.14, 0.0)
    pts[7] = LandmarkPoint(ix, iy + 0.07, 0.0)
    pts[9] = LandmarkPoint(0.47, 0.49, 0.0)
    pts[10] = LandmarkPoint(0.47, 0.37, 0.0)
    pts[11] = LandmarkPoint(pts[12].x, pts[12].y + 0.07, 0.0)
    pts[13] = LandmarkPoint(0.54, 0.50, 0.0)
    pts[14] = LandmarkPoint(0.54, 0.42, 0.0)
    pts[15] = LandmarkPoint(0.54, 0.48, 0.0)
    pts[16] = LandmarkPoint(0.54, 0.54, 0.0)
    pts[18] = LandmarkPoint(0.60, 0.42, 0.0)
    pts[19] = LandmarkPoint(0.60, 0.48, 0.0)
    pts[20] = LandmarkPoint(0.60, 0.54, 0.0)

    return HandObservation(landmarks=tuple(pts))


def test_short_left_and_right_click_cycles_exact_identity_and_counts() -> None:
    det = ClickCycleDetector()
    disp = PracticeClickDispatcher()

    # Open idle.
    det.update(_make_dual_pinch_hand(left_ratio=0.50, right_ratio=0.50), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=1, timestamp_s=1.00)

    # Short left pinch at (0.40, 0.25) -> release after 0.18 s with slight drift (0.01).
    s_l = det.update(_make_dual_pinch_hand(index_tip=(0.40, 0.25), left_ratio=0.16, right_ratio=0.55), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=2, timestamp_s=1.10)
    assert s_l.active_button is ClickButton.LEFT
    assert s_l.proposal is None

    r_l = det.update(_make_dual_pinch_hand(index_tip=(0.41, 0.25), left_ratio=0.45, right_ratio=0.55), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=3, timestamp_s=1.28)
    assert r_l.proposal is not None
    assert r_l.proposal.button is ClickButton.LEFT
    assert (r_l.proposal.target_x, r_l.proposal.target_y) == pytest.approx((0.40, 0.25))
    assert r_l.proposal.origin_epoch == 1
    assert r_l.proposal.is_double_click_second is False

    ok, reason = disp.dispatch(r_l.proposal, session_state_value="Active", session_epoch=1, session_mode_value="practice", target_id="center")
    assert ok is True and reason == "dispatched"

    # Duplicate release dispatch rejected cleanly.
    dup_ok, dup_reason = disp.dispatch(r_l.proposal, session_state_value="Active", session_epoch=1, session_mode_value="practice", target_id="center")
    assert dup_ok is False and dup_reason == "duplicate_event_id"

    # Short right thumb-middle pinch -> release after 0.15 s.
    s_r = det.update(_make_dual_pinch_hand(index_tip=(0.70, 0.30), left_ratio=0.55, right_ratio=0.15), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=4, timestamp_s=2.00)
    assert s_r.active_button is ClickButton.RIGHT
    r_r = det.update(_make_dual_pinch_hand(index_tip=(0.70, 0.30), left_ratio=0.55, right_ratio=0.45), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=5, timestamp_s=2.15)
    assert r_r.proposal is not None
    assert r_r.proposal.button is ClickButton.RIGHT
    assert disp.dispatch(r_r.proposal, session_state_value="Active", session_epoch=1, session_mode_value="practice", target_id="top_right")[0] is True

    assert disp.left_count == 1
    assert disp.right_count == 1
    assert disp.double_click_count == 0
    assert disp.rejected_count == 1


def test_both_closed_cancels_ambiguous_competing_pinches() -> None:
    det = ClickCycleDetector()
    # Both close simultaneously -> cancelled, zero proposals.
    r1 = det.update(_make_dual_pinch_hand(left_ratio=0.15, right_ratio=0.15), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=1, timestamp_s=1.00)
    assert r1.cancelled is True
    assert r1.reason == "ambiguous_competing_pinch"
    assert r1.proposal is None

    # Releasing one while the other stays closed still emits nothing.
    r2 = det.update(_make_dual_pinch_hand(left_ratio=0.50, right_ratio=0.15), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=2, timestamp_s=1.10)
    assert r2.proposal is None
    assert r2.reason == "awaiting_both_open"

    # Both open re-arms detector.
    r3 = det.update(_make_dual_pinch_hand(left_ratio=0.50, right_ratio=0.50), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=3, timestamp_s=1.20)
    assert r3.reason == "armed_open"

    # Left enters, then right closes mid-press -> cancelled immediately.
    det.update(_make_dual_pinch_hand(left_ratio=0.15, right_ratio=0.50), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=4, timestamp_s=1.30)
    r4 = det.update(_make_dual_pinch_hand(left_ratio=0.15, right_ratio=0.15), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=5, timestamp_s=1.35)
    assert r4.cancelled is True
    assert r4.reason == "ambiguous_competing_pinch"
    assert r4.proposal is None


def test_drift_too_far_and_long_pinch_cancel_click_on_release() -> None:
    det = ClickCycleDetector(max_click_duration_s=0.450, max_click_drift=0.04)

    # Case 1: hand moves too far (0.10 > 0.04) during press.
    det.update(_make_dual_pinch_hand(index_tip=(0.40, 0.25), left_ratio=0.15, right_ratio=0.55), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=1, timestamp_s=1.00)
    moved = det.update(_make_dual_pinch_hand(index_tip=(0.50, 0.25), left_ratio=0.15, right_ratio=0.55), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=2, timestamp_s=1.10)
    assert moved.cancelled is True
    assert moved.reason == "drift_exceeded_tolerance"
    rel_moved = det.update(_make_dual_pinch_hand(index_tip=(0.50, 0.25), left_ratio=0.50, right_ratio=0.55), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=3, timestamp_s=1.15)
    assert rel_moved.proposal is None
    assert rel_moved.reason == "drift_exceeded_tolerance"

    # Case 2: long pinch held >= 0.450 s (drag threshold) emits zero click on release.
    det.update(_make_dual_pinch_hand(index_tip=(0.40, 0.25), left_ratio=0.15, right_ratio=0.55), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=4, timestamp_s=2.00)
    det.update(_make_dual_pinch_hand(index_tip=(0.40, 0.25), left_ratio=0.15, right_ratio=0.55), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=5, timestamp_s=2.50)
    rel_long = det.update(_make_dual_pinch_hand(index_tip=(0.40, 0.25), left_ratio=0.50, right_ratio=0.55), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=6, timestamp_s=2.55)
    assert rel_long.proposal is None
    assert rel_long.reason == "exceeded_drag_threshold"


def test_release_after_loss_mode_switch_and_keyboard_canvas_modes() -> None:
    det = ClickCycleDetector()
    # Start left pinch, lose tracking, then release -> zero click.
    det.update(_make_dual_pinch_hand(left_ratio=0.15, right_ratio=0.55), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=1, timestamp_s=1.00)
    lost = det.update(_make_dual_pinch_hand(left_ratio=0.15, right_ratio=0.55), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=2, timestamp_s=1.05, lock_valid=False)
    assert lost.cancelled is True
    assert lost.proposal is None
    rel_after_loss = det.update(_make_dual_pinch_hand(left_ratio=0.50, right_ratio=0.55), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=3, timestamp_s=1.10)
    assert rel_after_loss.proposal is None

    # Keyboard and Draw modes consume pinches (zero mouse clicks).
    for mode in (SessionMode.KEYBOARD, SessionMode.DRAW):
        det.reset(new_epoch=2)
        det.update(_make_dual_pinch_hand(left_ratio=0.15, right_ratio=0.55), frame_width=FRAME_W, frame_height=FRAME_H, epoch=2, sequence=1, timestamp_s=2.00, mode=mode)
        rel = det.update(_make_dual_pinch_hand(left_ratio=0.50, right_ratio=0.55), frame_width=FRAME_W, frame_height=FRAME_H, epoch=2, sequence=2, timestamp_s=2.12, mode=mode)
        assert rel.proposal is None
        assert rel.reason == "mode_consumes_pinch"

    # Mode switch mid-press from PRACTICE -> KEYBOARD cancels the press.
    det.reset(new_epoch=3)
    det.update(_make_dual_pinch_hand(left_ratio=0.15, right_ratio=0.55), frame_width=FRAME_W, frame_height=FRAME_H, epoch=3, sequence=1, timestamp_s=3.00, mode=SessionMode.PRACTICE)
    switched = det.update(_make_dual_pinch_hand(left_ratio=0.50, right_ratio=0.55), frame_width=FRAME_W, frame_height=FRAME_H, epoch=3, sequence=2, timestamp_s=3.10, mode=SessionMode.KEYBOARD)
    assert switched.proposal is None
    assert switched.cancelled is True


def test_double_click_only_via_two_deliberate_completed_left_cycles() -> None:
    det = ClickCycleDetector(double_click_window_s=0.450)
    disp = PracticeClickDispatcher()

    # Cycle 1
    det.update(_make_dual_pinch_hand(index_tip=(0.40, 0.25), left_ratio=0.15, right_ratio=0.55), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=1, timestamp_s=1.00)
    c1 = det.update(_make_dual_pinch_hand(index_tip=(0.40, 0.25), left_ratio=0.50, right_ratio=0.55), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=2, timestamp_s=1.12)
    assert c1.proposal is not None and c1.proposal.is_double_click_second is False
    disp.dispatch(c1.proposal, session_state_value="Active", session_epoch=1, session_mode_value="practice", target_id="center")

    # Cycle 2 within 0.450 s at same target -> second click marked double-click second.
    det.update(_make_dual_pinch_hand(index_tip=(0.41, 0.25), left_ratio=0.15, right_ratio=0.55), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=3, timestamp_s=1.30)
    c2 = det.update(_make_dual_pinch_hand(index_tip=(0.41, 0.25), left_ratio=0.50, right_ratio=0.55), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=4, timestamp_s=1.42)
    assert c2.proposal is not None and c2.proposal.is_double_click_second is True
    assert math.isclose(c2.proposal.released_at_s - c1.proposal.released_at_s, 0.30)
    disp.dispatch(c2.proposal, session_state_value="Active", session_epoch=1, session_mode_value="practice", target_id="center")

    # Stale epoch or non-practice mode rejected by dispatcher.
    ok_mode, reason_mode = disp.dispatch(c2.proposal, session_state_value="Active", session_epoch=1, session_mode_value="keyboard", target_id="center")
    assert ok_mode is False and "mode_not_practice" in reason_mode

    assert disp.left_count == 2
    assert disp.double_click_count == 1
    assert disp.right_count == 0
