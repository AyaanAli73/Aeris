"""Deterministic tests for AERIS Phase 5 Part 5.3: clear control-hand match."""

from __future__ import annotations

from aeris.control.hand_lock import (
    AssociationStatus,
    select_control_hand,
)
from aeris.vision.coordinates import AnalysisPixel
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


def test_reverse_candidate_order_selects_same_hand() -> None:
    marker = _marker_at(200.0, 230.0)
    intended = _hand_at(200.0, 200.0)  # dist=30, score=0.30
    bystander = _hand_at(285.0, 200.0)  # dist~90, score~0.90 (passes limit, clear margin)

    r1 = select_control_hand([intended, bystander], [marker], FW, FH)
    r2 = select_control_hand([bystander, intended], [marker], FW, FH)

    assert r1.status is AssociationStatus.MATCHED
    assert r2.status is AssociationStatus.MATCHED
    assert r1.selected_hand is intended
    assert r2.selected_hand is intended
    assert r1.allow_action is True
    assert r2.allow_action is True


def test_duplicate_id_07_suspends_selection() -> None:
    m1 = _marker_at(200.0, 230.0, marker_id=7)
    m2 = _marker_at(450.0, 230.0, marker_id=7)
    hand = _hand_at(200.0, 200.0)
    res = select_control_hand([hand], [m1, m2], FW, FH)
    assert res.status is AssociationStatus.DUPLICATE_MARKER
    assert res.selected_hand is None
    assert res.allow_action is False


def test_tie_and_insufficient_margin_are_ambiguous() -> None:
    marker = _marker_at(200.0, 230.0)
    # Exact tie (both 30 px away).
    h_left = _hand_at(170.0, 230.0)
    h_right = _hand_at(230.0, 230.0)
    tie_res = select_control_hand([h_left, h_right], [marker], FW, FH)
    assert tie_res.status is AssociationStatus.AMBIGUOUS
    assert tie_res.selected_hand is None
    assert tie_res.allow_action is False

    # Both pass max_wrist_score (1.15), but margin < 0.20 (0.40 vs 0.50).
    h_close = _hand_at(160.0, 230.0)   # score = 0.40
    h_second = _hand_at(250.0, 230.0)  # score = 0.50
    narrow_res = select_control_hand([h_close, h_second], [marker], FW, FH)
    assert narrow_res.status is AssociationStatus.AMBIGUOUS
    assert narrow_res.reason == "insufficient_margin"
    assert narrow_res.selected_hand is None
    assert narrow_res.allow_action is False


def test_coloured_distractor_and_missing_main_hand() -> None:
    distractor = _hand_at(500.0, 200.0)
    # No ID 07 even with high sleeve score -> NO_MARKER.
    res_no_tag = select_control_hand([distractor], [], FW, FH, sleeve_scores=[1.0])
    assert res_no_tag.status is AssociationStatus.NO_MARKER
    assert res_no_tag.allow_action is False

    # ID 07 present, but only far bystander visible -> NO_CANDIDATE.
    marker = _marker_at(150.0, 230.0)
    res_far = select_control_hand([distractor], [marker], FW, FH, sleeve_scores=[1.0])
    assert res_far.status is AssociationStatus.NO_CANDIDATE
    assert res_far.allow_action is False


def test_continuity_conflict_prevents_bystander_inheritance() -> None:
    marker = _marker_at(200.0, 230.0)
    new_wrist = _hand_at(200.0, 200.0)  # close to marker, but huge jump from prev lock
    res = select_control_hand(
        [new_wrist],
        [marker],
        FW,
        FH,
        previous_wrist_px=AnalysisPixel(500.0, 200.0),
    )
    assert res.status is AssociationStatus.AMBIGUOUS
    assert res.reason == "continuity_conflict"
    assert res.selected_hand is None
    assert res.allow_action is False
