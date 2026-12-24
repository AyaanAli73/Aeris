"""Deterministic tests for AERIS Phase 5 Part 5.2: wrist-to-marker scoring."""

from __future__ import annotations

import pytest

from aeris.control.hand_lock import (
    DEFAULT_MAX_WRIST_SCORE,
    score_hands_against_marker,
    score_wrist_to_marker,
)
from aeris.vision.types import (
    LANDMARKS_PER_HAND,
    HandObservation,
    LandmarkPoint,
    MarkerCorner,
    MarkerObservation,
)


def _make_hand_px(
    wrist_xy: tuple[float, float],
    index_mcp_xy: tuple[float, float],
    pinky_mcp_xy: tuple[float, float],
    fw: float,
    fh: float,
) -> HandObservation:
    pts = [LandmarkPoint(0.5, 0.5, 0.0) for _ in range(LANDMARKS_PER_HAND)]
    pts[0] = LandmarkPoint(wrist_xy[0] / fw, wrist_xy[1] / fh, 0.0)
    pts[5] = LandmarkPoint(index_mcp_xy[0] / fw, index_mcp_xy[1] / fh, 0.0)
    pts[17] = LandmarkPoint(pinky_mcp_xy[0] / fw, pinky_mcp_xy[1] / fh, 0.0)
    return HandObservation(landmarks=tuple(pts))


def _make_marker(cx: float, cy: float, marker_id: int = 7) -> MarkerObservation:
    corners = (
        MarkerCorner(cx - 20, cy - 20),
        MarkerCorner(cx + 20, cy - 20),
        MarkerCorner(cx + 20, cy + 20),
        MarkerCorner(cx - 20, cy + 20),
    )
    return MarkerObservation(
        marker_id=marker_id,
        corners=corners,
        center_x=cx,
        center_y=cy,
        area_px=1600.0,
        perimeter_px=160.0,
        aspect_ratio=1.0,
    )


def test_exact_scores_30_over_100_and_96_over_80() -> None:
    fw, fh = 640.0, 480.0
    hand_a = _make_hand_px((200.0, 200.0), (150.0, 100.0), (250.0, 100.0), fw, fh)  # palm = 100
    marker_a = _make_marker(200.0, 230.0)  # gap = 30
    res_a = score_wrist_to_marker(hand_a, marker_a, fw, fh)
    assert res_a.accepted is True
    assert res_a.distance_px == pytest.approx(30.0)
    assert res_a.palm_width_px == pytest.approx(100.0)
    assert res_a.score == pytest.approx(0.30)
    assert res_a.reason == "ok"

    hand_b = _make_hand_px((200.0, 200.0), (160.0, 100.0), (240.0, 100.0), fw, fh)  # palm = 80
    marker_b = _make_marker(200.0, 296.0)  # gap = 96
    res_b = score_wrist_to_marker(hand_b, marker_b, fw, fh)
    assert res_b.accepted is False
    assert res_b.distance_px == pytest.approx(96.0)
    assert res_b.palm_width_px == pytest.approx(80.0)
    assert res_b.score == pytest.approx(1.20)
    assert res_b.reason == "score_above_threshold"


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0])
def test_proportional_scaling_invariance(scale: float) -> None:
    fw, fh = 640.0 * scale, 480.0 * scale
    hand = _make_hand_px(
        (200.0 * scale, 200.0 * scale),
        (150.0 * scale, 100.0 * scale),
        (250.0 * scale, 100.0 * scale),
        fw,
        fh,
    )
    marker = _make_marker(200.0 * scale, 230.0 * scale)
    res = score_wrist_to_marker(hand, marker, fw, fh)
    assert res.accepted is True
    assert res.score == pytest.approx(0.30)


def test_zero_tiny_width_nan_out_of_frame_and_missing() -> None:
    fw, fh = 640.0, 480.0
    marker = _make_marker(200.0, 230.0)

    # Zero palm width
    zero_hand = _make_hand_px((200.0, 200.0), (200.0, 100.0), (200.0, 100.0), fw, fh)
    res_zero = score_wrist_to_marker(zero_hand, marker, fw, fh)
    assert res_zero.accepted is False
    assert res_zero.reason == "palm_width_too_small"

    # Tiny palm width (10 px < 18 px)
    tiny_hand = _make_hand_px((200.0, 200.0), (195.0, 100.0), (205.0, 100.0), fw, fh)
    res_tiny = score_wrist_to_marker(tiny_hand, marker, fw, fh)
    assert res_tiny.accepted is False
    assert res_tiny.reason == "palm_width_too_small"

    # NaN coordinate
    nan_pts = list(zero_hand.landmarks)
    nan_pts[0] = LandmarkPoint(float("nan"), 0.5, 0.0)
    nan_hand = HandObservation(landmarks=tuple(nan_pts))
    res_nan = score_wrist_to_marker(nan_hand, marker, fw, fh)
    assert res_nan.accepted is False
    assert res_nan.reason == "non_finite_point"

    # Out of frame marker
    oob_marker = _make_marker(-10.0, 230.0)
    valid_hand = _make_hand_px((200.0, 200.0), (150.0, 100.0), (250.0, 100.0), fw, fh)
    assert score_wrist_to_marker(valid_hand, oob_marker, fw, fh).reason == "out_of_frame"

    # Missing tag / missing hand
    assert score_wrist_to_marker(valid_hand, None, fw, fh).reason == "missing_marker"
    assert score_wrist_to_marker(None, marker, fw, fh).reason == "missing_hand"


def test_borderline_and_list_order_independence() -> None:
    fw, fh = 640.0, 480.0
    marker = _make_marker(200.0, 230.0)
    good_hand = _make_hand_px((200.0, 200.0), (150.0, 100.0), (250.0, 100.0), fw, fh)
    wrong_hand = _make_hand_px((500.0, 200.0), (450.0, 100.0), (550.0, 100.0), fw, fh)

    # Borderline exact equality accepted.
    border_marker = _make_marker(200.0, 200.0 + 100.0 * DEFAULT_MAX_WRIST_SCORE)
    assert score_wrist_to_marker(good_hand, border_marker, fw, fh).accepted is True

    # Order independence.
    s1 = score_hands_against_marker([good_hand, wrong_hand], marker, fw, fh)
    s2 = score_hands_against_marker([wrong_hand, good_hand], marker, fw, fh)
    assert s1[0].score == pytest.approx(s2[1].score)
    assert s1[1].score == pytest.approx(s2[0].score)
    assert s1[0].accepted is True and s1[1].accepted is False
