"""Deterministic tests for Phase 13 Part 13.4: two-hand ID 07/23 zoom."""

from __future__ import annotations

import math
import sys

from aeris.control.session import SessionMode, SessionState
from aeris.control.two_hands import TwoHandZoomController, compute_zoom_multiplier
from aeris.vision.types import HandObservation, LandmarkPoint, MarkerCorner, MarkerObservation

FRAME_W = 1000.0
FRAME_H = 1000.0


def _make_hand_at(wx: float, wy: float) -> HandObservation:
    """Create a valid 21-landmark hand centered on normalized wrist (wx, wy)."""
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


def _make_marker(marker_id: int, cx_px: float, cy_px: float) -> MarkerObservation:
    half = 12.0
    corners = (
        MarkerCorner(cx_px - half, cy_px - half),
        MarkerCorner(cx_px + half, cy_px - half),
        MarkerCorner(cx_px + half, cy_px + half),
        MarkerCorner(cx_px - half, cy_px + half),
    )
    return MarkerObservation(marker_id, corners, cx_px, cy_px, 576.0, 96.0, 1.0)


def test_200_to_260_px_produces_1_30_and_clamps() -> None:
    had_cv2 = "cv2" in sys.modules
    mult, r = compute_zoom_multiplier(260.0, 200.0)
    assert r == "ok" and mult is not None and math.isclose(mult, 1.30, abs_tol=1e-9)

    ctrl = TwoHandZoomController(initial_zoom=1.0, min_zoom=0.4, max_zoom=3.0)
    # Baseline: ID 07 at x=400 px, ID 23 at x=600 px -> distance = 200 px.
    r0 = ctrl.step(
        [_make_hand_at(0.40, 0.50), _make_hand_at(0.60, 0.50)],
        [_make_marker(7, 400.0, 500.0), _make_marker(23, 600.0, 500.0)],
        FRAME_W,
        FRAME_H,
        two_hand_mode_enabled=True,
        zoom_active=True,
        epoch=1,
        sequence=1,
        timestamp_s=1.0,
        session_state=SessionState.ACTIVE,
        mode=SessionMode.VIEWER_3D,
    )
    assert r0.active and not r0.emitted and r0.owns_routing
    assert r0.baseline_distance_px is not None and math.isclose(r0.baseline_distance_px, 200.0, abs_tol=1e-6)

    # Spread to 260 px (370 and 630) -> exact 1.30 multiplier & zoom 1.30.
    r1 = ctrl.step(
        [_make_hand_at(0.37, 0.50), _make_hand_at(0.63, 0.50)],
        [_make_marker(7, 370.0, 500.0), _make_marker(23, 630.0, 500.0)],
        FRAME_W,
        FRAME_H,
        two_hand_mode_enabled=True,
        zoom_active=True,
        epoch=1,
        sequence=2,
        timestamp_s=1.1,
        session_state=SessionState.ACTIVE,
        mode=SessionMode.VIEWER_3D,
    )
    assert r1.emitted and r1.multiplier is not None
    assert math.isclose(r1.multiplier, 1.30, abs_tol=1e-6)
    assert math.isclose(r1.zoom, 1.30, abs_tol=1e-6)

    # Spread wide -> clamped to max_zoom (3.0); pinch close -> clamped to min_zoom (0.4).
    r_max = ctrl.step(
        [_make_hand_at(0.05, 0.50), _make_hand_at(0.95, 0.50)],
        [_make_marker(7, 50.0, 500.0), _make_marker(23, 950.0, 500.0)],
        FRAME_W,
        FRAME_H,
        two_hand_mode_enabled=True,
        zoom_active=True,
        epoch=1,
        sequence=3,
        timestamp_s=1.2,
        session_state=SessionState.ACTIVE,
        mode=SessionMode.VIEWER_3D,
    )
    assert r_max.zoom == 3.0
    r_min = ctrl.step(
        [_make_hand_at(0.49, 0.50), _make_hand_at(0.51, 0.50)],
        [_make_marker(7, 490.0, 500.0), _make_marker(23, 510.0, 500.0)],
        FRAME_W,
        FRAME_H,
        two_hand_mode_enabled=True,
        zoom_active=True,
        epoch=1,
        sequence=4,
        timestamp_s=1.3,
        session_state=SessionState.ACTIVE,
        mode=SessionMode.VIEWER_3D,
    )
    assert r_min.zoom == 0.4
    assert ("cv2" in sys.modules) == had_cv2


def test_zero_distance_unmarked_hand_same_wrist_swap_and_stale_rejected() -> None:
    assert compute_zoom_multiplier(100.0, 0.0) == (None, "baseline_too_small")

    ctrl = TwoHandZoomController(initial_zoom=1.0)
    # 1. Zero / tiny baseline rejected (ambiguous overlap or below min_baseline_px).
    r_zero = ctrl.step(
        [_make_hand_at(0.50, 0.50), _make_hand_at(0.505, 0.50)],
        [_make_marker(7, 500.0, 500.0), _make_marker(23, 505.0, 500.0)],
        FRAME_W,
        FRAME_H,
        two_hand_mode_enabled=True,
        zoom_active=True,
        epoch=1,
        sequence=1,
        timestamp_s=1.0,
        session_state=SessionState.ACTIVE,
        mode=SessionMode.VIEWER_3D,
    )
    assert not r_zero.active and r_zero.reason in ("baseline_too_small", "insufficient_margin") and r_zero.zoom == 1.0

    # Clear unambiguous baseline below configured min_baseline_px triggers baseline_too_small.
    strict_ctrl = TwoHandZoomController(initial_zoom=1.0, min_baseline_px=150.0)
    r_small = strict_ctrl.step(
        [_make_hand_at(0.45, 0.50), _make_hand_at(0.55, 0.50)],
        [_make_marker(7, 450.0, 500.0), _make_marker(23, 550.0, 500.0)],
        FRAME_W,
        FRAME_H,
        two_hand_mode_enabled=True,
        zoom_active=True,
        epoch=1,
        sequence=1,
        timestamp_s=1.0,
        session_state=SessionState.ACTIVE,
        mode=SessionMode.VIEWER_3D,
    )
    assert not r_small.active and r_small.reason == "baseline_too_small" and r_small.zoom == 1.0

    # 2. Unmarked second hand (missing ID 23) produces NO scale change.
    r_unmarked = ctrl.step(
        [_make_hand_at(0.30, 0.50), _make_hand_at(0.70, 0.50)],
        [_make_marker(7, 300.0, 500.0)],
        FRAME_W,
        FRAME_H,
        two_hand_mode_enabled=True,
        zoom_active=True,
        epoch=1,
        sequence=2,
        timestamp_s=1.1,
        session_state=SessionState.ACTIVE,
        mode=SessionMode.VIEWER_3D,
    )
    assert not r_unmarked.emitted and r_unmarked.reason == "marker_id_23_missing"
    assert r_unmarked.owns_routing is True and r_unmarked.zoom == 1.0

    # 3. Same wrist matching both markers 07 and 23 rejected.
    r_same = ctrl.step(
        [_make_hand_at(0.50, 0.50)],
        [_make_marker(7, 500.0, 500.0), _make_marker(23, 510.0, 500.0)],
        FRAME_W,
        FRAME_H,
        two_hand_mode_enabled=True,
        zoom_active=True,
        epoch=1,
        sequence=3,
        timestamp_s=1.2,
        session_state=SessionState.ACTIVE,
        mode=SessionMode.VIEWER_3D,
    )
    assert not r_same.active and r_same.reason == "same_wrist_for_both_markers"

    # 4. Establish valid baseline at (300, 700), then reject stale/reordered frame & ID swap.
    ctrl.step(
        [_make_hand_at(0.30, 0.50), _make_hand_at(0.70, 0.50)],
        [_make_marker(7, 300.0, 500.0), _make_marker(23, 700.0, 500.0)],
        FRAME_W,
        FRAME_H,
        two_hand_mode_enabled=True,
        zoom_active=True,
        epoch=1,
        sequence=4,
        timestamp_s=1.3,
        session_state=SessionState.ACTIVE,
        mode=SessionMode.VIEWER_3D,
    )
    r_stale = ctrl.step(
        [_make_hand_at(0.20, 0.50), _make_hand_at(0.80, 0.50)],
        [_make_marker(7, 200.0, 500.0), _make_marker(23, 800.0, 500.0)],
        FRAME_W,
        FRAME_H,
        two_hand_mode_enabled=True,
        zoom_active=True,
        epoch=1,
        sequence=4,  # duplicate sequence
        timestamp_s=1.4,
        session_state=SessionState.ACTIVE,
        mode=SessionMode.VIEWER_3D,
    )
    assert not r_stale.emitted and r_stale.reason == "stale_or_reordered_frame"

    # Sudden swap of ID 07 and ID 23 positions rejected.
    r_swap = ctrl.step(
        [_make_hand_at(0.70, 0.50), _make_hand_at(0.30, 0.50)],
        [_make_marker(7, 700.0, 500.0), _make_marker(23, 300.0, 500.0)],
        FRAME_W,
        FRAME_H,
        two_hand_mode_enabled=True,
        zoom_active=True,
        epoch=1,
        sequence=5,
        timestamp_s=1.5,
        session_state=SessionState.ACTIVE,
        mode=SessionMode.VIEWER_3D,
    )
    assert not r_swap.active and not r_swap.emitted and r_swap.reason == "marker_id_swap_detected"
