"""Tests for AERIS Phase 4 Part 4.3: ArUco DICT_4X4_50 ID and corner detection.

Lazy-imports cv2 inside test functions so collection keeps cv2 out of sys.modules.
"""

from __future__ import annotations

import numpy as np
import pytest

from aeris.vision.coordinates import CoordinateTransform
from aeris.vision.markers import (
    MarkerDetector,
    is_valid_marker_quad,
    marker_to_display_geometry,
)
from aeris.vision.types import MarkerCorner


def _make_bordered_marker(marker_id: int, size_px: int = 120, pad_px: int = 24) -> np.ndarray:
    import cv2  # noqa: PLC0415

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, "generateImageMarker"):
        square = cv2.aruco.generateImageMarker(dictionary, marker_id, size_px)
    else:
        square = cv2.aruco.drawMarker(dictionary, marker_id, size_px)
    card = np.full((size_px + 2 * pad_px, size_px + 2 * pad_px), 255, dtype=np.uint8)
    card[pad_px : pad_px + size_px, pad_px : pad_px + size_px] = square
    return card


def _place_on_canvas(
    canvas: np.ndarray,
    card: np.ndarray,
    top_left_x: int,
    top_left_y: int,
) -> tuple[float, float]:
    h, w = card.shape
    canvas[top_left_y : top_left_y + h, top_left_x : top_left_x + w] = card
    return top_left_x + w / 2.0, top_left_y + h / 2.0


def test_detect_ids_7_and_23_and_centroids() -> None:
    canvas = np.full((480, 640), 255, dtype=np.uint8)
    exp7 = _place_on_canvas(canvas, _make_bordered_marker(7), 60, 120)
    exp23 = _place_on_canvas(canvas, _make_bordered_marker(23), 380, 180)

    detector = MarkerDetector()
    res = detector.detect(canvas, epoch=2, sequence=9, timestamp_s=1.25)
    assert (res.epoch, res.sequence, res.width, res.height) == (2, 9, 640, 480)
    assert res.unexpected_ids == ()
    assert res.duplicate_ids == ()
    by_id = {m.marker_id: m for m in res.markers}
    assert set(by_id.keys()) == {7, 23}
    assert by_id[7].center_x == pytest.approx(exp7[0], abs=2.0)
    assert by_id[7].center_y == pytest.approx(exp7[1], abs=2.0)
    assert by_id[23].center_x == pytest.approx(exp23[0], abs=2.0)
    assert by_id[23].center_y == pytest.approx(exp23[1], abs=2.0)

    # Display transform alignment (no double mirror).
    tf_mir = CoordinateTransform.from_dimensions(640, 480, 640, 480, mirrored=True)
    disp_corners, disp_centre = marker_to_display_geometry(by_id[7], tf_mir)
    assert len(disp_corners) == 4
    assert disp_centre[0] == pytest.approx(640.0 - by_id[7].center_x)
    assert disp_centre[1] == pytest.approx(by_id[7].center_y)


def test_rotated_marker_detected() -> None:
    import cv2  # noqa: PLC0415

    canvas = np.full((480, 640), 255, dtype=np.uint8)
    card = _make_bordered_marker(7, size_px=120, pad_px=30)
    h, w = card.shape
    rot_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 25.0, 1.0)
    rotated = cv2.warpAffine(card, rot_mat, (w, h), borderValue=255)
    exp = _place_on_canvas(canvas, rotated, 200, 140)

    res = MarkerDetector().detect(canvas)
    assert len(res.markers) == 1
    assert res.markers[0].marker_id == 7
    assert res.markers[0].center_x == pytest.approx(exp[0], abs=3.0)
    assert res.markers[0].center_y == pytest.approx(exp[1], abs=3.0)


def test_duplicate_id_7_retained_as_ambiguity() -> None:
    canvas = np.full((480, 640), 255, dtype=np.uint8)
    _place_on_canvas(canvas, _make_bordered_marker(7), 40, 120)
    _place_on_canvas(canvas, _make_bordered_marker(7), 360, 120)

    res = MarkerDetector().detect(canvas)
    assert len(res.markers) == 2
    assert all(m.marker_id == 7 for m in res.markers)
    assert res.duplicate_ids == (7,)


def test_unexpected_id_rejected_and_blank_frame_empty() -> None:
    canvas = np.full((480, 640), 255, dtype=np.uint8)
    _place_on_canvas(canvas, _make_bordered_marker(12), 200, 140)
    res = MarkerDetector().detect(canvas)
    assert res.markers == ()
    assert res.unexpected_ids == (12,)

    blank = np.full((480, 640), 255, dtype=np.uint8)
    blank_res = MarkerDetector().detect(blank)
    assert blank_res.markers == ()
    assert blank_res.unexpected_ids == ()
    assert blank_res.duplicate_ids == ()


def test_invalid_quad_candidates_rejected() -> None:
    # Non-finite
    nan_q = (
        MarkerCorner(float("nan"), 10.0),
        MarkerCorner(50.0, 10.0),
        MarkerCorner(50.0, 50.0),
        MarkerCorner(10.0, 50.0),
    )
    assert is_valid_marker_quad(nan_q, 640, 480) is False

    # Tiny
    tiny_q = (
        MarkerCorner(10.0, 10.0),
        MarkerCorner(12.0, 10.0),
        MarkerCorner(12.0, 12.0),
        MarkerCorner(10.0, 12.0),
    )
    assert is_valid_marker_quad(tiny_q, 640, 480) is False

    # Out of bounds
    oob_q = (
        MarkerCorner(-5.0, 10.0),
        MarkerCorner(50.0, 10.0),
        MarkerCorner(50.0, 50.0),
        MarkerCorner(-5.0, 50.0),
    )
    assert is_valid_marker_quad(oob_q, 640, 480) is False
