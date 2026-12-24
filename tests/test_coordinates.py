"""Tests for AERIS Phase 3 Part 3.4: centralised coordinate transforms."""

from __future__ import annotations

import math

import pytest

from aeris.vision.coordinates import (
    ROUND_TRIP_TOLERANCE_PX,
    AnalysisPixel,
    CoordinateTransform,
    DisplayPoint,
    NormalizedPoint,
    compute_content_rect,
    pixel_distance,
)


@pytest.mark.parametrize(
    ("vw", "vh", "exp_ox", "exp_oy", "exp_w", "exp_h"),
    [
        # 640x480 inside wide 1280x480 -> pillarboxed horizontally.
        (1280, 480, 320.0, 0.0, 640.0, 480.0),
        # 640x480 inside tall 640x960 -> letterboxed vertically.
        (640, 960, 0.0, 240.0, 640.0, 480.0),
    ],
)
@pytest.mark.parametrize("mirrored", [False, True])
def test_640x480_wide_and_tall_centre_and_corners(
    vw: float,
    vh: float,
    exp_ox: float,
    exp_oy: float,
    exp_w: float,
    exp_h: float,
    mirrored: bool,
) -> None:
    tf = CoordinateTransform.from_dimensions(640, 480, vw, vh, mirrored=mirrored)
    assert tf.content_rect.offset_x == pytest.approx(exp_ox)
    assert tf.content_rect.offset_y == pytest.approx(exp_oy)
    assert tf.content_rect.width == pytest.approx(exp_w)
    assert tf.content_rect.height == pytest.approx(exp_h)

    # Centre stays invariant under horizontal mirroring.
    c_disp = tf.normalized_to_display(NormalizedPoint(0.5, 0.5))
    assert c_disp.x == pytest.approx(exp_ox + exp_w / 2.0)
    assert c_disp.y == pytest.approx(exp_oy + exp_h / 2.0)

    # Top-left corner flips horizontally only when mirrored=True.
    tl_disp = tf.normalized_to_display(NormalizedPoint(0.0, 0.0))
    tr_disp = tf.normalized_to_display(NormalizedPoint(1.0, 0.0))
    if mirrored:
        assert tl_disp.x == pytest.approx(exp_ox + exp_w)
        assert tr_disp.x == pytest.approx(exp_ox)
    else:
        assert tl_disp.x == pytest.approx(exp_ox)
        assert tr_disp.x == pytest.approx(exp_ox + exp_w)
    assert tl_disp.y == pytest.approx(exp_oy)
    assert tr_disp.y == pytest.approx(exp_oy)

    # Bottom-right corner.
    br_disp = tf.normalized_to_display(NormalizedPoint(1.0, 1.0))
    assert br_disp.x == pytest.approx(exp_ox if mirrored else exp_ox + exp_w)
    assert br_disp.y == pytest.approx(exp_oy + exp_h)


@pytest.mark.parametrize("mirrored", [False, True])
def test_round_trip_within_tolerance(mirrored: bool) -> None:
    tf = CoordinateTransform.from_dimensions(640, 480, 1000, 600, mirrored=mirrored)
    samples = [
        NormalizedPoint(0.0, 0.0),
        NormalizedPoint(0.2, 0.3),
        NormalizedPoint(0.5, 0.5),
        NormalizedPoint(0.75, 0.8),
        NormalizedPoint(1.0, 1.0),
    ]
    for norm in samples:
        px = tf.normalized_to_analysis(norm)
        disp = tf.analysis_to_display(px)
        px_back = tf.display_to_analysis(disp)
        norm_back = tf.display_to_normalized(disp)

        assert abs(px_back.x - px.x) <= ROUND_TRIP_TOLERANCE_PX
        assert abs(px_back.y - px.y) <= ROUND_TRIP_TOLERANCE_PX
        assert abs(norm_back.x - norm.x) <= ROUND_TRIP_TOLERANCE_PX
        assert abs(norm_back.y - norm.y) <= ROUND_TRIP_TOLERANCE_PX


def test_asymmetric_marker_and_fingertip_no_double_mirror() -> None:
    marker_px = AnalysisPixel(160.0, 240.0)   # left quarter (x=0.25)
    finger_px = AnalysisPixel(224.0, 240.0)   # slightly right of marker (x=0.35)
    expected_dist = 64.0
    assert pixel_distance(marker_px, finger_px) == pytest.approx(expected_dist)

    tf_norm = CoordinateTransform.from_dimensions(640, 480, 1280, 960, mirrored=False)
    tf_mir = CoordinateTransform.from_dimensions(640, 480, 1280, 960, mirrored=True)

    # Display coordinates flip once when mirrored (scale=2.0).
    m_norm = tf_norm.analysis_to_display(marker_px)
    f_norm = tf_norm.analysis_to_display(finger_px)
    assert f_norm.x > m_norm.x

    m_mir = tf_mir.analysis_to_display(marker_px)
    f_mir = tf_mir.analysis_to_display(finger_px)
    assert f_mir.x < m_mir.x
    assert m_mir.x == pytest.approx(1280.0 - m_norm.x)
    assert f_mir.x == pytest.approx(1280.0 - f_norm.x)

    # Inverse transform returns the exact original unmirrored pixel positions.
    assert pixel_distance(
        tf_mir.display_to_analysis(DisplayPoint(m_mir.x, m_mir.y)),
        tf_mir.display_to_analysis(DisplayPoint(f_mir.x, f_mir.y)),
    ) == pytest.approx(expected_dist)


@pytest.mark.parametrize(
    ("fw", "fh", "vw", "vh"),
    [
        (0, 480, 640, 480),
        (640, 0, 640, 480),
        (640, 480, 0, 480),
        (640, 480, 640, -10),
        (float("nan"), 480, 640, 480),
        (640, float("inf"), 640, 480),
    ],
)
def test_invalid_dimensions_raise_value_error(
    fw: float,
    fh: float,
    vw: float,
    vh: float,
) -> None:
    with pytest.raises(ValueError):
        compute_content_rect(fw, fh, vw, vh)
