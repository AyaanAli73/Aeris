"""Deterministic tests for AERIS Phase 6 Part 6.3: cursor range mapping."""

from __future__ import annotations

import sys

import pytest

from aeris.control.calibration import ReachRange
from aeris.control.coordinates import PracticeRect, map_reach_to_practice


def test_range_020_to_080_maps_050_to_centre() -> None:
    reach = ReachRange(0.20, 0.80, 0.20, 0.80, 0.50, 0.50)
    rect = PracticeRect(left=0, top=0, width=1001, height=501)

    for mirrored in (False, True):
        pt = map_reach_to_practice(0.50, 0.50, reach, rect, mirrored=mirrored)
        assert pt is not None
        assert pt.u == pytest.approx(0.5)
        assert pt.v == pytest.approx(0.5)
        assert pt.pixel_x == 500
        assert pt.pixel_y == 250
        assert pt.clamped_x is False
        assert pt.clamped_y is False


def test_clamping_corners_and_mirror_once() -> None:
    reach = ReachRange(0.20, 0.80, 0.20, 0.80, 0.50, 0.50)
    rect = PracticeRect(left=10, top=20, width=640, height=480)

    # Outside range clamps to [0, 1].
    low = map_reach_to_practice(0.05, 0.01, reach, rect, mirrored=False)
    assert low is not None and low.clamped_x and low.clamped_y
    assert (low.pixel_x, low.pixel_y) == (10, 20)

    high = map_reach_to_practice(0.95, 0.99, reach, rect, mirrored=False)
    assert high is not None and high.clamped_x and high.clamped_y
    assert (high.pixel_x, high.pixel_y) == (10 + 639, 20 + 479)

    # Mirrored flips X exactly once.
    m_left = map_reach_to_practice(0.20, 0.20, reach, rect, mirrored=True)
    m_right = map_reach_to_practice(0.80, 0.20, reach, rect, mirrored=True)
    assert m_left is not None and m_right is not None
    assert (m_left.pixel_x, m_left.pixel_y) == (10 + 639, 20)
    assert (m_right.pixel_x, m_right.pixel_y) == (10, 20)


def test_one_pixel_target_resize_missing_stale_and_invalid() -> None:
    reach = ReachRange(0.20, 0.80, 0.20, 0.80, 0.50, 0.50)

    # One-pixel destination.
    one_px = PracticeRect(left=5, top=7, width=1, height=1)
    pt = map_reach_to_practice(0.35, 0.65, reach, one_px, mirrored=True)
    assert pt is not None
    assert (pt.pixel_x, pt.pixel_y) == (5, 7)

    # Resize recalculation.
    r1 = map_reach_to_practice(0.50, 0.50, reach, PracticeRect(0, 0, 401, 201), mirrored=False)
    r2 = map_reach_to_practice(0.50, 0.50, reach, PracticeRect(0, 0, 801, 401), mirrored=False)
    assert r1 is not None and (r1.pixel_x, r1.pixel_y) == (200, 100)
    assert r2 is not None and (r2.pixel_x, r2.pixel_y) == (400, 200)

    # Missing or stale observation yields None.
    assert map_reach_to_practice(None, 0.5, reach, one_px) is None
    assert map_reach_to_practice(0.5, 0.5, reach, one_px, is_stale=True) is None
    assert map_reach_to_practice(float("nan"), 0.5, reach, one_px) is None

    # Invalid range or rect raises ValueError.
    with pytest.raises(ValueError):
        map_reach_to_practice(0.5, 0.5, ReachRange(0.5, 0.5, 0.2, 0.8, 0.5, 0.5), one_px)
    with pytest.raises(ValueError):
        map_reach_to_practice(0.5, 0.5, reach, PracticeRect(0, 0, 0, 100))

    # No OS automation adapters loaded.
    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules
