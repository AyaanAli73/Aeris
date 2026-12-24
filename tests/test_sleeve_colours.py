"""Tests for AERIS Phase 4 Part 4.4: near-tip HSV sleeve colour calibration.

Lazy-imports cv2 inside functions so collection stays side-effect free.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from aeris.vision.sleeves import (
    HSVRange,
    SleeveColourSampler,
    SleeveProfile,
    estimate_hsv_range,
    hue_in_range,
    score_hand_sleeves,
    score_roi_match,
)
from aeris.vision.types import LANDMARKS_PER_HAND, HandObservation, LandmarkPoint


def _hsv_to_bgr_color(h: int, s: int, v: int) -> tuple[int, int, int]:
    import cv2  # noqa: PLC0415

    px = np.uint8([[[h, s, v]]])
    bgr = cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _make_hand(index_xy: tuple[float, float], thumb_xy: tuple[float, float]) -> HandObservation:
    pts = [LandmarkPoint(x=0.5, y=0.5, z=0.0) for _ in range(LANDMARKS_PER_HAND)]
    pts[8] = LandmarkPoint(x=index_xy[0], y=index_xy[1], z=0.0)
    pts[4] = LandmarkPoint(x=thumb_xy[0], y=thumb_xy[1], z=0.0)
    return HandObservation(landmarks=tuple(pts))


def test_hue_wraparound_range_and_matching() -> None:
    # Hues crossing the 180 -> 0 boundary.
    hues = np.array([175, 176, 177, 178, 179, 0, 1, 2, 3, 4] * 2, dtype=np.float32)
    sats = np.full_like(hues, 200.0)
    vals = np.full_like(hues, 180.0)
    samples = np.stack([hues, sats, vals], axis=1)

    hsv_range = estimate_hsv_range(samples, hue_margin=5.0, sv_margin=20.0)
    assert hsv_range is not None
    assert hsv_range.wraps_hue is True
    assert hsv_range.h_low > hsv_range.h_high

    mask = hue_in_range(np.array([178.0, 2.0, 90.0]), hsv_range.h_low, hsv_range.h_high)
    assert list(mask) == [True, True, False]


def test_low_saturation_dark_and_insufficient_samples_rejected() -> None:
    tiny = np.array([[55.0, 200.0, 200.0]] * 5, dtype=np.float32)
    assert estimate_hsv_range(tiny, min_samples=15) is None

    # Dark / grey frame yields zero valid HSV samples.
    sampler = SleeveColourSampler(radius_px=8)
    grey = np.full((100, 100, 3), 120, dtype=np.uint8)
    sampler.add_sample(grey, (50, 50), (20, 20))
    assert sampler.index_sample_count == 0
    assert sampler.thumb_sample_count == 0


def test_only_near_tip_evidence_counts_and_no_raw_frame_stored() -> None:
    green_bgr = _hsv_to_bgr_color(55, 220, 200)
    blue_bgr = _hsv_to_bgr_color(110, 220, 200)
    red_bgr = _hsv_to_bgr_color(0, 220, 200)

    # Calibrate on clean synthetic patches.
    cal = np.zeros((120, 160, 3), dtype=np.uint8)
    cal[20:50, 20:50] = green_bgr  # index patch at (35, 35)
    cal[20:50, 100:130] = blue_bgr  # thumb patch at (115, 35)

    sampler = SleeveColourSampler(radius_px=8)
    sampler.add_sample(cal, (35, 35), (115, 35))
    profile = sampler.build_profile()
    assert isinstance(profile.index_green, HSVRange)
    assert isinstance(profile.thumb_blue, HSVRange)
    # Profile stores numeric fields only — never raw BGR arrays.
    assert not hasattr(profile.index_green, "image")
    assert not hasattr(profile.index_green, "frame")

    # Different brightness within margin still matches.
    dimmer_green = _hsv_to_bgr_color(55, 210, 175)
    dim_frame = np.zeros((120, 160, 3), dtype=np.uint8)
    dim_frame[20:50, 20:50] = dimmer_green
    assert score_roi_match(dim_frame, 35, 35, profile.index_green, radius_px=8) >= 0.9

    # Large green background AWAY from fingertips must score 0.0!
    bg_frame = np.zeros((120, 160, 3), dtype=np.uint8)
    bg_frame[70:120, 0:160] = green_bgr
    hand = _make_hand((35 / 160.0, 35 / 120.0), (115 / 160.0, 35 / 120.0))
    bg_score = score_hand_sleeves(bg_frame, hand, profile, radius_px=8)
    assert bg_score.index_score == 0.0
    assert bg_score.thumb_score == 0.0
    assert bg_score.index_confidence_ok is False

    # Wrong colour (red on index tip) scores 0.0.
    wrong_frame = np.zeros((120, 160, 3), dtype=np.uint8)
    wrong_frame[20:50, 20:50] = red_bgr
    assert score_roi_match(wrong_frame, 35, 35, profile.index_green, radius_px=8) == 0.0

    # Missing hand handled safely.
    missing = score_hand_sleeves(cal, None, profile)
    assert missing.index_score == 0.0
    assert missing.reason == "missing_hand_landmarks"


def test_colour_calibration_panel_controls() -> None:
    from aeris.ui.colour_calibration import ColourCalibrationPanel

    app = QApplication.instance() or QApplication([])
    panel = ColourCalibrationPanel()
    try:
        assert "insufficient confidence" in panel.confidence_label.text().lower()
        sample_range = HSVRange(45, 65, 120, 255, 100, 255, sample_count=200)
        panel.set_profile(SleeveProfile(index_green=sample_range, thumb_blue=sample_range))
        assert "n=200" in panel.index_label.text()
        assert "ready" in panel.confidence_label.text().lower()

        panel.disable_checkbox.setChecked(True)
        assert panel.profile.enabled is False
        assert "disabled" in panel.confidence_label.text().lower()
    finally:
        panel.close()
        del app
