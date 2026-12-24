"""Synthetic robustness tests for AERIS Phase 4 Part 4.5 (light, bg, hidden tag).

Records ArUco decode and local sleeve evidence separately. Synthetic outcomes
verify software rules only and do NOT claim physical webcam accuracy.
Lazy-imports cv2 so collection keeps cv2 out of sys.modules.
"""

from __future__ import annotations

import numpy as np

from aeris.ui.wearable_setup import (
    SleeveCheckStatus,
    SleeveObservation,
    describe_reposition_hint,
    evaluate_sleeve_status,
)
from aeris.vision.markers import MarkerDetector
from aeris.vision.sleeves import SleeveColourSampler, score_hand_sleeves
from aeris.vision.types import LANDMARKS_PER_HAND, HandObservation, LandmarkPoint


def _hsv_bgr(h: int, s: int, v: int) -> tuple[int, int, int]:
    import cv2  # noqa: PLC0415

    bgr = cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _marker_card(marker_id: int, size_px: int = 120, pad_px: int = 24) -> np.ndarray:
    import cv2  # noqa: PLC0415

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, "generateImageMarker"):
        sq = cv2.aruco.generateImageMarker(dictionary, marker_id, size_px)
    else:
        sq = cv2.aruco.drawMarker(dictionary, marker_id, size_px)
    card = np.full((size_px + 2 * pad_px, size_px + 2 * pad_px), 255, dtype=np.uint8)
    card[pad_px : pad_px + size_px, pad_px : pad_px + size_px] = sq
    return cv2.cvtColor(card, cv2.COLOR_GRAY2BGR)


def _hand(idx_xy: tuple[float, float], thb_xy: tuple[float, float]) -> HandObservation:
    pts = [LandmarkPoint(x=0.5, y=0.5, z=0.0) for _ in range(LANDMARKS_PER_HAND)]
    pts[8] = LandmarkPoint(x=idx_xy[0], y=idx_xy[1], z=0.0)
    pts[4] = LandmarkPoint(x=thb_xy[0], y=thb_xy[1], z=0.0)
    return HandObservation(landmarks=tuple(pts))


def _calibrated_profile(green_bgr: tuple[int, int, int], blue_bgr: tuple[int, int, int]):
    cal = np.zeros((120, 160, 3), dtype=np.uint8)
    cal[20:50, 20:50] = green_bgr
    cal[20:50, 100:130] = blue_bgr
    sampler = SleeveColourSampler(radius_px=8)
    sampler.add_sample(cal, (35, 35), (115, 35))
    return sampler.build_profile()


def test_normal_side_light_rotation_and_both_hands() -> None:
    import cv2  # noqa: PLC0415

    det = MarkerDetector()
    card7 = _marker_card(7)
    card23 = _marker_card(23)
    h, w, _c = card7.shape

    # Normal light
    canvas = np.full((480, 640, 3), 240, dtype=np.uint8)
    canvas[120 : 120 + h, 80 : 80 + w] = card7
    res_norm = det.detect(canvas)
    assert [m.marker_id for m in res_norm.markers] == [7]

    # Side lighting gradient
    grad = np.linspace(0.45, 1.0, 640, dtype=np.float32)[None, :, None]
    side_canvas = np.clip(canvas.astype(np.float32) * grad, 0, 255).astype(np.uint8)
    res_side = det.detect(side_canvas)
    assert [m.marker_id for m in res_side.markers] == [7]

    # Rotation 30 degrees
    rot_canvas = np.full((480, 640, 3), 255, dtype=np.uint8)
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 30.0, 1.0)
    rot_card = cv2.warpAffine(card7, mat, (w, h), borderValue=(255, 255, 255))
    rot_canvas[140 : 140 + h, 220 : 220 + w] = rot_card
    res_rot = det.detect(rot_canvas)
    assert [m.marker_id for m in res_rot.markers] == [7]

    # Both hands present (ID 07 + ID 23)
    both = np.full((480, 640, 3), 255, dtype=np.uint8)
    both[120 : 120 + h, 60 : 60 + w] = card7
    both[120 : 120 + h, 380 : 380 + w] = card23
    res_both = det.detect(both)
    assert sorted(m.marker_id for m in res_both.markers) == [7, 23]
    assert res_both.duplicate_ids == ()


def test_green_and_blue_background_do_not_create_tip_evidence() -> None:
    green_bgr = _hsv_bgr(55, 220, 200)
    blue_bgr = _hsv_bgr(110, 220, 200)
    profile = _calibrated_profile(green_bgr, blue_bgr)
    det = MarkerDetector()
    card7 = _marker_card(7)
    h, w, _c = card7.shape

    canvas = np.full((480, 640, 3), 255, dtype=np.uint8)
    canvas[280:480, 0:320] = green_bgr
    canvas[280:480, 320:640] = blue_bgr
    canvas[40 : 40 + h, 40 : 40 + w] = card7

    res_marker = det.detect(canvas)
    assert [m.marker_id for m in res_marker.markers] == [7]

    # Fingertips are in the neutral white upper region away from background patches.
    hand = _hand((400 / 640.0, 80 / 480.0), (500 / 640.0, 80 / 480.0))
    sleeve_score = score_hand_sleeves(canvas, hand, profile, radius_px=8)
    assert sleeve_score.index_score == 0.0
    assert sleeve_score.thumb_score == 0.0


def test_hidden_wrist_tag_with_sleeves_never_activates_lock() -> None:
    green_bgr = _hsv_bgr(55, 220, 200)
    blue_bgr = _hsv_bgr(110, 220, 200)
    profile = _calibrated_profile(green_bgr, blue_bgr)
    det = MarkerDetector()

    # Sleeves visible, wrist marker completely hidden.
    canvas = np.full((120, 160, 3), 255, dtype=np.uint8)
    canvas[20:50, 20:50] = green_bgr
    canvas[20:50, 100:130] = blue_bgr
    marker_res = det.detect(canvas)
    assert marker_res.markers == ()

    hand = _hand((35 / 160.0, 35 / 120.0), (115 / 160.0, 35 / 120.0))
    sleeve_score = score_hand_sleeves(canvas, hand, profile, radius_px=8)
    assert sleeve_score.index_confidence_ok is True
    assert sleeve_score.thumb_confidence_ok is True

    # Even with both sleeves strongly matching, missing ID 07 keeps control disabled!
    status, msg, allow_practice = evaluate_sleeve_status(
        SleeveObservation(
            wrist_tag_present=False,
            index_green_detected=sleeve_score.index_confidence_ok,
            thumb_blue_detected=sleeve_score.thumb_confidence_ok,
        ),
        sleeves_enabled=True,
    )
    assert status is SleeveCheckStatus.PARTIAL
    assert allow_practice is False
    assert "cannot substitute" in msg.lower()


def test_duplicate_marker_glare_and_blur_surface_reasons() -> None:
    import cv2  # noqa: PLC0415

    det = MarkerDetector()
    card7 = _marker_card(7)
    h, w, _c = card7.shape

    # Duplicate ID 07
    dup_canvas = np.full((480, 640, 3), 255, dtype=np.uint8)
    dup_canvas[120 : 120 + h, 60 : 60 + w] = card7
    dup_canvas[120 : 120 + h, 380 : 380 + w] = card7
    dup_res = det.detect(dup_canvas)
    assert dup_res.duplicate_ids == (7,)
    status, msg, allow_practice = evaluate_sleeve_status(
        SleeveObservation(True, True, True, duplicate_marker=True),
        sleeves_enabled=True,
    )
    assert status is SleeveCheckStatus.PARTIAL
    assert allow_practice is False
    assert "duplicate" in msg.lower()

    # Heavy glare obstruction across marker centre -> no false wrong ID.
    glare = np.full((480, 640, 3), 255, dtype=np.uint8)
    glare[120 : 120 + h, 220 : 220 + w] = card7
    cv2.circle(glare, (220 + w // 2, 120 + h // 2), 45, (255, 255, 255), -1)
    glare_res = det.detect(glare)
    assert all(m.marker_id == 7 for m in glare_res.markers)

    # Mild blur test -> check no unexpected false ID.
    blurred = cv2.GaussianBlur(glare, (5, 5), 0)
    blur_res = det.detect(blurred)
    assert blur_res.unexpected_ids == ()

    # Reposition hints are explicit and helpful.
    assert "40 mm" in describe_reposition_hint("unreadable")
    assert "spare" in describe_reposition_hint("duplicate_id").lower()
