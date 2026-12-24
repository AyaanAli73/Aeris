"""Deterministic tests for AERIS Phase 6 Part 6.5: pinch threshold calibration."""

from __future__ import annotations

from pathlib import Path

import pytest

from aeris.config import DEFAULT_SETTINGS
from aeris.control.calibration import (
    PinchCalibrationSession,
    PinchThresholds,
    compute_pinch_ratio,
    derive_pinch_thresholds,
    validate_pinch_thresholds,
)
from aeris.control.session import SessionState, create_session
from aeris.services.profiles import ProfileStore, ProfileValidationError, UserProfile
from aeris.vision.types import LANDMARKS_PER_HAND, HandObservation, LandmarkPoint


def _hand_with_pinch(
    thumb_xy: tuple[float, float],
    index_xy: tuple[float, float],
    palm_w: float = 100.0,
    fw: float = 640.0,
    fh: float = 480.0,
) -> HandObservation:
    pts = [LandmarkPoint(0.5, 0.5, 0.0) for _ in range(LANDMARKS_PER_HAND)]
    pts[4] = LandmarkPoint(thumb_xy[0] / fw, thumb_xy[1] / fh, 0.0)
    pts[8] = LandmarkPoint(index_xy[0] / fw, index_xy[1] / fh, 0.0)
    pts[5] = LandmarkPoint((300.0 - palm_w / 2.0) / fw, 300.0 / fh, 0.0)
    pts[17] = LandmarkPoint((300.0 + palm_w / 2.0) / fw, 300.0 / fh, 0.0)
    return HandObservation(landmarks=tuple(pts))


def test_well_separated_samples_and_ratio_helper() -> None:
    open_hand = _hand_with_pinch((200.0, 200.0), (260.0, 200.0), palm_w=100.0)  # 0.60
    closed_hand = _hand_with_pinch((200.0, 200.0), (212.0, 200.0), palm_w=100.0)  # 0.12
    r_open, reason_o = compute_pinch_ratio(open_hand, 640.0, 480.0)
    r_closed, reason_c = compute_pinch_ratio(closed_hand, 640.0, 480.0)
    assert reason_o == "ok" and r_open == pytest.approx(0.60)
    assert reason_c == "ok" and r_closed == pytest.approx(0.12)

    outcome = derive_pinch_thresholds(
        open_ratios=[0.55, 0.58, 0.60, 0.62, 0.65],
        closed_ratios=[0.10, 0.12, 0.13, 0.14, 0.15],
    )
    assert outcome.accepted is True
    assert outcome.thresholds is not None
    assert 0.15 < outcome.thresholds.close_threshold < outcome.thresholds.release_threshold < 0.55


def test_overlapping_tiny_palm_bad_thresholds_and_cancel() -> None:
    prior = PinchThresholds(0.22, 0.35, 0.55, 0.12, 5, 5)

    # Overlapping distributions rejected, prompting Retry.
    overlap = derive_pinch_thresholds(
        open_ratios=[0.25, 0.28, 0.30, 0.32, 0.35],
        closed_ratios=[0.20, 0.24, 0.26, 0.29, 0.31],
    )
    assert overlap.accepted is False
    assert overlap.reason == "overlapping_samples"

    # Tiny palm width rejected.
    tiny = _hand_with_pinch((200.0, 200.0), (210.0, 200.0), palm_w=10.0)
    ratio, reason = compute_pinch_ratio(tiny, 640.0, 480.0)
    assert ratio is None and reason == "palm_width_too_small"

    # Bad thresholds rejected.
    for close_v, rel_v in ((0.40, 0.30), (0.30, 0.30), (float("nan"), 0.35), (-0.1, 0.35)):
        with pytest.raises(ValueError):
            validate_pinch_thresholds(close_v, rel_v)

    # Interrupted sampling & cancel preserve prior valid thresholds.
    session = PinchCalibrationSession(previous_valid=prior)
    assert session.add_open_sample(0.60, lock_held=False) == (False, "lock_lost")
    assert session.add_closed_sample(float("nan")) == (False, "non_finite_sample")
    cancel = session.cancel()
    assert cancel.accepted is False
    assert cancel.reason == "cancelled"
    assert cancel.thresholds == prior


def test_sqlite_reload_isolation_and_startup_paused(tmp_path: Path) -> None:
    db = tmp_path / "pinch_profiles.db"
    store = ProfileStore(db)
    store.save_profile(UserProfile("u1", "User 1"))
    store.save_profile(UserProfile("u2", "User 2"))

    th = PinchThresholds(0.24, 0.42, 0.60, 0.12, 5, 5)
    saved = store.save_pinch_thresholds("u1", th, "0", 640, 480)
    assert saved.calibration_version == 1
    assert saved.pinch_close_threshold == pytest.approx(0.24)
    assert saved.pinch_release_threshold == pytest.approx(0.42)
    store.close()

    # Reopen store from disk -> u1 thresholds survive, u2 unaffected, session Paused.
    store2 = ProfileStore(db)
    try:
        u1 = store2.get_profile("u1")
        u2 = store2.get_profile("u2")
        assert u1 is not None
        assert u2 is not None
        assert u1.pinch_close_threshold == pytest.approx(0.24)
        assert u1.pinch_release_threshold == pytest.approx(0.42)
        assert u2.pinch_close_threshold is None
        assert u2.pinch_release_threshold is None
        assert create_session(DEFAULT_SETTINGS).state is SessionState.PAUSED

        with pytest.raises(ProfileValidationError):
            store2.save_profile(
                UserProfile("bad", "Bad", pinch_close_threshold=0.5, pinch_release_threshold=0.2)
            )
    finally:
        store2.close()
