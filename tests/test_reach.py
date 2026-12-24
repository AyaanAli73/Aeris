"""Deterministic tests for AERIS Phase 6 Part 6.2: comfortable reach calibration."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from aeris.control.calibration import (
    CalibrationOutcome,
    ReachCalibrationSession,
    ReachRange,
    robust_point_center,
)
from aeris.ui.calibration import ReachWizardPanel


def test_outlier_ignored_and_valid_range_computed() -> None:
    session = ReachCalibrationSession()
    # Top-left includes one wild outlier (0.99, 0.99) -> median ignores it.
    assert session.record_samples([(0.20, 0.20), (0.21, 0.19), (0.19, 0.21), (0.99, 0.99)]) == (True, "ok")
    assert session.record_samples([(0.80, 0.20), (0.81, 0.21), (0.79, 0.19)]) == (True, "ok")
    assert session.record_samples([(0.20, 0.80), (0.21, 0.81), (0.19, 0.79)]) == (True, "ok")
    assert session.record_samples([(0.80, 0.80), (0.79, 0.81), (0.81, 0.79)]) == (True, "ok")
    assert session.record_samples([(0.50, 0.50), (0.51, 0.49), (0.49, 0.51)]) == (True, "ok")

    outcome = session.finalize()
    assert outcome.accepted is True
    assert outcome.reach_range is not None
    assert outcome.reach_range.min_x == pytest.approx(0.20, abs=0.01)
    assert outcome.reach_range.max_x == pytest.approx(0.80, abs=0.01)
    assert outcome.reach_range.min_y == pytest.approx(0.20, abs=0.01)
    assert outcome.reach_range.max_y == pytest.approx(0.80, abs=0.01)
    assert outcome.reach_range.center_x == pytest.approx(0.50, abs=0.01)


def test_zero_width_inverted_lost_lock_and_nan_rejected() -> None:
    prior = ReachRange(0.2, 0.8, 0.2, 0.8, 0.5, 0.5)

    # Zero-width / narrow range preserves prior valid range.
    narrow = ReachCalibrationSession(previous_valid=prior)
    for pt in ("top_left", "top_right", "bottom_left", "bottom_right", "center"):
        assert narrow.record_samples([(0.5, 0.5)] * 3, point_id=pt) == (True, "ok")
    res_narrow = narrow.finalize()
    assert res_narrow.accepted is False
    assert res_narrow.reason == "narrow_range"
    assert res_narrow.reach_range == prior

    # Inverted range rejected.
    inv = ReachCalibrationSession(previous_valid=prior)
    inv.record_samples([(0.8, 0.2)] * 3, point_id="top_left")
    inv.record_samples([(0.2, 0.2)] * 3, point_id="top_right")
    inv.record_samples([(0.8, 0.8)] * 3, point_id="bottom_left")
    inv.record_samples([(0.2, 0.8)] * 3, point_id="bottom_right")
    inv.record_samples([(0.5, 0.5)] * 3, point_id="center")
    res_inv = inv.finalize()
    assert res_inv.accepted is False
    assert res_inv.reason == "inverted_range"
    assert res_inv.reach_range == prior

    # Hand loss halfway through rejected.
    lost = ReachCalibrationSession(previous_valid=prior)
    assert lost.record_samples([(0.2, 0.2)] * 3, lock_held=False) == (False, "lock_lost")
    assert lost.record_samples([(0.2, 0.2)] * 3, camera_shifted=True) == (False, "camera_shifted")
    assert lost.record_samples([(float("nan"), 0.2)] * 3) == (False, "non_finite_sample")
    assert robust_point_center([(0.2, 0.2)]) is None

    # Cancellation preserves previous valid calibration.
    cancel_res = lost.cancel()
    assert cancel_res.accepted is False
    assert cancel_res.reason == "cancelled"
    assert cancel_res.reach_range == prior


def test_reach_wizard_panel_controls() -> None:
    app = QApplication.instance() or QApplication([])
    prior = ReachRange(0.2, 0.8, 0.2, 0.8, 0.5, 0.5)
    panel = ReachWizardPanel(previous_valid=prior)
    try:
        assert "Top-Left" in panel.target_label.text()
        panel.session.record_samples([(0.2, 0.2)] * 3)
        panel._refresh()
        assert "Top-Right" in panel.target_label.text()

        panel.back_button.click()
        assert "Top-Left" in panel.target_label.text()

        panel.retry_button.click()
        assert "0/5" in panel.preview_label.text()

        outcomes: list[CalibrationOutcome] = []
        panel.calibration_finished.connect(outcomes.append)
        panel.cancel_button.click()
        assert len(outcomes) == 1
        assert outcomes[0].accepted is False
        assert outcomes[0].reach_range == prior
    finally:
        panel.close()
        del app
