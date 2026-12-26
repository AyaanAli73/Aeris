"""Deterministic tests for Phase 06 Part 6.4: cursor smoothing & dead-zone."""

from __future__ import annotations

import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from aeris.control.filters import (
    DEFAULT_SMOOTHING_ALPHA,
    ExponentialFilter,
    PointerFilter,
    clamp_alpha,
    smooth_axis,
)
from aeris.ui.settings import ComfortSettingsPanel


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def test_500_towards_540_gives_514_and_alpha_boundaries() -> None:
    had_cv2 = "cv2" in sys.modules
    assert DEFAULT_SMOOTHING_ALPHA == 0.35
    assert math.isclose(smooth_axis(500.0, 540.0, 0.35), 514.0, abs_tol=1e-9)

    ema = ExponentialFilter(alpha=0.35)
    assert ema.update(500.0, 100.0, timestamp_s=1.0) == (500.0, 100.0)
    out = ema.update(540.0, 100.0, timestamp_s=1.05)
    assert out is not None
    assert math.isclose(out[0], 514.0, abs_tol=1e-9)
    assert ema.last_timestamp_s == 1.05

    # Alpha boundary clamping & validation.
    assert clamp_alpha(0.0) == 0.05
    assert clamp_alpha(5.0) == 1.00
    assert math.isclose(smooth_axis(500.0, 540.0, 1.0), 540.0, abs_tol=1e-9)
    with pytest.raises(ValueError):
        ExponentialFilter(alpha=0.0)
    with pytest.raises(ValueError):
        ExponentialFilter(alpha=math.nan)
    assert ("cv2" in sys.modules) == had_cv2


def test_monotonic_step_repeated_input_jitter_and_invalid_sample() -> None:
    ema = ExponentialFilter(alpha=0.35)
    ema.update(500.0, 500.0, timestamp_s=0.0)

    # Monotonic convergence toward 540 without overshoot.
    prev = 500.0
    for step in range(1, 20):
        cur = ema.update(540.0, 500.0, timestamp_s=step * 0.03)
        assert cur is not None
        assert prev < cur[0] <= 540.0
        prev = cur[0]

    # Repeated identical input stays stable.
    ema_rep = ExponentialFilter(alpha=0.35)
    ema_rep.update(540.0, 540.0)
    for _ in range(10):
        assert ema_rep.update(540.0, 540.0) == (540.0, 540.0)

    # Invalid NaN/Inf sample rejected without corrupting state or timestamp.
    before_val = ema.value
    before_ts = ema.last_timestamp_s
    assert ema.update(math.nan, 500.0, timestamp_s=99.0) == before_val
    assert ema.update(500.0, math.inf, timestamp_s=100.0) == before_val
    assert ema.last_timestamp_s == before_ts

    # Known jitter fixture: filtered mean frame-to-frame jump strictly lower.
    raw_seq = [500.0, 512.0, 488.0, 510.0, 490.0, 514.0, 486.0, 508.0, 492.0]
    raw_jitter = sum(abs(b - a) for a, b in zip(raw_seq, raw_seq[1:])) / (len(raw_seq) - 1)
    jf = ExponentialFilter(alpha=0.35)
    filt_seq = [jf.update(v, 500.0)[0] for v in raw_seq]  # type: ignore[index]
    filt_jitter = sum(abs(b - a) for a, b in zip(filt_seq, filt_seq[1:])) / (len(filt_seq) - 1)
    assert filt_jitter < raw_jitter


def test_dead_zone_separation_reset_on_context_change_and_ui_preview() -> None:
    pf = PointerFilter(alpha=0.35, dead_zone_radius=10.0)
    pf.sync_context(profile_id="p1", resolution=(640, 480))
    assert pf.update(500.0, 500.0, timestamp_s=1.0) == (500.0, 500.0)

    # Small move shifts smoothed_value, while dead_zone holds value at 500.
    out = pf.update(510.0, 500.0, timestamp_s=1.05)
    assert pf.smoothed_value is not None and math.isclose(pf.smoothed_value[0], 503.5, abs_tol=1e-9)
    assert out == (500.0, 500.0)

    # Reset on lost lock -> next valid point initializes directly (no blend from 503.5).
    assert pf.sync_context(lock_valid=False) is True
    assert pf.value is None and pf.smoothed_value is None and pf.last_timestamp_s is None
    assert pf.update(200.0, 300.0, timestamp_s=2.0) == (200.0, 300.0)

    # Reset on profile switch, resolution change, and resume.
    assert pf.sync_context(profile_id="p2") is True
    assert pf.update(100.0, 100.0, timestamp_s=3.0) == (100.0, 100.0)
    assert pf.sync_context(resolution=(1280, 720)) is True
    assert pf.value is None
    assert pf.update(400.0, 400.0, timestamp_s=4.0) == (400.0, 400.0)
    assert pf.sync_context(resumed=True) is True
    assert pf.value is None

    # Settings UI preview shows 500 -> 540 = 514.0 px at default 0.35 alpha.
    app = _ensure_app()
    panel = ComfortSettingsPanel()
    panel.show()
    app.processEvents()
    assert "514.0 px" in panel.smoothing_preview_label.text()
    panel.smoothing_spin.setValue(0.50)
    assert "520.0 px" in panel.smoothing_preview_label.text()
    panel.close()
