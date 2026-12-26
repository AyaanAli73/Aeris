"""Deterministic tests for Phase 15 Part 15.3: A/B trial protocol helpers."""

from __future__ import annotations

import csv
from pathlib import Path

from aeris.outputs.practice import (
    TRIAL_CSV_HEADERS,
    TrialCondition,
    TrialConditionsMeta,
    allow_condition_for_desktop_release,
    assigned_order_for_participant,
    validate_paired_conditions,
)


def test_trial_template_headers_and_zero_fabricated_rows() -> None:
    tpl = Path("evidence/trial-template.csv")
    assert tpl.is_file()
    with tpl.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert tuple(rows[0]) == TRIAL_CSV_HEADERS
    # Zero fabricated volunteer rows committed to the template.
    assert len(rows) == 1
    assert "missing_data_reason" in rows[0]
    assert "deviations" in rows[0]


def test_alternating_order_matched_conditions_and_a_blocked_desktop() -> None:
    assert assigned_order_for_participant(1) == (TrialCondition.A_CAMERA_ONLY, TrialCondition.B_MARKER_SLEEVES)
    assert assigned_order_for_participant(2) == (TrialCondition.B_MARKER_SLEEVES, TrialCondition.A_CAMERA_ONLY)
    assert allow_condition_for_desktop_release(TrialCondition.A_CAMERA_ONLY) is False
    assert allow_condition_for_desktop_release(TrialCondition.B_MARKER_SLEEVES) is True

    meta_a = TrialConditionsMeta("P01", "cam0_1366", "room_led", 64, 60.0, "default", TrialCondition.A_CAMERA_ONLY, "A_first")
    meta_b = TrialConditionsMeta("P01", "cam0_1366", "room_led", 64, 60.0, "default", TrialCondition.B_MARKER_SLEEVES, "A_first")
    assert validate_paired_conditions(meta_a, meta_b) == (True, "matched")

    # Mismatched lighting, target size, or warm-up rejected.
    bad_light = TrialConditionsMeta("P01", "cam0_1366", "bright_sun", 64, 60.0, "default", TrialCondition.B_MARKER_SLEEVES, "A_first")
    assert validate_paired_conditions(meta_a, bad_light) == (False, "lighting_mismatch")
    bad_warm = TrialConditionsMeta("P01", "cam0_1366", "room_led", 64, 15.0, "default", TrialCondition.B_MARKER_SLEEVES, "A_first")
    assert validate_paired_conditions(meta_a, bad_warm) == (False, "warmup_mismatch")
