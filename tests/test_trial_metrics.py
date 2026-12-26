"""Deterministic tests for Phase 15 Part 15.4: trial metrics analyzer.

NOTE: All rows in this file are SYNTHETIC FIXTURES only — never reported as
real volunteer trial outcomes.
"""

from __future__ import annotations

import math
from pathlib import Path

from scripts.analyze_trials import (
    TrialRow,
    analyze_rows,
    median_exact,
    parse_trial_csv,
    percentile_linear,
    render_markdown_report,
)


def test_rates_even_median_percentiles_and_missing_pairs() -> None:
    # SYNTHETIC FIXTURE — NOT REAL VOLUNTEER DATA.
    assert median_exact([10.0, 20.0, 30.0, 40.0]) == 25.0
    p95 = percentile_linear([10.0, 20.0, 30.0, 40.0], 95.0)
    assert p95 is not None and math.isclose(p95, 38.5, abs_tol=1e-9)

    rows = [
        TrialRow("P01", "A_camera_only", 20, 14, 10, 4, typing_time_s=22.0, phrase_corrections=3, effort_1_to_5=3.0, dispatch_delays_ms=(20.0, 40.0)),
        TrialRow("P01", "B_marker_sleeves", 20, 18, 10, 2, typing_time_s=19.0, phrase_corrections=1, effort_1_to_5=2.0, dispatch_delays_ms=(30.0, 50.0)),
        TrialRow("P02", "A_camera_only", 20, 15, 10, 3),  # missing B pair
    ]
    rep = analyze_rows(rows)
    b = rep.conditions["B_marker_sleeves"]
    assert b.targets_hit == 18 and b.targets_total == 20
    assert b.hit_rate_pct is not None and math.isclose(b.hit_rate_pct, 90.0, abs_tol=1e-9)
    assert b.unwanted_actions == 2 and b.distractor_moves == 10
    assert b.unwanted_rate_pct is not None and math.isclose(b.unwanted_rate_pct, 20.0, abs_tol=1e-9)
    assert b.median_dispatch_delay_ms == 40.0
    assert rep.paired_participants == ("P01",)
    assert rep.missing_pair_participants == ("P02",)

    md = render_markdown_report(rep)
    assert "18/20 (90.0%)" in md
    assert "2/10 (20.0%)" in md
    assert "NOT end-to-end display latency" in md


def test_empty_template_and_invalid_rows_rejected(tmp_path: Path) -> None:
    # Actual repo template has zero rows -> honest PENDING message, no fabricated numbers.
    tpl_rows, tpl_errs = parse_trial_csv(Path("evidence/trial-template.csv"))
    assert tpl_rows == [] and tpl_errs == []
    empty_md = render_markdown_report(analyze_rows(tpl_rows, tpl_errs))
    assert "No observed volunteer trial rows" in empty_md
    assert "%" not in empty_md

    # Reject impossible counts & invalid timing/effort.
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text(
        "participant_code,condition,targets_total,targets_hit,targets_missed,distractor_moves,unwanted_distractor_actions,typing_time_s,phrase_corrections,effort_1_to_5,dispatch_delays_ms\n"
        "P01,A_camera_only,20,25,0,10,1,10.0,1,3,12\n"
        "P02,B_marker_sleeves,20,18,2,10,1,-5.0,1,3,12\n"
        "P03,B_marker_sleeves,20,18,2,10,1,10.0,1,9,12\n",
        encoding="utf-8",
    )
    rows, errs = parse_trial_csv(bad_csv)
    assert rows == []
    assert len(errs) == 3
