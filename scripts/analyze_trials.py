"""Honest A/B practice trial metrics analyzer (Phase 15 Part 15.4).

Rules:
- Pure standard-library script (zero Qt, OpenCV, NumPy, or network imports).
- Strictly validates anonymized rows and rejects impossible counts or timing.
- Percentile method: linear interpolation between sorted ranks (Hyndman & Fan
  Type 7, matching NumPy ``method='linear'``). Even-count median is the exact
  arithmetic mean of the two middle values.
- Distinguishes **capture-arrival -> action-dispatch delay (ms)** from
  **end-to-end display latency** (which includes monitor presentation).
- Produces **no fabricated numerical results** when the input CSV has zero rows.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path


def percentile_linear(values: list[float], q: float) -> float | None:
    """Compute percentile ``q`` in ``[0, 100]`` via Type-7 linear interpolation."""
    if not values:
        return None
    if not (0.0 <= q <= 100.0) or not math.isfinite(q):
        raise ValueError("q must be in [0, 100].")
    s = sorted(float(v) for v in values)
    n = len(s)
    if n == 1:
        return s[0]
    pos = (q / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    frac = pos - lo
    return s[lo] + frac * (s[hi] - s[lo])


def median_exact(values: list[float]) -> float | None:
    """Exact median (mean of two middle values when count is even)."""
    return percentile_linear(values, 50.0)


@dataclass(frozen=True)
class TrialRow:
    """Validated anonymized observation row for one participant condition."""

    participant_code: str
    condition: str
    targets_total: int
    targets_hit: int
    distractor_moves: int
    unwanted_distractor_actions: int
    typing_time_s: float | None = None
    phrase_corrections: int | None = None
    effort_1_to_5: float | None = None
    dispatch_delays_ms: tuple[float, ...] = ()


@dataclass(frozen=True)
class ConditionSummary:
    """Aggregated raw counts and rates for one condition (A or B)."""

    condition: str
    row_count: int
    targets_hit: int
    targets_total: int
    hit_rate_pct: float | None
    unwanted_actions: int
    distractor_moves: int
    unwanted_rate_pct: float | None
    median_typing_time_s: float | None
    total_corrections: int | None
    mean_effort: float | None
    delay_sample_count: int
    median_dispatch_delay_ms: float | None
    p95_dispatch_delay_ms: float | None


@dataclass(frozen=True)
class TrialAnalysisReport:
    """Complete analysis including paired comparisons & missing-pair counts."""

    total_rows: int
    rejected_rows: tuple[str, ...]
    conditions: dict[str, ConditionSummary]
    paired_participants: tuple[str, ...]
    missing_pair_participants: tuple[str, ...]
    paired_hit_rate_delta_b_minus_a_pct: float | None
    paired_unwanted_rate_delta_b_minus_a_pct: float | None


def _parse_int(raw: str | None) -> int | None:
    if raw is None or not str(raw).strip():
        return None
    val = int(str(raw).strip())
    return val


def _parse_float(raw: str | None) -> float | None:
    if raw is None or not str(raw).strip():
        return None
    val = float(str(raw).strip())
    if not math.isfinite(val):
        raise ValueError("non_finite_float")
    return val


def parse_trial_csv(path: str | Path) -> tuple[list[TrialRow], list[str]]:
    """Parse and strictly validate anonymized CSV trial rows."""
    target = Path(path)
    if not target.is_file():
        return [], [f"file_not_found:{target.name}"]

    rows: list[TrialRow] = []
    errors: list[str] = []
    with target.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return [], ["missing_header"]
        for line_no, raw in enumerate(reader, start=2):
            try:
                pid = (raw.get("participant_code") or "").strip()
                cond = (raw.get("condition") or "").strip()
                if not pid or cond not in ("A_camera_only", "B_marker_sleeves"):
                    raise ValueError("invalid_participant_or_condition")
                t_total = _parse_int(raw.get("targets_total"))
                t_hit = _parse_int(raw.get("targets_hit"))
                d_moves = _parse_int(raw.get("distractor_moves"))
                d_unw = _parse_int(raw.get("unwanted_distractor_actions"))
                if None in (t_total, t_hit, d_moves, d_unw):
                    raise ValueError("missing_required_counts")
                assert t_total is not None and t_hit is not None and d_moves is not None and d_unw is not None
                if t_total < 0 or t_hit < 0 or t_hit > t_total:
                    raise ValueError("impossible_target_counts")
                if d_moves < 0 or d_unw < 0 or d_unw > d_moves:
                    raise ValueError("impossible_distractor_counts")
                t_miss = _parse_int(raw.get("targets_missed"))
                if t_miss is not None and (t_miss < 0 or t_hit + t_miss != t_total):
                    raise ValueError("target_sum_mismatch")

                typing_s = _parse_float(raw.get("typing_time_s"))
                if typing_s is not None and typing_s < 0.0:
                    raise ValueError("negative_typing_time")
                corr = _parse_int(raw.get("phrase_corrections"))
                if corr is not None and corr < 0:
                    raise ValueError("negative_corrections")
                effort = _parse_float(raw.get("effort_1_to_5"))
                if effort is not None and not (1.0 <= effort <= 5.0):
                    raise ValueError("effort_out_of_range")

                delays_raw = (raw.get("dispatch_delays_ms") or "").strip()
                delays: list[float] = []
                if delays_raw:
                    for part in delays_raw.split(";"):
                        d = float(part.strip())
                        if not math.isfinite(d) or d < 0.0:
                            raise ValueError("invalid_dispatch_delay")
                        delays.append(d)

                rows.append(
                    TrialRow(
                        participant_code=pid,
                        condition=cond,
                        targets_total=t_total,
                        targets_hit=t_hit,
                        distractor_moves=d_moves,
                        unwanted_distractor_actions=d_unw,
                        typing_time_s=typing_s,
                        phrase_corrections=corr,
                        effort_1_to_5=effort,
                        dispatch_delays_ms=tuple(delays),
                    )
                )
            except (ValueError, TypeError) as exc:
                errors.append(f"line_{line_no}:{exc}")
    return rows, errors


def analyze_rows(rows: list[TrialRow], rejected_rows: list[str] | None = None) -> TrialAnalysisReport:
    """Compute raw counts, rates, percentiles, and participant-paired deltas."""
    rej = tuple(rejected_rows or ())
    by_cond: dict[str, list[TrialRow]] = {}
    by_part: dict[str, dict[str, TrialRow]] = {}

    for r in rows:
        by_cond.setdefault(r.condition, []).append(r)
        by_part.setdefault(r.participant_code, {})[r.condition] = r

    summaries: dict[str, ConditionSummary] = {}
    for cond, items in sorted(by_cond.items()):
        t_hit = sum(i.targets_hit for i in items)
        t_tot = sum(i.targets_total for i in items)
        u_act = sum(i.unwanted_distractor_actions for i in items)
        d_tot = sum(i.distractor_moves for i in items)
        typing_vals = [i.typing_time_s for i in items if i.typing_time_s is not None]
        corr_vals = [i.phrase_corrections for i in items if i.phrase_corrections is not None]
        eff_vals = [i.effort_1_to_5 for i in items if i.effort_1_to_5 is not None]
        delays = [d for i in items for d in i.dispatch_delays_ms]

        summaries[cond] = ConditionSummary(
            condition=cond,
            row_count=len(items),
            targets_hit=t_hit,
            targets_total=t_tot,
            hit_rate_pct=(100.0 * t_hit / t_tot) if t_tot > 0 else None,
            unwanted_actions=u_act,
            distractor_moves=d_tot,
            unwanted_rate_pct=(100.0 * u_act / d_tot) if d_tot > 0 else None,
            median_typing_time_s=median_exact(typing_vals),
            total_corrections=sum(corr_vals) if corr_vals else None,
            mean_effort=(sum(eff_vals) / len(eff_vals)) if eff_vals else None,
            delay_sample_count=len(delays),
            median_dispatch_delay_ms=median_exact(delays),
            p95_dispatch_delay_ms=percentile_linear(delays, 95.0),
        )

    paired: list[str] = []
    missing_pair: list[str] = []
    hit_deltas: list[float] = []
    unw_deltas: list[float] = []
    for pid, cmap in sorted(by_part.items()):
        if "A_camera_only" in cmap and "B_marker_sleeves" in cmap:
            paired.append(pid)
            ra = cmap["A_camera_only"]
            rb = cmap["B_marker_sleeves"]
            if ra.targets_total > 0 and rb.targets_total > 0:
                hit_deltas.append(100.0 * rb.targets_hit / rb.targets_total - 100.0 * ra.targets_hit / ra.targets_total)
            if ra.distractor_moves > 0 and rb.distractor_moves > 0:
                unw_deltas.append(
                    100.0 * rb.unwanted_distractor_actions / rb.distractor_moves
                    - 100.0 * ra.unwanted_distractor_actions / ra.distractor_moves
                )
        else:
            missing_pair.append(pid)

    return TrialAnalysisReport(
        total_rows=len(rows),
        rejected_rows=rej,
        conditions=summaries,
        paired_participants=tuple(paired),
        missing_pair_participants=tuple(missing_pair),
        paired_hit_rate_delta_b_minus_a_pct=(sum(hit_deltas) / len(hit_deltas)) if hit_deltas else None,
        paired_unwanted_rate_delta_b_minus_a_pct=(sum(unw_deltas) / len(unw_deltas)) if unw_deltas else None,
    )


def _fmt_rate(num: int, den: int, pct: float | None) -> str:
    if pct is None:
        return f"{num}/{den} (N/A)"
    return f"{num}/{den} ({pct:.1f}%)"


def render_markdown_report(report: TrialAnalysisReport) -> str:
    """Render honest Markdown tables (zero fabricated metrics when empty)."""
    if report.total_rows == 0:
        return (
            "No observed volunteer trial rows recorded yet (`PENDING`).\n"
            f"Rejected invalid rows: {len(report.rejected_rows)}.\n"
        )

    lines = [
        "| Condition | Rows | Correct Hits | Unwanted Distractor | Median Typing (s) | Corrections | Mean Effort (1–5) | Dispatch Delay Median / p95 (ms) |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cond, s in report.conditions.items():
        typ = f"{s.median_typing_time_s:.2f}" if s.median_typing_time_s is not None else "N/A"
        corr = str(s.total_corrections) if s.total_corrections is not None else "N/A"
        eff = f"{s.mean_effort:.2f}" if s.mean_effort is not None else "N/A"
        d_med = f"{s.median_dispatch_delay_ms:.1f}" if s.median_dispatch_delay_ms is not None else "N/A"
        d_p95 = f"{s.p95_dispatch_delay_ms:.1f}" if s.p95_dispatch_delay_ms is not None else "N/A"
        lines.append(
            f"| `{cond}` | {s.row_count} | {_fmt_rate(s.targets_hit, s.targets_total, s.hit_rate_pct)} "
            f"| {_fmt_rate(s.unwanted_actions, s.distractor_moves, s.unwanted_rate_pct)} "
            f"| {typ} | {corr} | {eff} | {d_med} / {d_p95} (n={s.delay_sample_count}) |"
        )
    lines.append("")
    lines.append(f"- **Paired participants:** {len(report.paired_participants)} ({', '.join(report.paired_participants) or 'none'})")
    lines.append(f"- **Missing pair participants:** {len(report.missing_pair_participants)} ({', '.join(report.missing_pair_participants) or 'none'})")
    if report.paired_hit_rate_delta_b_minus_a_pct is not None:
        lines.append(f"- **Paired hit-rate delta (B − A):** {report.paired_hit_rate_delta_b_minus_a_pct:+.1f} percentage points")
    if report.paired_unwanted_rate_delta_b_minus_a_pct is not None:
        lines.append(f"- **Paired unwanted-action delta (B − A):** {report.paired_unwanted_rate_delta_b_minus_a_pct:+.1f} percentage points")
    lines.append("- *Note: Dispatch delay measures frame arrival → action dispatch (NOT end-to-end display latency).*")
    lines.append(f"- *Rejected invalid rows:* {len(report.rejected_rows)}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze anonymized AERIS A/B practice trial CSV.")
    parser.add_argument("csv_path", type=Path, help="Path to anonymized trial CSV")
    args = parser.parse_args(argv)
    rows, errs = parse_trial_csv(args.csv_path)
    report = analyze_rows(rows, errs)
    print(render_markdown_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
