# AERIS A/B Practice Trial Results (Phase 15 Part 15.4)

> **Status:** **`PENDING` — No observed volunteer trial rows recorded yet.**  
> Running `scripts/analyze_trials.py evidence/trial-template.csv` currently reports zero rows and **no numerical performance claims**. Synthetic fixture rows in `tests/test_trial_metrics.py` verify the analyzer math only and are excluded from this report.

---

## Metric Definitions & Methods

| Metric | Definition & Units |
| --- | --- |
| **Correct click rate** | Raw `targets_hit / targets_total` alongside percentage (`%`) |
| **Unwanted distractor rate** | Raw `unwanted_distractor_actions / distractor_moves` alongside percentage (`%`) |
| **Typing time & corrections** | Median phrase typing time (`s`) and total corrections |
| **Effort rating** | Mean self-reported effort (`1` = very low, `5` = very high) |
| **Dispatch delay (ms)** | Median & 95th percentile (**Type-7 linear interpolation**) from **capture arrival → action dispatch** |
| **Display latency note** | Dispatch delay excludes monitor refresh/presentation time and is **not** end-to-end display latency |
| **Paired comparisons** | Computed strictly on participants who completed both `A_camera_only` and `B_marker_sleeves`; missing pairs reported separately |

---

## How to Generate Actual Results

```powershell
$Python = (Resolve-Path -LiteralPath '.\.venv\Scripts\python.exe').Path
& $Python .\scripts\analyze_trials.py .\evidence\trial-template.csv
```

When consented human trials are recorded into a completed copy of `evidence/trial-template.csv`, update this document directly with the analyzer output, observed uncertainty / variance, and any comfort-vs-speed trade-off noted by participants.
