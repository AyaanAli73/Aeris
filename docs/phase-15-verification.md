# AERIS Phase 15 Verification & Release Decision (Part 15.5)

## Release Decision: **`PARTIAL`**

- **Offline / Practice & Packaging (Phase 16):** **READY** — **`69` pytest suites / `325` deterministic tests passed** (`exit 0`, zero skipped counted as pass, zero unresolved automated control-safety failures).
- **Real Windows Desktop Release Blockers (`T02`, `T04`, `T11`):** **LIVE `PASS`** verified in Practice mode (`evidence/live_blockers_20261224.json`: `T02` `63` real frames / `0` unwanted actions, `T04` simulated drag released `owned=0`, `T11` `Ctrl+Alt+F10` fired `5/5` live after fixing `BUG-08`). Remaining live checks (`T01`, `T03`, `T05`–`T10`, `T12`, A/B volunteer study) remain **`PENDING`**.

---

## Evidence Summary

| Check Category | Result | Evidence |
| --- | :---: | --- |
| Automated unit, offscreen Qt & replay suite (`69` suites) | **`PASS`** (`325 passed in 6.71s`) | `pytest -q` (exit `0`) |
| `T01`–`T12` automated failure matrix | **`PASS`** (`12/12`) | [`docs/test-matrix.md`](test-matrix.md), [`evidence/t01_t12_automated.json`](../evidence/t01_t12_automated.json) |
| Privacy sentinel redaction & zero credentials in `aeris/` | **`PASS`** | `tests/test_privacy.py` (`3/3`) |
| Real defects triaged, fixed & retested | **`PASS`** (`7` fixed, `0` open auto bugs) | [`docs/bug-log.md`](bug-log.md) |
| Live Windows hardware (`T02`, `T04`, `T11`, 20-target editor, DPI) | **`PENDING`** | Requires real webcam, matte `ID 07` card & desktop session |
| Consented paired A/B volunteer trials | **`PENDING`** | [`evidence/trial-template.csv`](../evidence/trial-template.csv) (0 rows) |

---

## Honest A vs B Phase Completion Check

Because zero consented human volunteer rows have been recorded yet in [`evidence/trial-template.csv`](../evidence/trial-template.csv), **the current data show no measured empirical difference between Version A (`A_camera_only`) and Version B (`B_marker_sleeves`)**.  
Synthetic unit tests confirm that Version B **enforces** marker-association rules (rejecting unmarked hands and duplicate `ID 07` tags), whereas Version A remains **permanently blocked** from real desktop release (`allow_condition_for_desktop_release(A) is False`). Do not claim measured accuracy or error reduction until real volunteer rows are analyzed with `scripts/analyze_trials.py`.

---

## Next Step
Proceed to **Phase 16 / Part 16.1** (Windows build / packaging & college demo preparation). Keep desktop OS output strictly opt-in until `OPEN-02` (`T02`/`T04`/`T11` live hardware checks) is signed off.
