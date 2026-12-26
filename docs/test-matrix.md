# AERIS Failure-Case Matrix (T01–T12, Phase 15 Part 15.2)

> **Release Gate Rule:** If **T02** (unmarked hand), **T04** (stuck drag on loss), or **T11** (frozen camera / Stop) ever fails, **real desktop release is blocked** until fixed and retested.

| ID | Failure Case | Procedure | Expected Result | Automated Test | Evidence ID | Auto Status | Live Windows / Webcam |
| :---: | --- | --- | --- | --- | :---: | :---: | :---: |
| **T01** | Deny camera access | Deny webcam in `SetupWizard` | No device opened; clear error; `Retry` works | `test_t01_deny_camera_access_blocks_open_and_allows_retry` | `EV-T01-AUTO` / `EV-UI-LIVE` | **`PASS`** | **`PASS` (wizard UI live; real webcam 3-cycle pending)** |
| **T02** | Unmarked hand *(blocker)* | Present valid hand without `ID 07` | Rejected (`no_marker`, `allow_action=False`) | `test_t02_unmarked_hand_rejected` | `EV-T02-AUTO` / `EV-T02-LIVE` | **`PASS`** | **`PASS` (`63` live frames, `0` unwanted)** |
| **T03** | Crossing / duplicate `ID 07` | Present two `ID 07` tags on crossing hands | Rejected (`duplicate_marker_id_7`) | `test_t03_crossing_and_duplicate_id07_rejected` | `EV-T03-AUTO` | **`PASS`** | `PENDING` |
| **T04** | Loss during active drag *(blocker)* | Start `450 ms` drag, drop lock mid-drag | Single `up` release; zero stuck drag | `test_t04_loss_during_drag_releases_button_once` | `EV-T04-AUTO` / `EV-T04-LIVE` | **`PASS`** | **`PASS` (live simulated drag released, `owned=0`)** |
| **T05** | Long held pinch | Hold pinch across 14 frames | Never emits repeated clicks | `test_t05_long_held_pinch_does_not_repeat_click` | `EV-T05-AUTO` | **`PASS`** | `PENDING` |
| **T06** | Coloured distractor | Max HSV sleeve score without `ID 07` | Rejected; colour alone never activates lock | `test_t06_coloured_distractor_without_id07_never_activates_lock` | `EV-T06-AUTO` | **`PASS`** | `PENDING` |
| **T07** | Repeated dwell letters | Dwell on `"o"` twice (for `"book"`) | Requires exit-before-repeat latch | `test_t07_repeated_dwell_letters_require_exit_latch` | `EV-T07-AUTO` | **`PASS`** | `PENDING` |
| **T08** | Changed editor before Insert | Switch `hwnd` / PID before `Insert` | Blocked; draft preserved safely | `test_t08_changed_target_editor_blocks_insert` | `EV-T08-AUTO` | **`PASS`** | `PENDING` |
| **T09** | Drawing stroke vs slide swipe | Pinch & move in `Draw` mode | `slide_change_blocked=True` | `test_t09_draw_stroke_never_changes_slides` | `EV-T09-AUTO` | **`PASS`** | `PENDING` |
| **T10** | Cancel AI mid-request | Disable cloud after approving crop token | Approval immediately invalidated | `test_t10_cancel_ai_invalidates_pending_approval` | `EV-T10-AUTO` | **`PASS`** | `PENDING` (no live key) |
| **T11** | Frozen camera / Stop *(blocker)* | Stall `>750 ms`, trigger `STOP` | Enters `Lost` then `Stopped`; bumps epoch | `test_t11_frozen_camera_watchdog_and_emergency_stop` | `EV-T11-AUTO` / `EV-T11-LIVE` | **`PASS`** | **`PASS` (Stop hotkey `Ctrl+Alt+F10` 4/4 live; watchdog stall live pending)** |
| **T12** | Restart while pinching | `RESTART` from `Stopped` while pinching | Returns `Paused`; blocks auto-resume/click | `test_t12_restart_while_pinching_cannot_resume_or_click` | `EV-T12-AUTO` | **`PASS`** | `PENDING` |

Redacted automated evidence summary: [`evidence/t01_t12_automated.json`](../evidence/t01_t12_automated.json) (non-content counts & status only).
