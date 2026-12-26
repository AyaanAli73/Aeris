# AERIS Defect & Fix Log (Phase 15 Part 15.5)

Sorted by **control-safety impact** (wrong-hand clicks, stuck drags, Stop/recovery, then UI/storage/tooling). Every entry below documents a real defect actually reproduced and fixed during development — zero fabricated entries.

> **Release Gate Rule:** Any unresolved **wrong-hand click**, **stuck drag**, or **failed Stop** blocks real Windows desktop release.

---

## Resolved Defects (Verified by Automated Regression Suite)

| ID | Severity | Module(s) | Reproduction / Root Cause | Expected vs. Actual | Fix & Retest | Status |
| :---: | :---: | --- | --- | --- | --- | :---: |
| **BUG-01** | High (Safety) | `aeris/control/gestures.py` | Missing frame immediately after epoch change in `_invalid_result()` cleared `awaiting_open_release`. | Expected: held pinch remains blocked until clean open hand. Actual: flag cleared early. | Preserved `self._hysteresis.awaiting_open_release` on invalid frames. Retested in `test_point_pinch.py` / `test_regressions.py`. | **FIXED (Auto PASS)** |
| **BUG-02** | High (Safety) | `aeris/control/scroll_pause.py` | `_execute_pause()` incremented `pause_event_count` even when already in `PAUSED`. | Expected: pause fires once per dwell. Actual: counter incremented repeatedly. | Guarded with `already_paused` check. Retested in `test_scroll_pause.py`. | **FIXED (Auto PASS)** |
| **BUG-03** | Medium (UX/Recovery) | `aeris/ui/gesture_editor.py` | `_refresh_list()` called `clear()`, wiping `currentRow` after a blocked `Accept` attempt so the user could not re-accept after fixing evaluation. | Expected: previously selected binding stays selected. Actual: selection reset to `-1`. | Preserved selected `binding_id` across `_refresh_list()`. Retested in `test_custom_persistence.py` (`3/3`). | **FIXED (Auto PASS)** |
| **BUG-04** | Medium (Safety/UX) | `aeris/ui/model_viewer.py` | Clicking `Stop` replaced `note_label`, and `Reset` did not restore the relative-depth disclaimer. | Expected: `Reset` restores clean disclaimer text. Actual: stale `"stopped"` message remained. | Restored relative-depth disclaimer in `reset_view()`. Retested in `test_zoom_recovery.py`. | **FIXED (Auto PASS)** |
| **BUG-05** | Medium (Bindings) | `aeris/ui/gesture_editor.py` | PySide6 `QComboBox.currentData()` returned plain `str` instead of `SessionMode` enum, failing binding lookup. | Expected: enum `SessionMode`. Actual: `str` mismatch. | Added `_current_mode()` conversion helper. Retested in `test_bindings.py`. | **FIXED (Auto PASS)** |
| **BUG-06** | Medium (Layout) | `aeris/ui/keyboard.py` & `scripts/live_keyboard_demo.py` | Top bar pushed window width to `1834 px` (> `1366 px` screen width); `setPlainText()` reset cursor to `0`. | Expected: fits `1366 × 768` and appends at cursor end. Actual: horizontal overflow & wrong caret position. | Stacked labels with `wordWrap=True`, connected `cursorPositionChanged`, moved cursor to `End`. Retested in `test_keyboard_layout.py` & `test_draft.py`. | **FIXED (Auto PASS)** |
| **BUG-07** | Low (Test/Isolation) | `aeris/control/hand_lock.py`, `aeris/outputs/practice.py` | Non-unique edit anchors during Part `13.4` / `15.3` duplicated a helper block; immediately detected and deduplicated before final tests passed. | Expected: single definition. Actual: duplicate definition caught immediately. | Removed duplicates, fixed `AssociationStatus.MATCHED` / `max_wrist_score` / `Enum` import. Retested in `test_two_hand_zoom.py` & `test_ab_protocol.py`. | **FIXED (Auto PASS)** |
| **BUG-08** | **High (Live Stop)** | `scripts/live_safety_check.py` | Live Windows `T11` test: `import ctypes` without `from ctypes import wintypes` raised `AttributeError` inside `nativeEventFilter`, silently swallowed by bare `except Exception: pass`. (`aeris/ui/dashboard.py` was already unaffected.) | Expected: `Ctrl+Alt+F10` fires `STOPPED`. Actual: hotkey registered (`0x4003, 0x79`) but ignored. | Imported `wintypes`, used `ctypes.cast(..., POINTER(wintypes.MSG))`, removed bare `except`, added stdout `[HOTKEY]`/`[T11]`/`[SUMMARY]` logging. **Live Windows retest fired 4/4 (`epoch 1->4`, `failed=[]`, exit `0`).** | **FIXED (Live PASS)** |

---

## Unresolved Open Items / Non-Automated Gates

| ID | Category | Impact | Description | Blocking? |
| :---: | --- | --- | --- | :---: |
| **OPEN-01** | Core Gap | Low | **RESOLVED (Part 6.4):** Completed `smooth_axis`, `clamp_alpha`, `last_timestamp_s`, `PointerFilter.sync_context(...)` reset, live `500 → 540` preview in `ComfortSettingsPanel`, and `tests/test_filter.py` (`3/3` passed). | Closed |
| **OPEN-02** | Live Hardware | Low (Follow-up) | **Blockers `T02`, `T04`, `T11` LIVE `PASS`** (`evidence/live_blockers_20261224.json`: `T02` `63` frames/`0` unwanted, `T04` released `owned=0`, `T11` `Ctrl+Alt+F10` fired 5/5 live). Remaining live checks (`T01`/`T03`/`T05`–`T10`/`T12` + watchdog stall) still pending. | Practice/Blockers Cleared |
| **OPEN-03** | Live Study | Medium | Consented paired human **A vs B** volunteer data rows (`evidence/trial-template.csv`) not yet collected — **cannot claim wristband benefit over camera-only yet**. | Blocks performance claim (not packaging) |
| **OPEN-04** | Optional Media/3D/AI | Low | Live `QtMediaBackend` clip decoding, `QWebEngineView` GPU check, live Hindi/Hinglish Whisper, and live authorized Gemini request remain untested. | Optional — not core blocker |
