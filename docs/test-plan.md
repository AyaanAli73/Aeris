# AERIS Test Plan & Inventory (Phase 15 Part 15.1)

> **Important:** Automated `pytest` results verify deterministic logic, offscreen Qt UI, fake adapters, and synthetic fixtures **without a webcam or network**. They are **never** substituted for live Windows hardware or consented human volunteer trial measurements. **No skipped test is counted as PASS.**

---

## 1. Reusable Test Harness (`tests/fixtures/synthetic_streams.py`)

| Fixture | Purpose |
| --- | --- |
| `FakeMonotonicClock` | Deterministic monotonic clock (`now_s`, `now_ms`, `advance`) with zero `time.sleep` |
| `SyntheticDetectorStream` | Replayable `(epoch, sequence, timestamp_s, hands, markers)` frame generator |
| `make_hand_at` / `make_marker` | Valid 21-landmark `HandObservation` and square `MarkerObservation` builders |
| `RecordingActionAdapter` | Records ordered action sequences and button ownership transitions |

---

## 2. How to Run

```powershell
$Python = (Resolve-Path -LiteralPath '.\.venv\Scripts\python.exe').Path

# Targeted Phase 15.1 regression suite
& $Python -m pytest .\tests\test_regressions.py -v

# Full offline automated suite (66 suites, zero webcam/network required)
& $Python -m pytest -q
```

---

## 3. Automated Suite Inventory (66 Suites)

- **Phase 01 (Foundation):** `test_startup.py`
- **Phase 02 (Dashboard & Camera):** `test_dashboard.py`, `test_camera_selection.py`, `test_capture_worker.py`, `test_camera_lifecycle.py`, `test_practice.py`
- **Phase 03 (MediaPipe Hand Tracking):** `test_model_loader.py`, `test_landmarks.py`, `test_landmark_overlay.py`, `test_coordinates.py`, `test_vision_freshness.py`
- **Phase 04 (Markers & Sleeves):** `test_markers.py`, `test_wearable_setup.py`, `test_marker.py`, `test_sleeve_colours.py`, `test_marker_robustness.py`
- **Phase 05 (Control-Hand Lock):** `test_frame_fusion.py`, `test_wrist_score.py`, `test_association.py`, `test_lock_history.py`, `test_crossing.py`
- **Phase 06 (Profiles & Calibration — 5/5):** `test_profile.py`, `test_reach.py`, `test_cursor_mapping.py`, `test_filter.py`, `test_pinch_calibration.py`
- **Phase 07 (Pause, Stop & Recovery):** `test_session.py`, `test_hotkey.py`, `test_watchdog.py`, `test_release.py`, `test_resume.py`
- **Phase 08 (Mouse & Guarded Desktop Output):** `test_point_pinch.py`, `test_click_cycle.py`, `test_drag_cycle.py`, `test_scroll_pause.py`, `test_dispatch.py`
- **Phase 09 (Virtual Keyboard):** `test_keyboard_layout.py`, `test_key_select.py`, `test_dwell.py`, `test_draft.py`, `test_insert.py`
- **Phase 10 (Slides & Air Canvas):** `test_slides.py`, `test_swipe.py`, `test_strokes.py`, `test_canvas_history.py`, `test_canvas_export.py`
- **Phase 11 (Optional Voice & Gemini Proxy):** `test_speech.py`, `test_voice_commands.py`, `test_crop_review.py`, `test_gemini_client.py`, `test_ai_isolation.py`
- **Phase 12 (Optional Custom Static Poses):** `test_bindings.py`, `test_samples.py`, `test_pose_features.py`, `test_pose_classifier.py`, `test_custom_persistence.py`
- **Phase 13 (Optional Media & 3D Viewer):** `test_media.py`, `test_viewer_messages.py`, `test_viewer_gestures.py`, `test_two_hand_zoom.py`, `test_zoom_recovery.py`
- **Phase 14 (Onboarding, Overlay, Comfort, Storage, Privacy):** `test_onboarding.py`, `test_overlay.py`, `test_accessibility.py`, `test_storage.py`, `test_privacy.py`
- **Phase 15 (Integrated Regressions):** `test_regressions.py`

---

## 4. Core & Extension Test Matrix (T01–T12)

| ID | Scenario | Automated Status | Live Windows / Hardware Status |
| :---: | --- | :---: | :---: |
| **T01** | Safe startup `Paused`, zero devices/OS output | `PASS` | `PENDING` (clean-laptop check) |
| **T02** | Camera deny, disconnect, stop/restart 3× | `PASS` (fake) | `PENDING` (real webcam) |
| **T03** | Same-frame hand + marker fusion & stale epoch rejection | `PASS` | `PENDING` |
| **T04** | Distractor hand & 10-trial crossing (wristband `ID 07`) | `PASS` (synthetic) | `PENDING` (volunteer A/B study) |
| **T05** | Reach & pinch calibration; camera change invalidates | `PASS` | `PENDING` (seated reach trial) |
| **T06** | Frozen camera watchdog, `Ctrl+Alt+F10` Stop & input release | `PASS` (fake) | `PENDING` (real OS hotkey) |
| **T07** | Resume dwell blocks active pinch & bumps epoch | `PASS` | `PENDING` |
| **T08** | Click, double-click, drag/drop & scroll/open-palm pause | `PASS` (fake) | `PENDING` (20-target blank editor) |
| **T09** | Keyboard layout, dwell, Unicode draft & guarded Insert | `PASS` (fake) | `PENDING` (focus-switch plain text) |
| **T10** | Slides swipe, laser/pen, Undo/Redo & atomic PNG export | `PASS` (offscreen) | `PENDING` (live demo) |
| **T11** | Optional Voice (En/Hi), Crop Review & Gemini isolation | `PASS` (fake) | `PENDING` (live mic & authorized key) |
| **T12** | Optional Custom Poses, Media (`affects_system_volume=False`), 3D & Privacy | `PASS` (fake) | `PENDING` (live clip, GPU & `ID 23`) |

---

## 5. Known Gaps / Deferred Items

- Any unresolved wrong-hand click, stuck drag, or failed emergency Stop blocks real desktop release.
