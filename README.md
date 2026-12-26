<div align="center">

# AERIS — Touchless Computer Control for Windows

**A webcam-based hand gesture interface for Windows 11 with a passive printed wrist marker (`ID 07`), colour-coded finger sleeves, and offline-first safety controls.**

![Platform](https://img.shields.io/badge/Platform-Windows%2011%20x64-0F172A?style=flat-square&logo=windows)
![Python](https://img.shields.io/badge/Python-3.14.4%20x64%20(tested)%20%7C%203.11%20target-14B8A6?style=flat-square&logo=python&logoColor=white)
![UI](https://img.shields.io/badge/UI-PySide6%206.12-0F172A?style=flat-square)
![Vision](https://img.shields.io/badge/Vision-MediaPipe%20Tasks%20%2B%20OpenCV%20ArUco-14B8A6?style=flat-square)
![Tests](https://img.shields.io/badge/Automated%20Tests-328%20Passing-10B981?style=flat-square)
![Mode](https://img.shields.io/badge/Default%20Mode-Offline%20%26%20Paused-F59E0B?style=flat-square)

> **Suggested Title:** *AERIS, a webcam-based hand gesture interface for Windows with wearable markers and optional voice assistance*
>
> **Status:** **ALL Phases 01–15 (`75 / 75` parts: `60 / 65` core + `15 / 15` optional) implemented & unit-tested** (`328 passed`). Live Windows/webcam/mic/Gemini/media/GPU/volunteer trials and Phase 16 packaging/demo remain planned or pending.

</div>

---

## First-Demo Goal

Select one marked hand, click one target in a practice window, then pause control.

---

## Table of Contents

- [Why AERIS Exists (Problem Statement)](#why-aeris-exists-problem-statement)
- [Real-World Use Cases](#real-world-use-cases)
- [How It Works (Wearable & Architecture)](#how-it-works-wearable--architecture)
- [Roadmap Progress — 16 Phases / 80 Parts](#roadmap-progress--16-phases--80-parts)
- [What Is Built Today vs. What Is Coming Next](#what-is-built-today-vs-what-is-coming-next)
- [Quick Start (Windows PowerShell)](#quick-start-windows-powershell)
- [Project Structure](#project-structure)
- [Verified Tech Stack & Credits](#verified-tech-stack--credits)
- [Safety, Privacy & Control Rules](#safety-privacy--control-rules)
- [Known Limitations & Honest Status](#known-limitations-honest-status)
- [Documentation & Printable Marker Kit](#documentation--printable-marker-kit)

---

## Why AERIS Exists (Problem Statement)

Standard webcam hand trackers break down when **more than one hand enters the frame**. If a classmate walks past or waves beside a presenter, a naive tracker can jump onto the wrong hand and trigger unintended pointer moves or clicks.

**AERIS solves that failure mode** with three passive, low-cost, offline-first cues:
1. **Printed ArUco wrist marker (`ID 07`, `DICT_4X4_50`)** — the primary visual cue that binds control to one intended wrist track (`ID 23` is reserved for an optional second hand).
2. **Matte coloured finger sleeves** — lime-green on the index finger (landmark `8`) and blue on the thumb (landmark `4`), sampled locally near each fingertip as **supporting evidence only** (colour alone can *never* activate the lock).
3. **Fail-closed temporal control lock** — starts **Paused**, requires an uninterrupted clear match (`400 ms` trial hold), rejects ties/duplicates/stale frames, and immediately enters **Lost** (releasing inputs) whenever tracking becomes uncertain.

> **Important:** Printed marker IDs (`07` / `23`) are visual selection cues for a control track — they **cannot authenticate a person's identity** or replace Windows sign-in.

---

## Real-World Use Cases

| User | Task | What a Successful Attempt Looks Like |
| --- | --- | --- |
| **Teacher / Presenter** | Point at a diagram, circle a label, and advance slides away from the desk | Drawing a circle does **not** accidentally change slides |
| **Student** | Type a short draft on the air keyboard and fix a typo | Final text inserts **once** into the verified destination editor |
| **Home / Accessibility User** | Pause a video or adjust volume comfortably from a chair | Another person passing behind the webcam has **zero** control |

### Initial Core Scope
- **Displays:** One primary display (`1366 × 768` default, `960 × 600` minimum dashboard size)
- **Hands:** One active control hand (`ID 07`); all other visible hands are distractors (`ID 23` reserved for future dual-hand zoom)
- **Window:** One local practice window before enabling any Windows OS input

---

## How It Works (Wearable & Architecture)

### Passive Wearable (No Batteries, No Radio, No Microcontroller)

| Component | Physical Setup | Role in Pipeline |
| --- | --- | --- |
| **Wristband** | Flat matte white card carrying **ArUco `ID 07`** (`40 mm` black square + `8 mm` white margin) | Primary cue associating one MediaPipe hand with the active control track |
| **Index sleeve** | Matte **lime-green** patch (joints left visible) | Supporting HSV colour evidence near landmark `8` |
| **Thumb sleeve** | Matte **blue** patch (joints left visible) | Supporting HSV colour evidence near landmark `4` |
| **Webcam** | Standard laptop/USB webcam in normal room light | Captures unmirrored analysis frames processed in memory only |

### Local Data Flow (Off the UI Thread)

```mermaid
flowchart LR
    A["Webcam (User-Approved)"] --> B["CaptureWorker\n(epoch + seq + monotonic time)"]
    B --> C["Capacity-1 Frame Mailbox\n(unmirrored BGR copy)"]
    C --> D["MediaPipe Hand Landmarker\n(21 landmarks, VIDEO mode)"]
    C --> E["OpenCV ArUco DICT_4X4_50\n(ID 07 / ID 23, corners)"]
    D --> F["Same-Frame Fusion\n(match epoch, seq, size, time)"]
    E --> F
    C -. "near-tip ROI only" .-> G["Local HSV Sleeve Evidence"]
    G -. "supplemental bonus" .-> H["HandLockTracker\n(wrist score + 400 ms hold)"]
    F --> H
    H --> I["Calibration & Mapping\n(ReachRange → PracticeRect)"]
    I --> J["Practice Window & Dashboard\n(Always starts Paused)"]
```

**Why keep analysis unmirrored?**  
Both ArUco decoding and MediaPipe landmarks run on the **original unmirrored frame**. Horizontal mirroring is applied **strictly once** at display rendering and cursor mapping so left/right motion stays natural without breaking marker decoding or double-flipping.

---

## Roadmap Progress — 16 Phases / 80 Parts

AERIS follows an 8-week, 16-phase build roadmap (65 **Core** parts + 15 **Optional** parts):

| Phase | Title | Route | Week | Automated Code & Tests | Hardware / Manual | Status |
| :---: | --- | :---: | :---: | :---: | :---: | --- |
| **01** | Project and Python setup | Core | W1 | `5/5` (`1.1`–`1.5`) | Second-laptop check pending | **Done (Automated)** |
| **02** | Dashboard and webcam | Core | W1 | `5/5` (`2.1`–`2.5`) | Physical 3-cycle webcam & screenshot pending | **Done (Automated)** |
| **03** | MediaPipe hand tracking | Core | W2 | `5/5` (`3.1`–`3.5`) | Live fingertip & FPS check pending | **Done (Automated)** |
| **04** | Finger sleeves and wrist marker | Core | W2 | `5/5` (`4.1`–`4.5`) | Print/measure `40 mm` card & light trial pending | **Done (Automated)** |
| **05** | Select the control hand | Core | W2 | `5/5` (`5.1`–`5.5`) | 10-trial volunteer crossing test pending | **Done (Automated)** |
| **06** | Calibration and cursor movement | Core | W3 | `5/5` (`6.1`–`6.5`) | Seated reach & live smoothing comfort pending | **Done (Automated)** |
| **07** | Pause, stop and recovery | Core | W3 | `5/5` (`7.1`–`7.5`) | Real hotkey, stall delay & resume dwell pending | **Done (Automated)** |
| **08** | Mouse and desktop controls | Core | W4 | `5/5` (`8.1`–`8.5`) | 20-target & drag-lost Windows editor test pending | **Done (Automated)** |
| **09** | Virtual keyboard and typing | Core | W5 | `5/5` (`9.1`–`9.5`) | Live focus-switch plain-text editor test pending | **Done (Automated)** |
| **10** | Presentation and Air Canvas | Core | W6 | `5/5` (`10.1`–`10.5`) | Live circle/undo/swipe demo pending | **Done (Automated)** |
| **11** | Voice (Whisper) and Gemini API | Optional | Extra | `5/5` (`11.1`–`11.5`) | Live mic & authorized Gemini call pending | **Done (Automated)** |
| **12** | Train custom static gestures | Optional | Extra | `5/5` (`12.1`–`12.5`) | Live multi-angle capture & eval pending | **Done (Automated)** |
| **13** | Media and 3D viewer (`ID 23`) | Optional | Extra | `5/5` (`13.1`–`13.5`) | Live clip, GPU WebEngine & `ID 23` trial pending | **Done (Automated)** |
| **14** | Interface, profiles and privacy | Core | W7 | `5/5` (`14.1`–`14.5`) | Live walkthrough, DPI & `%LOCALAPPDATA%` check pending | **Done (Automated)** |
| **15** | Testing, A/B study & bug fixes | Core | W8 | `5/5` (`15.1`–`15.5`) | Live T01–T12 & volunteer A/B data pending (`PARTIAL`) | **Done (Automated)** |
| **16** | Windows build & college demo | Core | W8 | `0/5` | — | **Planned** |

**Summary:** **`75 / 80` parts implemented & passing automated tests** (`60 / 65` core + `15 / 15` optional — **100% of Phases 01–15 complete**; **`16.1`** packaging/demo is next).

---

## What Is Built Today vs. What Is Coming Next

### Implemented & Verified Today (Automated Suite: `328 passed`)
- **Phase 01 — Foundation & Safe Startup**
  - Strict immutable settings (`aeris/config.py`), `config.example.json`, safe whole-document fallback on malformed/unsafe configs, zero heavy imports on startup, CLI check (`python -m aeris`).
  - Verified `.venv`, `requirements.txt`, `requirements-lock.txt`, and `scripts/check_dependencies.py` (`9/9` checks passed including synthetic ArUco `ID 07`).
- **Phase 02 — Dashboard, Camera Selection & Lifecycle**
  - Responsive PySide6 `AerisDashboard` (`960 × 600` min, `1366 × 768` default) with left navigation rail (`Overview`, `Calibration`, `Gestures`, `Keyboard`, `Settings`), persistent camera status badge, and permanently visible **Stop** button.
  - Lazy-importing `OpenCVCameraProvider` + `FakeCameraProvider` with distinct `NO_DEVICE`, `ACCESS_DENIED`, `BUSY`, and `OPEN_FAILED` messages + **Retry**.
  - Single-owner `CaptureWorker` thread with capacity-1 `LatestFrameMailbox`, monotonic `FrameClock`, cooperative cancellation, recoverable `STOPPING` state, and session epoch isolation.
  - `PreviewWidget` (aspect-fit letterboxing, display-only mirror preserving source BGR frame) and `PracticeWindow` with 5 clickable targets (`TL`, `TR`, `C`, `BL`, `BR`), hit/miss counters, non-colour cues, and **Reset**.
- **Phase 03 — MediaPipe Hand Tracking**
  - Official local `hand_landmarker.task` (`float16`, v1, `7.46 MB`, SHA-256 verified) with cwd-independent and frozen-build (`_MEIPASS`) loader (`aeris/vision/model_loader.py`).
  - `VIDEO`-mode `HandLandmarkDetector` enforcing strictly increasing millisecond timestamps, `num_hands=2`, strict 21-point validation, and epoch-boundary recreation.
  - Separate 21-point skeleton overlay pass (23 connections, labels `0, 4, 8, 12`, `16`/`20` retained), centralised `CoordinateTransform` (inverse transform + `1e-6` round-trip tolerance), and `(epoch, sequence)`-keyed `VisionResultMailbox` with stale timeout.
- **Phase 04 — Printable Markers & Local Sleeve Sampling**
  - `scripts/make_markers.py` exports reproducible 300 DPI `DICT_4X4_50` cards (`ID 07` and `ID 23` at `30 mm` & `40 mm`) plus A4 print sheet with `50 mm` reference bar in `assets/markers/`.
  - `MarkerDetector` (unmirrored frame, corner-averaged centroid, duplicate ambiguity preservation, unexpected-ID rejection).
  - `SleeveColourSampler` & `score_hand_sleeves` (clipped near-tip HSV ROIs, circular hue wraparound, numeric ranges only — zero photos saved, background blobs ignored).
  - `WearableSetupPanel` & `ColourCalibrationPanel` with explicit non-substitution rule (colour alone never activates lock).
- **Phase 05 — Control-Hand Selection & Crossing Safety**
  - `FrameFusionBuffer` & `fuse_frame_results` (strictly matches `epoch`, `sequence`, size, and timestamp; never inherits missing observations).
  - Source-pixel wrist score: `distance(marker_center, wrist_0) / distance(lm_5, lm_17)` with scaling invariance and tiny-palm rejection.
  - Order-independent `select_control_hand()` (checks `ID 07` first, duplicate rejection, runner-up margin `0.20`, continuity-conflict protection, bounded supplemental sleeve bonus).
  - Temporal `HandLockTracker` (`400 ms` hold → `Ready`, never direct `Active`; immediate `Lost` + gesture reset on ambiguity/staleness) and fail-closed `InertPracticeEventSink` with 10-trial synthetic distraction replay (`0/10` unwanted actions).
- **Phase 06 (5/5) — Profiles, Reach, Smoothing & Pinch Calibration**
  - SQLite `ProfileStore` (preferences only — no active session stored; rejects unsupported marker IDs instead of silently migrating; marks calibration stale on camera/resolution change).
  - 5-point `ReachCalibrationSession` + `ReachWizardPanel` (median outlier rejection, narrow/inverted/lost-lock guards, cancel preserves prior calibration).
  - Pure `map_reach_to_practice()` (`clamp((x - min)/(max - min), 0, 1)` scaled to last pixel index, single-pass mirror, internal practice reticle only).
  - `PinchCalibrationSession` + atomic `ProfileStore.save_pinch_thresholds()` (`close < release`, non-overlapping open/closed distributions, safe additive DB migration).
  - Exponential smoothing (`smooth_axis`, `clamp_alpha`, `ExponentialFilter` with `0.35` default weight: `500 → 540` gives `514.0`) + separate `DeadZoneFilter` + `PointerFilter.sync_context(...)` auto-reset on lock loss, profile switch, resolution change, or resume (`aeris/control/filters.py`), plus live step-response preview in `ComfortSettingsPanel` (`aeris/ui/settings.py`).
- **Phase 07 — Pause, Stop & Recovery**
  - `ControlStateMachine` (`Paused → Searching → Ready → Active → Lost → Stopped`), epoch isolation, sequence guards, and `authorize_action()` gate (`ACTIVE`-only ordinary events).
  - Global emergency stop controller (`Ctrl + Alt + F10` via Win32 `RegisterHotKey` + fake backend) transitioning to `Stopped` with bumped epoch and queue cancellation.
  - Independent frozen-camera `FrameWatchdog` (`750 ms` trial timeout) + background `WatchdogTimer`, rejecting stale epochs/sequences and timestamp regressions.
  - Thread-safe `InputLedger` & `ActionCoordinator` tracking only AERIS-owned inputs, cancelling pending queues, and latching desktop output disabled on any failed release.
  - Deliberate `ResumeController` (`1.2 s` trial dwell, target exit resets progress, `Stopped` requires manual `RESTART`, fresh epoch & history reset on reactivation, active pinch cannot click on resume) and movable `ResumeOverlay` (`"Face the band towards the camera."` on `Lost`).
- **Phase 08 (5/5) — Mouse & Desktop Controls + Guarded Windows Output**
  - `ExponentialFilter` (`0.65 * prev + 0.35 * target`), `DeadZoneFilter`, `PointerFilter`, and `PinchHysteresis` (`aeris/control/filters.py`).
  - Side-effect-free `PointPinchRecognizer` & `ClickCycleDetector` (`aeris/control/gestures.py`): stable pointing pose gate, target latch, calibrated hysteresis (`0.22 / 0.35` trial defaults), separate left (thumb–index) / right (thumb–middle) click cycles, competing-pinch cancellation, drift & `450 ms` drag-threshold guards, deliberate double-click pairing, and mode-aware `PracticeClickDispatcher` (`aeris/outputs/practice.py`).
  - Hold-to-drag `DragController` (`aeris/control/drag.py`) wired to `InputLedger`: `450 ms` trial hold before single owned `mouse_down`, frozen entry target, movement while held, single `mouse_up` suppressing click on drop, safe cancel on target change/out-of-bounds/loss/epoch change, and dispatch/release error latching.
  - `ScrollPauseController` (`aeris/control/scroll_pause.py`) & `PauseProgressRing` (`aeris/ui/overlay.py`): two-finger vertical scroll with reach normalization, dead zone, accumulator, delta/step caps, click suppression, and `1.0 s` open-palm pause releasing active drags (never replacing physical Stop).
  - Guarded single standard-user `WindowsInputAdapter` (`aeris/outputs/windows_input.py`, documented Win32 `SendInput` via `ctypes`, `FakeNativeInputBackend` for tests, DPI-aware coordinate conversion, UAC/secure-desktop blocking) & central `ControlDispatcher` (`aeris/control/dispatcher.py`, opt-in only, replay/epoch/mode/target/hotkey/watchdog gates, cleanup releases always permitted).
- **Phase 09 (5/5) — Virtual Keyboard, Typing, Draft Editing & Guarded Insert**
  - `KeyboardDraftModel` & `VirtualKeyboardPanel` (`aeris/ui/keyboard.py`, styled in `aeris/ui/theme.py`): editable draft preview strictly above QWERTY/`123` keys, `Space`, `Back`, `Shift`, `Enter`, `123`/`ABC`, `Cancel`, `Insert`, `Undo`, `Copy Draft`, `Large Keys`, `Left-Handed Reach`, mutually exclusive `Dwell Mode` toggle + adjustable `850 ms` spinbox, border + enlarged-letter hover highlight (`20 px`), painted in-key dwell progress ring, target label & blocked-insert feedback (`windows_output_enabled=False`).
  - Pure `KeySelector` & `hit_test_key` (`aeris/control/key_selection.py`): freezes key ID, position, epoch & `layout_version` on pinch entry, commits **one** character on valid release (`block_click_through=True`), and cancels on adjacent key, drift, resize/layout change, lock loss, mode switch, Stop, or hide.
  - Pure `DwellSelector` (`aeris/control/dwell.py`): monotonic `850 ms` trial dwell (adjustable `250–3000 ms`), exit-before-repeat latching (typing `"book"` requires two separate `O` selections), pinch conflict suppression, mode/epoch/layout guards, and zero `time.sleep` usage.
  - Pure ephemeral `DraftEditor` (`aeris/services/draft.py`): caret-aware editing, shift-once, Unicode code-point `Back` (Roman Hindi + English + punctuation + numbers), `Enter` newline, bounded draft length (`2000` chars) & bounded undo stack (`100` entries), `selection_id` deduplication, and Undo recovery after `Cancel`.
  - Guarded `TextInsertService` (`aeris/outputs/text_insert.py`): practice-first single-use confirmation Insert, strict external window + field revalidation (`hwnd`, `process_id`, `window_class`, `field_id` — never title-only), blocks password/payment/sensitive/unknown/elevated/secure targets, no auto-submit Enter, keeps draft & offers manual `Copy Draft` on any failure.
- **Phase 10 (5/5) — Offline Presentation Viewer, Swipe, Pointer, Pen, Canvas & PNG Export**
  - Three original local JSON slides (`aeris/assets/slides/slide_01..03.json`) + `SlideViewerPanel` (`aeris/ui/slides.py`): responsive 16:9 renderer, zero PowerPoint dependency, exclusive `Slides`/`Point`/`Draw` modes, physical + `DwellSelector` toolbar switching, `mode_generation` invalidating pending gestures on switch, slide counter (`Slide 1 / 3`), explicit Pause/Stop/Exit, and `Export PNG`.
  - Pure `SwipeDetector` (`aeris/control/swipe.py`): calibrated horizontal travel (`0.25` trial), `250–800 ms` elapsed window, vertical-drift & reversal guards, mirrored displayed-coordinate direction, settle latch (`200 ms`), clamped first/last navigation, and strict `Slides`-only gating.
  - Pure `PointerPenController` (`aeris/control/strokes.py`) & transparent `SlideOverlay` (`aeris/ui/slide_overlay.py`): isolated `Point` laser dot (zero strokes/clicks), pinch-delimited normalized `[0..1]` strokes per slide, closes at last valid point on tracking loss, blocks joining old strokes without a fresh pinch, and never changes slides in `Draw`/`Point`.
  - Pure `StrokeHistory` (`aeris/services/stroke_history.py`) & `AirCanvasPanel` (`aeris/ui/canvas.py`): document-scoped immutable snapshots, pen colour/thickness, segment hit-test eraser, bounded command Undo/Redo (new edit invalidates Redo), and confirmed Clear (Undo restores cleared strokes).
  - Safe PNG exporter (`aeris/services/canvas_export.py`): atomic `QImage` render + reopen verification, refuses writing inside source `aeris/assets/slides/`, overwrite confirmation, preserves strokes on cancel/error, external PowerPoint stays OFF.
- **Phase 11 (5/5, Optional) — Local Voice, Commands, Crop Review, Gemini Proxy & Isolation**
  - Isolated `SpeechSessionController` (`aeris/services/speech.py`, fake + lazy `LocalWhisperTranscriber`) & `VoiceControlPanel` (`aeris/ui/voice.py`): explicit `Start listening`/`Stop`, visible mic state, bounded capture (`10 s`), mic release in `finally`, `request_id` stale-result rejection, Hindi/English/Auto selector, editable transcript, `Discard`, zero background listening, zero saved audio, and zero network calls.
  - Pure `parse_local_voice_command` (`aeris/control/voice_commands.py`) & `ControlDispatcher.dispatch_voice_command` (`aeris/control/dispatcher.py`): exact English & Hindi/Hinglish local dictionary (`next slide`/`agli slide`, `prev slide`/`pichli slide`, `pause`/`ruko`, `undo`), rejects negations/similar/unknown/partial phrases for review, mode/epoch/dedup gated, `PAUSE` releases owned inputs without replacing physical `STOP`.
  - Explicit crop selection & review (`aeris/services/screen_selection.py`, `aeris/ui/review.py`): offline sample chart, DPI/bounds clipping (handles negative coords, rejects zero-size), SHA-256 payload consent invalidated on edit or monitor/window change, excludes full desktop/webcam/audio, single-use `Send once`, `Cancel` discards with zero requests.
  - Server-side backend proxy (`backend/ask.py`) & desktop `AskClient` (`aeris/services/ask.py`): `GEMINI_API_KEY` lives strictly server-side (verified absent across `aeris/`), HTTPS enforced remotely, constant-time backend auth, sliding-window rate limiter (`429`), PNG/2 MiB validation, duplicate-click dedup, non-blocking cancel, and minimal non-content audit logs.
  - AI isolation & late-reply protection (`aeris/control/session.py`, `aeris/services/ask.py`): immutable `AskRequestContext` (`session_id`, `approval_token`, `epoch`, `mode_generation`), discards stale replies after `STOP`, `MODE_SWITCH`, or newer requests, strips control chars (`sanitize_untrusted_reply`), zero dispatcher/clipboard/shell/OS-input capabilities.
- **Phase 12 (5/5, Optional) — Custom Static-Pose Gestures & Safe Persistence**
  - Allowlisted `GestureBindingRegistry` (`aeris/services/gesture_bindings.py`) & keyboard-accessible `GestureEditorPanel` (`aeris/ui/gesture_editor.py`): protects `Pause`/`Stop`/`Ctrl+Alt+F10`, rejects illegal actions/macros, warns clearly on duplicate names/bindings, keeps new bindings disabled until validated, and blocks action execution while training.
  - Pure numerical `SampleDatasetStore` (`aeris/services/sample_capture.py`): stores 21 finite landmarks & metadata only (zero photos/video), enforces lock + hand match + rate/count caps, cancels/deletes cleanly, requires disjoint session-level train/test splits isolated per profile, and prompts for angle variation & negatives.
  - Deterministic `extract_pose_features` (`aeris/control/pose_features.py`, schema `aeris_pose_v1`, fixed length `80`): wrist (`0`) origin, palm-width (`||lm[5] - lm[17]||`) normalization for landmarks `1..20` (`60`), guarded interior finger angles (`10`), and normalized pairwise fingertip distances (`10`); records `mirror_x` preference and rejects incomplete, non-finite, collapsed-palm, and zero-length bone inputs.
  - Pure NumPy nearest-neighbour trainer (`aeris/services/gesture_training.py`) & matcher/gate (`aeris/control/custom_pose.py`): trains strictly on disjoint train sessions (`score_is_probability=False`), rejects weak distances, ambiguous margins, negative poses, and reserved poses (**pointing**, **scroll**, **open-palm pause**), tunes thresholds from calibration data, reports raw held-out confusion counts, and enforces dwell + neutral rearm + binding/mode/lock/epoch guards (`CustomPoseDetector`).
  - Safe non-executable JSON persistence (`save_profile_bundle` / `load_profile_bundle`, schema `aeris_custom_bundle_v1`, zero `pickle`, atomic write): validates profile ID, `aeris_pose_v1` schema, model dimensions/finiteness, revalidates bindings on load, rejects duplicates & reserved actions, preserves selection across refresh, adds practice **Preview** (zero dispatch), **Accept** (blocked on false positives/confusing poses), **Retry**, **Disable**, **Delete**, and **Revert Defaults**, and always restores **Paused**.
- **Phase 13 (5/5, Optional) — Viewer-Local Media, Offline 3D Scene, One-Hand Move/Rotate, Two-Hand Zoom & Loss Recovery**
  - Pure `MediaActionController` (`aeris/control/media_actions.py`) & `MediaViewerPanel` (`aeris/ui/media.py`, lazy `QtMediaBackend` via installed `PySide6.QtMultimedia` + `FakeMediaBackend`): scoped strictly to `SessionMode.MEDIA`, one short pinch per Play/Pause toggle (carries across mode boundaries blocked), bounded `[0.0, 1.0]` viewer-local volume drag stopping immediately on release/loss/Stop/wrong-mode, clear load-error recovery, and `affects_system_volume=False` (never alters Windows system volume).
  - Self-contained offline 3D cube scene (`aeris/viewer/scene.html`, `scene.js`, strict CSP `connect-src 'none'`, zero external CDN/Three.js fetch) & `ModelViewerPanel` (`aeris/ui/model_viewer.py`, optional `QWebEngineView` + `FallbackCubeWidget`): narrow allowlisted message bridge (`set_tool`, `transform`, `set_transform`, `reset`, `resize`), finite-number/no-extra-keys validation, Rotate/Move/Zoom/Reset/Stop/`Rearm 2-Hand` controls, large one-hand zoom slider (`0.40x..3.00x`), relative-depth disclaimer, and exact reset restoration.
  - Pure `OneHandViewerController` (`aeris/control/viewer_gestures.py`): scoped strictly to `SessionMode.VIEWER_3D`, captures anchor hand position & pose at pinch entry (zero drift on hold, zero jump on new lock), bounded Rotate/Move conversion, clears on release/tool-change/loss/epoch/Stop, and never dispatches to desktop pointer or slides.
  - Pure `select_two_control_hands` (`aeris/control/hand_lock.py`) & `TwoHandZoomController` (`aeris/control/two_hands.py`): requires unique `ID 07` and `ID 23` on distinct wrists in the same current frame (`200 → 260 px` = `1.30×`), rejects zero/small baselines, unmarked second hands, same-wrist matches, ID swaps, and stale/reordered frames, clamps zoom `[0.4, 3.0]`, freezes immediately on loss/duplicate (`awaiting_rearm=True`) with zero jump on return, and supports explicit `rearm()` or one-hand slider fallback.

- **Phase 14 (5/5) — Setup Wizard, Status Strip, Comfort Settings, SQLite Storage & Privacy Controls**
  - `SetupWizard` (`aeris/ui/setup_wizard.py`) linked from `AerisDashboard.open_setup_wizard()` (`aeris/ui/dashboard.py`): guides `Welcome → Camera → Pair band → Calibration → Practice` with stable `WizardStep` IDs, `Back` (no extra worker spawned), `Retry`, and `Cancel` (saves nothing), hides unimplemented modes, invalidates calibration on camera change, gates Practice & Desktop opt-in separately, and saves accepted preferences to SQLite `ProfileStore` while keeping control **Paused**.
  - `StatusStripOverlay` (`aeris/ui/overlay.py`, styled in `aeris/ui/theme.py`): compact movable always-on-top tool strip visible when main window is minimised, pairing semantic colour with explicit text badges (`[PAUSED]`, `[ACTIVE]`, `[LOST]`, `[STALE]`, `[STOPPED]`), showing `"Face the band towards the camera."` on `Lost`, clearing green `Active` on loss/stale, sanitizing private draft/key/path strings, clamping position to display bounds, and keeping physical **`Stop`** reachable without a gesture.
  - `ComfortSettingsPanel` (`aeris/ui/settings.py`) & local `Esc` handling (`aeris/ui/keyboard.py`): validated per-profile smoothing, dwell, pinch thresholds, reach scale, hand preference, large keys, reduced animation, and mirror; applies changes only after **`Save`**, supports `Cancel`/`Esc`/`Revert Defaults`, logical `Tab`/`Shift+Tab` order, context-specific `Esc` help, and non-clinical disclaimer.
  - Versioned SQLite `AerisDatabase` (`aeris/services/database.py`, `schema_version=2`) & `ProfileStore` (`aeris/services/profiles.py`): separates `profiles`, `calibrations`, `gesture_bindings`, anonymized `trial_summaries`, and numerical `pose_samples` with `ON DELETE CASCADE`, v1→v2 additive migration, confirmation-gated delete/reset, backup, safe-default fallback on invalid fields, corruption preservation (`.corrupt.*.bak`), and zero restored active/action permission.
  - Independent `PrivacyPermissions` & allowlist `DiagnosticLog` (`aeris/services/diagnostics.py`) + `PrivacyControlPanel` (`aeris/ui/privacy.py`): separate OFF-by-default toggles for Camera, Microphone, Screen Crop, and Cloud; immediate release/revocation (mid-request cloud OFF invalidates pending approval); hidden-mode shortcut guard (`is_shortcut_allowed`); non-content timing/count/code export with zero drafts/transcripts/media/keys/paths; preview, atomic JSON export, delete logs, and `Disable All & Reset`.

- **Phase 15 (5/5) — Fixtures, T01–T12 Failure Matrix, A/B Protocol, Analyzer & Bug Sign-Off**
  - Added reusable `FakeMonotonicClock`, `SyntheticDetectorStream`, `make_hand_at`/`make_marker`, and `RecordingActionAdapter` (`tests/fixtures/synthetic_streams.py`), integrated cross-module replay tests (`tests/test_regressions.py`: fusion, stale epoch, duplicate ID, exact `499 ms`/`500 ms` dwell boundary, single owned-input release on tracking loss, resume-during-pinch block, two-hand freeze, cross-mode isolation), and full **69-suite** / **T01–T12** matrix in `docs/test-plan.md`.
  - Added 1-to-1 automated failure-case matrix `tests/test_failure_matrix.py` (`T01`–`T12`: deny camera, unmarked hand, duplicate `ID 07`, drag loss release, long pinch, coloured distractor, dwell repeat latch, changed editor block, Draw vs swipe, cancel AI, watchdog/Stop, restart while pinching), redacted evidence `evidence/t01_t12_automated.json`, and `docs/test-matrix.md` marking **T02 / T04 / T11** as desktop-release blockers.
  - Added consented paired A/B trial protocol (`docs/trial-protocol.md`), header-only blank template (`evidence/trial-template.csv`, zero fabricated volunteer rows), and matched-condition helpers (`TrialCondition`, `validate_paired_conditions`, `assigned_order_for_participant`, `allow_condition_for_desktop_release` blocking Version A) in `aeris/outputs/practice.py` + `tests/test_ab_protocol.py`.
  - Added pure stdlib metrics analyzer (`scripts/analyze_trials.py`), `tests/test_trial_metrics.py` (synthetic math verification only), and honest `docs/results.md`: raw counts + percentages (`18/20 = 90.0%`, `2/10 = 20.0%`), Type-7 median/p95 capture-arrival→dispatch delay (distinguished from end-to-end display latency), paired deltas, missing-pair reporting, and zero fabricated metrics on empty CSV.
  - Added real defect & fix log (`docs/bug-log.md`, `7` resolved defects, `0` open automated safety bugs) and honest release decision (`docs/phase-15-verification.md`: **`PARTIAL`** — offline/packaging ready, live `T02`/`T04`/`T11` Windows checks still pending before desktop release).

### Planned Next (Not Yet Built)
- **Phase 16** — PyInstaller one-folder Windows build, clean-laptop check, and 4-minute offline college demo.

---

## Quick Start (Windows PowerShell)

```powershell
# 1. Clone the repository
git clone https://github.com/AyaanAli73/Aeris.git
cd Aeris

# 2. Create a local virtual environment (CPython 3.11 x64 recommended; 3.14.4 x64 verified)
py -3.11 -m venv .venv
# (Or if using Python 3.14:)
# py -3.14 -m venv .venv

# 3. Install verified dependencies (uses a single OpenCV provider: opencv-contrib-python)
$Python = (Resolve-Path -LiteralPath '.\.venv\Scripts\python.exe').Path
& $Python -m pip install -r .\requirements.txt

# 4. Run dependency & synthetic ArUco ID 07 diagnostic
& $Python -m pip check
& $Python .\scripts\check_dependencies.py

# 5. Run the Phase 1 safe CLI startup check (text-only, starts Paused, no camera opened)
& $Python -m aeris
& $Python -m aeris --config .\config.example.json

# 6. Run the full automated test suite (328 tests, no webcam needed)
& $Python -m pytest -q

# 7. Launch the Phase 2 desktop dashboard (opens Paused; camera opens only on user click)
& $Python -m aeris.ui

# 8. (Optional) Regenerate printable 300 DPI ArUco marker cards & A4 sheet
& $Python .\scripts\make_markers.py
```

> **Tip:** If PowerShell execution policy blocks `Activate.ps1`, do **not** weaken execution policy — invoke `.\.venv\Scripts\python.exe` directly as shown above.

---

## Project Structure

```text
Aeris/
├── aeris/
│   ├── __init__.py
│   ├── __main__.py              # Phase 1 CLI safe startup (`python -m aeris`)
│   ├── config.py                # Immutable AerisSettings + strict JSON validator
│   ├── startup.py               # StartupReport builder & CLI formatter
│   ├── capture/
│   │   ├── camera.py            # CameraProvider protocol, Fake & bounded OpenCV backends
│   │   ├── frame_clock.py       # FramePacket, monotonic FrameClock, capacity-1 mailbox
│   │   └── worker.py            # Single-owner CaptureWorker with cooperative stop & epochs
│   ├── vision/
│   │   ├── model_loader.py      # Offline Hand Landmarker loader + SHA-256 verification
│   │   ├── types.py             # Shared immutable types (landmarks, markers, fusion)
│   │   ├── landmarks.py         # MediaPipe VIDEO-mode wrapper + 21-pt skeleton graph
│   │   ├── coordinates.py       # Normalised ↔ analysis px ↔ display transforms
│   │   ├── worker.py            # (epoch, sequence) freshness mailbox & VisionWorker
│   │   ├── markers.py           # Unmirrored OpenCV ArUco DICT_4X4_50 detector
│   │   ├── sleeves.py           # Near-tip HSV sampler (circular hue wrap, no photos)
│   │   └── fusion.py            # Same-frame hand + marker fusion buffer
│   ├── control/
│   │   ├── session.py           # ControlStateMachine, SessionState, epochs, STOP override
│   │   ├── actions.py           # authorize_action gate (ACTIVE-only ordinary events)
│   │   ├── watchdog.py          # Independent frozen-camera FrameWatchdog & timer
│   │   ├── resume.py            # Deliberate 1.2 s dwell ResumeController & recovery rules
│   │   ├── filters.py           # Exponential smoothing, dead-zone & PinchHysteresis
│   │   ├── gestures.py          # PointPinchRecognizer & ClickCycleDetector proposals
│   │   ├── drag.py              # 450 ms hold DragController wired to InputLedger
│   │   ├── scroll_pause.py      # Two-finger vertical scroll & 1 s open-palm pause
│   │   ├── dispatcher.py        # Single guarded ControlDispatcher (practice / opt-in OS)
│   │   ├── key_selection.py     # KeySelector hover + pinch-freeze + single commit
│   │   ├── dwell.py             # Optional 850 ms DwellSelector with exit latch
│   │   ├── swipe.py             # 250-800 ms horizontal SwipeDetector (Slides only)
│   │   ├── strokes.py           # Point laser dot & normalized Draw stroke controller
│   │   ├── voice_commands.py    # Conservative offline En/Hi local voice commands
│   │   ├── pose_features.py     # Scale-invariant 80-dim aeris_pose_v1 extractor
│   │   ├── custom_pose.py       # NN matcher, reserved-pose & dwell/rearm gate
│   │   ├── media_actions.py     # Viewer-local media Play/Pause & volume handle
│   │   ├── viewer_gestures.py   # Single-hand 3D Rotate/Move anchor controller
│   │   ├── two_hands.py         # Unambiguous ID 07 + ID 23 two-hand 3D zoom
│   │   ├── hand_lock.py         # Wrist score, order-independent match & 400 ms tracker
│   │   ├── calibration.py       # 5-point reach & pinch threshold calibration models
│   │   └── coordinates.py       # Clamped ReachRange → PracticeRect mapping
│   ├── outputs/
│   │   ├── practice.py          # 5-target PracticeWindow & InertPracticeEventSink
│   │   ├── hotkeys.py           # Win32 RegisterHotKey emergency stop & Fake backend
│   │   ├── input_ledger.py      # Serialized ownership ledger & single-release cleanup
│   │   ├── windows_input.py     # Opt-in standard-user Win32 SendInput adapter
│   │   └── text_insert.py       # Guarded practice/external Insert & field verifier
│   ├── ui/
│   │   ├── __main__.py          # Deliberate GUI entry (`python -m aeris.ui`)
│   │   ├── theme.py             # AERIS teal/dark design tokens & QSS stylesheet
│   │   ├── dashboard.py         # Responsive main window + always-visible Stop
│   │   ├── camera_setup.py      # Access explanation, device picker & Retry
│   │   ├── preview.py           # Aspect-fit mirrored preview & 21-pt overlay pass
│   │   ├── wearable_setup.py    # Finger-sleeve guide, non-substitution & opt-out
│   │   ├── colour_calibration.py# Numeric HSV calibration panel
│   │   ├── calibration.py       # Profile selector & 5-point reach wizard panel
│   │   ├── overlay.py           # Movable status & internal Resume dwell overlay
│   │   ├── keyboard.py          # Responsive QWERTY/123 local draft keyboard panel
│   │   ├── slides.py            # Offline slide viewer (Slides/Point/Draw modes)
│   │   ├── slide_overlay.py     # Normalized stroke & Point laser-dot overlay
│   │   ├── canvas.py            # Shared Air Canvas (pen, eraser, Undo/Redo, Clear)
│   │   ├── voice.py             # Optional local Voice & editable transcript panel
│   │   ├── review.py            # Ask-mode crop & question consent review panel
│   │   └── gesture_editor.py    # Keyboard-accessible custom gesture binding editor
│   │   ├── media.py             # Offline QtMultimedia / fake local media viewer
│   │   ├── model_viewer.py      # Offline 3D cube viewer + strict message bridge
│   │   ├── setup_wizard.py      # Linear 5-step first-run onboarding wizard
│   │   ├── settings.py          # Comfort, shortcuts & Esc context settings panel
│   │   └── privacy.py           # Independent privacy toggles & redacted export UI
│   ├── viewer/
│   │   ├── scene.html           # Strict-CSP offline 3D stage (connect-src 'none')
│   │   └── scene.js             # Software-projected cube renderer (zero CDN)
│   ├── services/
│   │   ├── profiles.py          # SQLite ProfileStore (preferences only, atomic writes)
│   │   ├── database.py          # Versioned v2 SQLite migrations, cascade & recovery
│   │   ├── diagnostics.py       # Allowlist non-content logs & privacy revocations
│   │   ├── draft.py             # Ephemeral DraftEditor with bounded undo & dedup
│   │   ├── stroke_history.py    # Document-scoped Undo/Redo/Eraser command store
│   │   ├── canvas_export.py     # Safe atomic PNG export & reopen verifier
│   │   ├── speech.py            # Optional local mic capture & Whisper controller
│   │   ├── screen_selection.py  # Sample chart, crop clipper & consent session
│   │   ├── ask.py               # Desktop AskClient proxy (zero Gemini API key)
│   │   ├── gesture_bindings.py  # Allowlisted custom gesture binding registry
│   │   ├── sample_capture.py    # Numerical landmark sessions & disjoint splits
│   │   └── gesture_training.py  # Session-isolated NumPy NN trainer & evaluator
│   └── assets/
│       ├── models/
│       │   ├── hand_landmarker.task  # MediaPipe Hand Landmarker float16 v1 (7.46 MB)
│       │   └── README.md             # Source URL, Apache 2.0 licence & SHA-256
│       └── slides/
│           └── slide_01..03.json     # Three original offline sample slides
├── assets/
│   └── markers/                 # Printable 300 DPI ID 07 / ID 23 cards + A4 sheet
├── docs/
│   ├── phase-01-verification.md # Observed Phase 1 check table
│   ├── wearable.md              # Wristband & sleeve assembly + safety checklist
│   ├── marker-trials.md         # Lighting/background/hidden-tag trial matrix
│   ├── hand-lock-trials.md      # 10-trial crossing & distraction protocol
│   └── test-plan.md             # 67-suite inventory & T01–T12 matrix
│   └── test-matrix.md           # T01–T12 failure matrix & evidence IDs
│   └── trial-protocol.md        # Consented paired A/B practice trial protocol
│   └── results.md               # Honest A/B trial results (PENDING live rows)
│   ├── bug-log.md               # Real defect & fix log (7 fixed, 0 open auto)
│   └── phase-15-verification.md # Release gate decision (PARTIAL)
├── scripts/
│   ├── check_dependencies.py    # Non-interactive import & synthetic ArUco diagnostic
│   └── make_markers.py          # Reproducible 300 DPI ArUco print-kit generator
│   └── analyze_trials.py        # Pure stdlib A/B trial CSV metrics analyzer
├── backend/
│   └── ask.py                   # Server-side Gemini proxy (env key, auth, 429)
├── tests/                       # 70 pytest suites (328 passing deterministic tests)
├── config.example.json          # Safe default Phase 1 config template
├── requirements.txt             # Verified direct dependencies
├── requirements-lock.txt        # Full validated pip freeze snapshot
└── .gitignore                   # Excludes .venv, caches, secrets, local DBs & logs
```

---

## Verified Tech Stack & Credits

Exact versions verified inside the project `.venv` (Windows 11 x64, CPython `3.14.4` 64-bit):

| Package | Verified Version | Role |
| --- | :---: | --- |
| `mediapipe` | `1.5.0` | Pretrained 21-point Hand Landmarker (`Tasks VIDEO` API) |
| `opencv-contrib-python` | `5.1.0.95` | Single OpenCV provider (`cv2.aruco` `DICT_4X4_50`, HSV, capture) |
| `numpy` | `2.5.5` | Coordinates, image arrays, robust quantiles |
| `PySide6` | `6.12.1` | Desktop dashboard, preview, overlays, practice & calibration UI |
| `pytest` | `9.2.0` | Automated unit, offscreen Qt & replay test suite |
| `sqlite3` (stdlib) | — | Local per-user profile & calibration persistence |

### Pretrained Model Attribution
- **Model:** Google AI Edge / MediaPipe Hand Landmarker (`float16`, v1)
- **File:** `aeris/assets/models/hand_landmarker.task` (`7819105` bytes)
- **Source:** `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`
- **License:** Apache License 2.0
- **SHA-256:** `FBC2A30080C3C557093B5DDFC334698132EB341044CCEE322CCF8BCF3607CDE1`

*AERIS credits MediaPipe for the pretrained hand landmark model; this project implements the wrist-marker association, HSV evidence, temporal lock, calibration, practice UI, and safety verification pipeline.*

---

## Safety, Privacy & Control Rules

- **Starts Paused every launch:** Practice mode `ON`; camera, microphone, cloud, and desktop output all `OFF`. Active session state is **never** restored from disk.
- **Offline by default:** Zero continuous recording, zero raw photo/video storage, zero bundled API keys, zero automatic uploads.
- **Explicit user actions only:** Webcam opens only after clicking **Start Preview** / **Refresh Cameras**. Future Gemini crop review sends only an explicitly approved crop + question after pressing **Send once**.
- **Safe opt-in Windows output:** Default startup adapter is strictly `practice` (`os_output_enabled=False`). The single Win32 `SendInput` adapter (`aeris/outputs/windows_input.py`, zero `pyautogui`/`pynput`) requires explicit opt-in, ready stop hotkey, valid lock, matching mode/epoch, and an approved non-elevated foreground window.
- **Fail-closed tracking:** Missing, stale, duplicate, or ambiguous markers immediately invalidate selection and clear pending gestures. Bystanders cannot inherit control.
- **No admin rights required:** Runs with ordinary Windows user privileges.

---

## Known Limitations & Honest Status

- **Automated vs. Hardware Verification:** All `328` automated tests pass using fake clocks, synthetic BGR/ArUco fixtures, mocked `cv2` backends, SQLite temp DBs, fake `SendInput`/audio/Whisper/Gemini, and offscreen Qt.
- **Verified Live Windows Checks (Redacted Logs in `evidence/`):**
  - **T02 / T04 / T11 Release Blockers (`evidence/live_blockers_20261224.json`):** `T02` unmarked hand (`63` real frames, `0` unwanted actions), `T04` simulated drag released cleanly (`owned=0`), `T11` real `Ctrl+Alt+F10` emergency Stop (`5/5` triggers live after fixing `BUG-08`).
  - **UI / Onboarding / Status Strip / Comfort (`evidence/live_ui_20261224.json`):** `SetupWizard` completed `Paused`, `StatusStripOverlay` Stop clicked `4×`, `ComfortSettingsPanel` saved `alpha=0.75`.
  - **3D WebEngine GPU & Media Init (`evidence/live_viewers_20261224.json`):** `qt_webengine` rendered offline `scene.html` with `rotate`/`move`/`zoom`/`reset`/one-hand slider; `QtMediaBackend` initialized cleanly in `Stopped`.
  - **Per-User SQLite & Privacy Toggles (`evidence/live_privacy_db_20261225.json`):** `%LOCALAPPDATA%\AERIS` v2 DB created, backed up (`45056` bytes), cascade-deleted, and cleaned up; all 4 privacy toggles switched independently.
  - *Still Pending:* Printed `ID 07`/`ID 23` card crossing & 20-target editor trials, consented paired human A/B study (`evidence/trial-template.csv`), live `.mp4` clip decode, Hindi/Hinglish Whisper, authorized Gemini API call, and Phase 16 build/demo. **Live Windows test-editor 20-target/drag-lost checks, focus-switch plain-text Insert checks, printed matte-card measurements, lighting/sleeve trials, 10-trial volunteer crossing studies, Hindi/Hinglish Whisper accuracy/latency, and authorized live Gemini calls remain Pending** user execution. *(Note: standalone live practice testers `scripts/live_scroll_pause_demo.py` and `scripts/live_keyboard_demo.py` launched and exited cleanly with code `0`.)*
- **Python version note:** The roadmap targets CPython `3.11` x64; this workspace's `.venv` was built with the host's installed CPython **`3.14.4` x64** per developer choice. All wheels resolved and passed cleanly.
- **Single-camera physical limits:** Turning the wrist hides the flat marker, harsh lighting affects HSV patches, small targets require careful calibration, and a copied printed marker cannot verify personal identity.
- **Numeric thresholds** (`400 ms` hold, `0.20` margin, `1.15` wrist ratio, `0.22 / 0.35` pinch defaults, `18 px` min palm width) are **starting trial hypotheses**, not measured accuracy claims.
- **Clean-machine / second-laptop test:** Not yet verified on a second computer.

---

## Documentation & Printable Marker Kit

- [`docs/phase-01-verification.md`](docs/phase-01-verification.md) — Actual Phase 1 verification log
- [`docs/wearable.md`](docs/wearable.md) — Wristband & finger-sleeve assembly guide + safety checklist
- [`docs/marker-trials.md`](docs/marker-trials.md) — Lighting, background & hidden-tag trial matrix
- [`docs/hand-lock-trials.md`](docs/hand-lock-trials.md) — 10-trial volunteer crossing & distraction protocol
- [`assets/markers/aeris_marker_sheet_a4.png`](assets/markers/aeris_marker_sheet_a4.png) — Ready-to-print A4 300 DPI sheet (`ID 07` & `ID 23`, `30 mm` / `40 mm` + `50 mm` ruler bar)
- [`aeris/assets/models/README.md`](aeris/assets/models/README.md) — Local model metadata, licence & checksum

---

*Built as a Windows 11 college project in Human-Computer Interaction.*
