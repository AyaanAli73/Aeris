<div align="center">

# AERIS — Touchless Computer Control for Windows

**A webcam-based hand gesture interface for Windows 11 with a passive printed wrist marker (`ID 07`), colour-coded finger sleeves, and offline-first safety controls.**

![Platform](https://img.shields.io/badge/Platform-Windows%2011%20x64-0F172A?style=flat-square&logo=windows)
![Python](https://img.shields.io/badge/Python-3.14.4%20x64%20(tested)%20%7C%203.11%20target-14B8A6?style=flat-square&logo=python&logoColor=white)
![UI](https://img.shields.io/badge/UI-PySide6%206.12-0F172A?style=flat-square)
![Vision](https://img.shields.io/badge/Vision-MediaPipe%20Tasks%20%2B%20OpenCV%20ArUco-14B8A6?style=flat-square)
![Tests](https://img.shields.io/badge/Automated%20Tests-162%20Passing-10B981?style=flat-square)
![Mode](https://img.shields.io/badge/Default%20Mode-Offline%20%26%20Paused-F59E0B?style=flat-square)

> **Suggested Title:** *AERIS, a webcam-based hand gesture interface for Windows with wearable markers and optional voice assistance*
>
> **Status:** **Core Phases 01–05 + Phase 06 (4/5 parts) implemented & unit-tested** (`162 passed`). Live webcam/volunteer hardware trials and Phases 07–16 remain planned or pending.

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
| **06** | Calibration and cursor movement | Core | W3 | `4/5` (`6.1, 6.2, 6.3, 6.5`) | `6.4` smoothing skipped + seated reach pending | **In Progress (4/5)** |
| **07** | Pause, stop and recovery | Core | W3 | `0/5` | — | **Planned** |
| **08** | Mouse and desktop controls | Core | W4 | `0/5` | — | **Planned** |
| **09** | Virtual keyboard and typing | Core | W5 | `0/5` | — | **Planned** |
| **10** | Presentation and Air Canvas | Core | W6 | `0/5` | — | **Planned** |
| **11** | Voice (Whisper) and Gemini API | Optional | Extra | `0/5` | — | **Planned (Optional)** |
| **12** | Train custom static gestures | Optional | Extra | `0/5` | — | **Planned (Optional)** |
| **13** | Media and 3D viewer (`ID 23`) | Optional | Extra | `0/5` | — | **Planned (Optional)** |
| **14** | Interface, profiles and privacy | Core | W7 | `0/5` | — | **Planned** |
| **15** | Testing, A/B study & bug fixes | Core | W8 | `0/5` | — | **Planned** |
| **16** | Windows build & college demo | Core | W8 | `0/5` | — | **Planned** |

**Summary:** **`29 / 80` parts implemented & passing automated tests** (`29 / 65` core parts; **Phase 06 Part 6.4** cursor smoothing is the next immediate gap before **Phase 07**).

---

## What Is Built Today vs. What Is Coming Next

### Implemented & Verified Today (Automated Suite: `162 passed`)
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
- **Phase 06 (4/5) — Profiles, Reach & Pinch Calibration**
  - SQLite `ProfileStore` (preferences only — no active session stored; rejects unsupported marker IDs instead of silently migrating; marks calibration stale on camera/resolution change).
  - 5-point `ReachCalibrationSession` + `ReachWizardPanel` (median outlier rejection, narrow/inverted/lost-lock guards, cancel preserves prior calibration).
  - Pure `map_reach_to_practice()` (`clamp((x - min)/(max - min), 0, 1)` scaled to last pixel index, single-pass mirror, internal practice reticle only).
  - `PinchCalibrationSession` + atomic `ProfileStore.save_pinch_thresholds()` (`close < release`, non-overlapping open/closed distributions, safe additive DB migration).

### Planned Next (Not Yet Built)
- **Part 6.4** — Exponential pointer smoothing & dead-zone (`output = 0.65 * prev + 0.35 * target`, reset on lost lock).
- **Phase 07** — Full control state machine (`Paused → Searching → Ready → Active → Lost → Stopped`), global emergency stop shortcut (`Ctrl + Alt + F10`), frozen-camera watchdog, release-held-inputs guarantee, and `1.2 s` deliberate Resume dwell.
- **Phase 08** — Pointing & pinch click hysteresis, left/right click separation, `450 ms` drag-and-drop, two-finger scroll, open-palm `1 s` pause, and guarded single `SendInput` Windows adapter (with standard privileges only).
- **Phase 09** — Virtual Air Keyboard (`QWERTY`, `123`, `Shift`, `Back`, `Enter`, `Undo`, `850 ms` dwell, draft review, verified target focus before `Insert`).
- **Phase 10** — Offline Presentation viewer & Air Canvas (Slides/Point/Draw modes, swipe navigation, eraser, Undo/Redo, PNG export).
- **Phases 11–13 (Optional)** — Local Whisper voice commands + explicit crop-reviewed Gemini Q&A (API key kept outside desktop app), custom static pose trainer (`scikit-learn`), local media player & Three.js 3D viewer (`ID 07` + `ID 23` two-hand zoom).
- **Phases 14–16** — Connected setup wizard, movable status strip, full privacy audit, T01–T12 test matrix, A/B wristband volunteer study, PyInstaller one-folder Windows build, and 4-minute offline college demo.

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

# 6. Run the full automated test suite (162 tests, no webcam needed)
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
│   │   ├── session.py           # SessionState enum, epochs, pause/lost helpers
│   │   ├── hand_lock.py         # Wrist score, order-independent match & 400 ms tracker
│   │   ├── calibration.py       # 5-point reach & pinch threshold calibration models
│   │   └── coordinates.py       # Clamped ReachRange → PracticeRect mapping
│   ├── outputs/
│   │   └── practice.py          # 5-target PracticeWindow & InertPracticeEventSink
│   ├── ui/
│   │   ├── __main__.py          # Deliberate GUI entry (`python -m aeris.ui`)
│   │   ├── theme.py             # AERIS teal/dark design tokens & QSS stylesheet
│   │   ├── dashboard.py         # Responsive main window + always-visible Stop
│   │   ├── camera_setup.py      # Access explanation, device picker & Retry
│   │   ├── preview.py           # Aspect-fit mirrored preview & 21-pt overlay pass
│   │   ├── wearable_setup.py    # Finger-sleeve guide, non-substitution & opt-out
│   │   ├── colour_calibration.py# Numeric HSV calibration panel
│   │   └── calibration.py       # Profile selector & 5-point reach wizard panel
│   ├── services/
│   │   └── profiles.py          # SQLite ProfileStore (preferences only, atomic writes)
│   └── assets/
│       └── models/
│           ├── hand_landmarker.task  # MediaPipe Hand Landmarker float16 v1 (7.46 MB)
│           └── README.md             # Source URL, Apache 2.0 licence & SHA-256
├── assets/
│   └── markers/                 # Printable 300 DPI ID 07 / ID 23 cards + A4 sheet
├── docs/
│   ├── phase-01-verification.md # Observed Phase 1 check table
│   ├── wearable.md              # Wristband & sleeve assembly + safety checklist
│   ├── marker-trials.md         # Lighting/background/hidden-tag trial matrix
│   └── hand-lock-trials.md      # 10-trial crossing & distraction protocol
├── scripts/
│   ├── check_dependencies.py    # Non-interactive import & synthetic ArUco diagnostic
│   └── make_markers.py          # Reproducible 300 DPI ArUco print-kit generator
├── tests/                       # 25 pytest suites (162 passing deterministic tests)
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
- **No OS input yet:** Through Phase 06, **every pointer and click action is strictly confined to the internal practice window** (`pyautogui` and `pynput` are never imported).
- **Fail-closed tracking:** Missing, stale, duplicate, or ambiguous markers immediately invalidate selection and clear pending gestures. Bystanders cannot inherit control.
- **No admin rights required:** Runs with ordinary Windows user privileges.

---

## Known Limitations & Honest Status

- **Automated vs. Hardware Verification:** All `162` automated tests pass using fake clocks, synthetic BGR/ArUco fixtures, mocked `cv2` backends, SQLite temp DBs, and offscreen Qt. **Live Windows webcam tests, printed matte-card measurements, real lighting/sleeve trials, and 10-trial volunteer crossing studies remain Pending** user execution.
- **Python version note:** The roadmap targets CPython `3.11` x64; this workspace's `.venv` was built with the host's installed CPython **`3.14.4` x64** per developer choice. All wheels resolved and passed cleanly.
- **Single-camera physical limits:** Turning the wrist hides the flat marker, harsh lighting affects HSV patches, small targets require careful calibration, and a copied printed marker cannot verify personal identity.
- **Numeric thresholds** (`400 ms` hold, `0.20` margin, `1.15` wrist ratio, `0.22 / 0.35` pinch defaults, `18 px` min palm width) are **starting trial hypotheses**, not measured accuracy claims.
- **Part 6.4 (cursor smoothing / dead-zone)** was skipped in sequence and still needs to be implemented before Phase 07.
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
