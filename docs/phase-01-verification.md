# Phase 1 Verification Report

This report records actual observed checks for AERIS Phase 1 without secrets or personal machine paths.

## Overall Status

**PASS (using host Python 3.14.4 x64 per user instruction)** — The project `.venv` uses the installed 64-bit CPython `3.14.4` interpreter instead of `3.11` at the user's explicit request. All Phase 1 imports, synthetic ArUco ID 7 check, safe startup CLI checks, and automated `pytest` tests pass.

## Verification Table

| Check | Command / Evidence | Outcome | Notes |
| --- | --- | --- | --- |
| 1.1 First-demo specification (`README.md`) | Manual inspection + regex count | **PASS** | Goal sentence appears exactly once; scope, phase table, acceptance scenario, and checklist present. |
| 1.2 Project-local `.venv` (64-bit CPython) | `py -3.14 -m venv .venv` + prefix/arch check | **PASS (Python 3.14.4)** | Created at `.venv\Scripts\python.exe`, 64-bit, `pip 26.0.1` inside `.venv`. User requested using installed Python 3.14.4 instead of installing 3.11. |
| 1.2 `.gitignore` | Manual inspection | **PASS** | Excludes `.venv/`, caches, `.pytest_cache/`, build/dist, local secrets, and local runtime configs. |
| 1.3 Dependency install & `pip check` | `.venv\Scripts\python.exe -m pip check` | **PASS** | `No broken requirements found.` Single OpenCV provider: `opencv-contrib-python==5.1.0.95`. |
| 1.3 Dependency diagnostic (`scripts/check_dependencies.py`) | `.venv\Scripts\python.exe .\scripts\check_dependencies.py` | **PASS** | `9/9 checks passed.` Verified `numpy 2.5.5`, `mediapipe 1.5.0`, `cv2 5.1.0`, `PySide6 6.12.1`, `pytest 9.2.0`, `HandLandmarker`, and synthetic ArUco `DICT_4X4_50` ID `7`. |
| 1.3 `requirements.txt` & `requirements-lock.txt` | UTF-8 direct + `pip freeze` snapshot | **PASS** | 5 direct packages in `requirements.txt`; 30 pinned lines in `requirements-lock.txt`. |
| 1.4 Safe startup CLI | `.venv\Scripts\python.exe -m aeris` and `--config .\config.example.json` | **PASS** | Started `Paused`, `Practice mode: ON`, all 4 external capabilities `OFF`, `Hand: None selected`, exit `0`. |
| 1.5 Automated tests (`pytest`) | `.venv\Scripts\python.exe -m pytest -q` | **PASS** | `35 passed in 0.82s` (exit `0`): 28 tests in `tests/test_startup.py` and 7 offscreen Qt tests in `tests/test_dashboard.py`. |
| Clean reinstall in a separate fresh venv | — | **PENDING** | Not yet performed in a second isolated environment. |
| Second-laptop reproduction test | — | **PENDING** | Not tested on a second laptop. |
| Physical webcam / hardware test | — | **Out of scope** | Phase 1 is local and practice-only; real webcam tests belong to later phases. |

## Notes

- Python **3.14.4** was used instead of Python 3.11 at the user's explicit instruction after cancelling the Python 3.11 installer. All current wheel installs and tests passed cleanly.
- Manual desktop UI launch (`.\.venv\Scripts\python.exe -m aeris.ui`) and screenshot remain pending user review.
