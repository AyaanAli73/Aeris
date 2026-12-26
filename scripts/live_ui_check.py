"""Interactive live Windows UI check: T01 + Phase 14 (Wizard, Strip, Settings).

Zero webcam auto-open, zero OS mouse/keyboard injection, zero network calls.
Allows live manual verification of:
- T01: Deny camera blocks Next; Retry recovers.
- Setup Wizard: Welcome -> Camera -> Pair band -> Calibration -> Practice (Paused).
- StatusStripOverlay: stays visible even when main window is minimised; drag clamps inside screen.
- ComfortSettingsPanel: live smoothing preview (500 -> 540 = 514.0 px), Tab/Shift+Tab, Esc cancels.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QApplication, QMainWindow, QTabWidget

from aeris.control.session import SessionMode, SessionState
from aeris.services.profiles import ProfileStore
from aeris.ui.overlay import StatusStripOverlay
from aeris.ui.settings import ComfortSettingsPanel
from aeris.ui.setup_wizard import SetupWizard
from aeris.ui.theme import build_stylesheet


def main() -> int:
    app = QApplication(sys.argv)
    tmp_dir = Path(tempfile.mkdtemp(prefix="aeris_ui_check_"))
    store = ProfileStore(tmp_dir / "temp_profiles.sqlite")

    win = QMainWindow()
    win.setWindowTitle("AERIS Live UI Check — T01 / Wizard / Settings / Strip")
    win.resize(980, 660)
    win.setStyleSheet(build_stylesheet())

    tabs = QTabWidget(win)
    wiz = SetupWizard(
        profile_store=store,
        camera_probe_fn=lambda cam_id: (True, f"Camera {cam_id} probe OK (practice check)"),
        marker_check_fn=lambda: (True, "Marker ID 07 check OK (simulated)"),
        calibration_fn=lambda cam_id: (True, f"Calibration OK for camera {cam_id}"),
    )
    settings = ComfortSettingsPanel()
    tabs.addTab(wiz, "1. Setup Wizard (T01)")
    tabs.addTab(settings, "2. Comfort & Smoothing (6.4 / 14.3)")
    win.setCentralWidget(tabs)

    strip = StatusStripOverlay()
    strip.update_status(SessionState.PAUSED, mode=SessionMode.PRACTICE, last_action="UI Check Ready")
    strip.move_clamped(QPoint(40, 40))
    strip.stop_requested.connect(
        lambda: (
            strip.update_status(SessionState.STOPPED, mode=SessionMode.PRACTICE, last_action="Stop Clicked"),
            print("[UI-CHECK] strip_stop_clicked=True", flush=True),
        )
    )
    wiz.completed.connect(
        lambda prof: (
            strip.update_status(SessionState.PAUSED, mode=SessionMode.PRACTICE, last_action="Wizard Completed"),
            print(f"[UI-CHECK] wizard_completed=True profile={prof.profile_id} state=Paused", flush=True),
        )
    )
    settings.preferences_saved.connect(
        lambda prefs: print(
            f"[UI-CHECK] settings_saved=True alpha={prefs.smoothing_alpha:.2f} dwell_ms={prefs.dwell_ms} hand={prefs.preferred_hand}",
            flush=True,
        )
    )

    win.show()
    strip.show()
    rc = app.exec()
    strip.close()
    store.close()
    print("[UI-CHECK] closed cleanly", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
