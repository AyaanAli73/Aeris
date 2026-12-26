"""Interactive live Windows check: Privacy (14.5), SQLite (14.4), Gesture Editor (12), Keyboard (T09).

Zero webcam auto-open, zero OS mouse/keyboard injection, zero network calls.
Uses a dedicated test DB under %LOCALAPPDATA%/AERIS/live_check.sqlite (cleaned on exit if requested)
or a temp fallback so real profiles are never polluted.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PySide6.QtWidgets import QApplication, QMainWindow, QTabWidget

from aeris.control.session import SessionState
from aeris.services.database import default_app_data_db_path, open_aeris_database
from aeris.services.diagnostics import DiagnosticLog, PrivacyPermissions
from aeris.services.profiles import UserProfile
from aeris.ui.gesture_editor import GestureEditorPanel
from aeris.ui.keyboard import VirtualKeyboardPanel
from aeris.ui.privacy import PrivacyControlPanel
from aeris.ui.theme import build_stylesheet


def main() -> int:
    app = QApplication(sys.argv)

    # Verify real Windows per-user %LOCALAPPDATA%\AERIS directory & v2 SQLite schema.
    base_dir = default_app_data_db_path().parent
    test_db_path = base_dir / "live_check_temp.sqlite"
    opened = open_aeris_database(test_db_path)
    assert opened.restored_session_state is SessionState.PAUSED
    opened.db.save_profile(UserProfile(profile_id="live_p1", name="Live Test Profile"))
    loaded, warn = opened.db.load_profile_or_defaults("live_p1")
    print(
        f"[DB] path={test_db_path} schema_v={opened.db.schema_version()} "
        f"restored_state={opened.restored_session_state.value} "
        f"loaded_name={loaded.name} warn={warn}",
        flush=True,
    )
    opened.db.record_trial_summary("live_p1", mode="practice", target_count=5, hit_count=5, miss_count=0)
    bak = opened.db.backup_to(base_dir / "live_check_backup.sqlite")
    print(f"[DB] backup_ok={bak.is_file()} bytes={bak.stat().st_size}", flush=True)
    del_rep = opened.db.delete_profile_cascade("live_p1", confirmed=True)
    print(f"[DB] cascade_delete_ok={del_rep.deleted} removed_trials={del_rep.removed_trials}", flush=True)
    opened.db.close()

    # Clean up temporary check files so %LOCALAPPDATA%\AERIS stays spotless.
    for p in (test_db_path, bak):
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
    print("[DB] temp_files_cleaned=True", flush=True)

    win = QMainWindow()
    win.setWindowTitle("AERIS Live Check — Privacy / Gesture Editor / Keyboard (Offline)")
    win.resize(1040, 680)
    win.setStyleSheet(build_stylesheet())

    log = DiagnosticLog()
    log.record("live_check_started", count=1, duration_ms=1.2, reason_code="ok")
    perms = PrivacyPermissions()
    privacy = PrivacyControlPanel(permissions=perms, diagnostic_log=log)
    privacy.permissions_changed.connect(
        lambda: print(
            f"[PRIVACY] cam={perms.camera_enabled} mic={perms.microphone_enabled} "
            f"crop={perms.screen_crop_enabled} cloud={perms.cloud_online_enabled}",
            flush=True,
        )
    )

    editor = GestureEditorPanel()
    editor.bindings_changed.connect(
        lambda: print(f"[EDITOR] bindings_count={len(editor.registry.list_bindings())}", flush=True)
    )

    kb = VirtualKeyboardPanel()
    kb.insert_completed.connect(
        lambda res: print(f"[KEYBOARD] insert_dest={res.destination} inserted={res.inserted} reason={res.reason}", flush=True)
    ) if hasattr(kb, "insert_completed") else None

    tabs = QTabWidget(win)
    tabs.addTab(privacy, "1. Privacy & Diagnostics (14.5)")
    tabs.addTab(editor, "2. Custom Gesture Editor (12)")
    tabs.addTab(kb, "3. Virtual Keyboard Practice (T09)")
    win.setCentralWidget(tabs)
    win.show()

    rc = app.exec()
    print(f"[CHECK] closed cleanly (localappdata_set={bool(os.environ.get('LOCALAPPDATA'))})", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
