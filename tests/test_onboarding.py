"""Deterministic & offscreen Qt tests for Phase 14 Part 14.1: setup wizard."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from aeris.control.session import SessionState
from aeris.services.profiles import ProfileStore
from aeris.ui.dashboard import AerisDashboard
from aeris.ui.setup_wizard import AVAILABLE_MODES, SetupWizard, WizardStep


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def test_full_onboarding_flow_saves_profile_paused_and_no_extra_worker(tmp_path: Path) -> None:
    had_cv2 = "cv2" in sys.modules
    app = _ensure_app()
    store = ProfileStore(tmp_path / "profiles.sqlite")

    cam_calls = [0]
    marker_ok = [False]
    cal_ok = [False]

    def probe(_cam_id: str) -> tuple[bool, str]:
        cam_calls[0] += 1
        return True, "Camera preview ready"

    wiz = SetupWizard(
        profile_store=store,
        camera_probe_fn=probe,
        marker_check_fn=lambda: (marker_ok[0], "ID 07 locked" if marker_ok[0] else "Marker ID 07 missing"),
        calibration_fn=lambda _cam_id: (cal_ok[0], "Calibration complete" if cal_ok[0] else "Calibration failed"),
    )
    wiz.resize(860, 560)
    wiz.show()
    app.processEvents()

    # Step 1: Welcome hides unimplemented modes.
    assert wiz.current_step is WizardStep.WELCOME
    assert "Practice" in AVAILABLE_MODES
    assert "PowerPoint Sync" not in AVAILABLE_MODES
    wiz.profile_name_edit.setText("Ayaan Demo")
    assert wiz.go_next() is True

    # Step 2: Camera deny blocks Next; Allow passes; Back does NOT spawn extra worker.
    assert wiz.current_step is WizardStep.CAMERA
    wiz.deny_camera_btn.click()
    assert wiz.go_next() is False
    wiz.allow_camera_btn.click()
    assert wiz.worker_spawn_count == 1
    assert wiz.go_next() is True

    # Back returns cleanly without creating another worker.
    assert wiz.current_step is WizardStep.PAIR_BAND
    wiz.back_btn.click()
    assert wiz.current_step is WizardStep.CAMERA
    assert wiz.worker_spawn_count == 1
    assert wiz.go_next() is True

    # Step 3: Missing marker blocks Next; Retry after marker appears passes.
    wiz.verify_marker_btn.click()
    assert wiz.go_next() is False
    marker_ok[0] = True
    wiz.retry_btn.click()
    assert wiz.go_next() is True

    # Step 4: Failed calibration blocks Next; Retry succeeds.
    assert wiz.current_step is WizardStep.CALIBRATION
    wiz.run_calibration_btn.click()
    assert wiz.go_next() is False
    cal_ok[0] = True
    wiz.retry_btn.click()
    assert wiz.go_next() is True

    # Step 5: Practice & Desktop opt-in separated (desktop defaults OFF).
    assert wiz.current_step is WizardStep.PRACTICE
    assert wiz.practice_enabled_cb.isChecked() is True
    assert wiz.desktop_opt_in_cb.isChecked() is False
    assert wiz.go_next() is True

    # Saved profile exists and control remains PAUSED.
    saved = store.get_profile("ayaan_demo")
    assert saved is not None and saved.name == "Ayaan Demo"
    assert saved.calibration_version == 1 and saved.calibration_stale is False
    assert wiz.session_state is SessionState.PAUSED
    assert ("cv2" in sys.modules) == had_cv2
    wiz.close()


def test_cancel_saves_nothing_and_camera_change_invalidates_calibration(tmp_path: Path) -> None:
    app = _ensure_app()
    store = ProfileStore(tmp_path / "profiles.sqlite")
    wiz = SetupWizard(
        profile_store=store,
        camera_probe_fn=lambda _c: (True, "ok"),
        marker_check_fn=lambda: (True, "ok"),
        calibration_fn=lambda _c: (True, "ok"),
    )
    wiz.profile_name_edit.setText("Temp Cancel")
    wiz.go_next()
    wiz.allow_camera_btn.click()
    wiz.go_next()
    wiz.verify_marker_btn.click()
    wiz.go_next()
    wiz.run_calibration_btn.click()

    # Switching camera invalidates prior calibration.
    wiz.back_btn.click()
    wiz.back_btn.click()
    wiz.camera_combo.setCurrentIndex(1)
    assert "invalidated" in wiz.calibration_result_label.text().lower()

    # Cancel saves nothing.
    wiz.cancel_btn.click()
    assert wiz.completed_profile is None
    assert store.get_profile("temp_cancel") is None

    # Accessibility check & dashboard integration button.
    for btn in (wiz.back_btn, wiz.retry_btn, wiz.next_btn, wiz.cancel_btn):
        assert btn.focusPolicy() == Qt.FocusPolicy.StrongFocus
        assert bool(btn.accessibleName())

    dash = AerisDashboard()
    assert dash.session.state is SessionState.PAUSED
    assert dash.setup_wizard_button.focusPolicy() == Qt.FocusPolicy.StrongFocus
    dash.close()
    wiz.close()
