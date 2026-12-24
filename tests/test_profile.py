"""Deterministic tests for AERIS Phase 6 Part 6.1: SQLite profile store & UI."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from aeris.config import DEFAULT_SETTINGS
from aeris.control.session import SessionState, create_session
from aeris.services.profiles import (
    ProfileStore,
    ProfileValidationError,
    UserProfile,
    is_calibration_stale,
    validate_profile,
)
from aeris.ui.calibration import CalibrationStartPanel


def test_save_reopen_and_switch_two_profiles(tmp_path: Path) -> None:
    db = tmp_path / "profiles.db"
    p_left = UserProfile(
        profile_id="left-1",
        name="Left Desk",
        preferred_hand="left",
        camera_id="0",
        analysis_width=640,
        analysis_height=480,
        mirror_preview=True,
        marker_id=7,
        calibration_version=1,
    )
    p_right = UserProfile(
        profile_id="right-1",
        name="Right External",
        preferred_hand="right",
        camera_id="1",
        analysis_width=1280,
        analysis_height=720,
        mirror_preview=False,
        marker_id=23,
        calibration_version=2,
    )

    store = ProfileStore(db)
    store.save_profile(p_left)
    store.save_profile(p_right)
    store.close()

    # Reopen fresh store from disk.
    store2 = ProfileStore(db)
    try:
        loaded = store2.list_profiles()
        assert len(loaded) == 2
        assert store2.get_profile("left-1") == p_left
        assert store2.get_profile("right-1") == p_right
        # Startup session always stays Paused regardless of saved profile.
        session = create_session(DEFAULT_SETTINGS)
        assert session.state is SessionState.PAUSED
    finally:
        store2.close()


@pytest.mark.parametrize(
    "bad_profile",
    [
        UserProfile(profile_id="", name="Empty ID"),
        UserProfile(profile_id="a", name=""),
        UserProfile(profile_id="a", name="Bad Hand", preferred_hand="both"),
        UserProfile(profile_id="a", name="Bad Marker", marker_id=99),
        UserProfile(profile_id="a", name="Zero Width", analysis_width=0),
        UserProfile(profile_id="a", name="Bad Schema", schema_version=9),
    ],
)
def test_invalid_profile_values_raise_clear_error(bad_profile: UserProfile) -> None:
    with pytest.raises(ProfileValidationError):
        validate_profile(bad_profile)


def test_tampered_marker_id_not_silently_migrated(tmp_path: Path) -> None:
    db = tmp_path / "tampered.db"
    store = ProfileStore(db)
    store.save_profile(UserProfile(profile_id="p1", name="User 1", marker_id=7))
    store.close()

    conn = sqlite3.connect(str(db))
    conn.execute("UPDATE profiles SET marker_id = 42 WHERE profile_id = 'p1'")
    conn.commit()
    conn.close()

    store2 = ProfileStore(db)
    try:
        with pytest.raises(ProfileValidationError, match="silently migrated"):
            store2.get_profile("p1")
    finally:
        store2.close()


def test_calibration_marked_stale_on_device_or_resolution_change(tmp_path: Path) -> None:
    db = tmp_path / "stale.db"
    store = ProfileStore(db)
    try:
        p = UserProfile(
            profile_id="p1",
            name="Primary",
            camera_id="0",
            analysis_width=640,
            analysis_height=480,
            calibration_version=1,
        )
        store.save_profile(p)
        assert is_calibration_stale(p, "0", 640, 480) is False
        assert is_calibration_stale(p, "1", 640, 480) is True
        assert is_calibration_stale(p, "0", 1280, 720) is True

        updated = store.check_and_mark_stale("p1", "0", 1280, 720)
        assert updated.calibration_stale is True
    finally:
        store.close()


def test_calibration_start_panel_switches_profiles() -> None:
    app = QApplication.instance() or QApplication([])
    panel = CalibrationStartPanel()
    p1 = UserProfile("p1", "Desk Left", preferred_hand="left", mirror_preview=True, calibration_version=1)
    p2 = UserProfile("p2", "Desk Right", preferred_hand="right", mirror_preview=False, calibration_version=None)
    try:
        panel.set_profiles([p1, p2])
        assert "left" in panel.hand_label.text()
        assert "Mirrored" in panel.mirror_label.text()

        panel.profile_combo.setCurrentIndex(1)
        assert "right" in panel.hand_label.text()
        assert "Unmirrored" in panel.mirror_label.text()
        assert "stale or missing" in panel.calibration_status_label.text().lower()

        emitted: list[str] = []
        panel.start_calibration_requested.connect(emitted.append)
        panel.start_button.click()
        assert emitted == ["p2"]
    finally:
        panel.close()
        del app
