"""Deterministic SQLite storage, migration & recovery tests (Part 14.4)."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

from aeris.control.session import SessionState
from aeris.services.database import (
    CURRENT_DB_SCHEMA_VERSION,
    FORBIDDEN_COLUMN_SUBSTRINGS,
    AerisDatabase,
    open_aeris_database,
)
from aeris.services.profiles import UserProfile


def test_schema_migration_two_profiles_cascade_delete_and_restart(tmp_path: Path) -> None:
    had_cv2 = "cv2" in sys.modules
    db_path = tmp_path / "aeris.sqlite"

    # Simulate an existing v1 database missing pinch columns and new v2 tables.
    v1 = sqlite3.connect(str(db_path))
    v1.execute(
        """
        CREATE TABLE profiles (
            profile_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            preferred_hand TEXT NOT NULL,
            camera_id TEXT NOT NULL,
            analysis_width INTEGER NOT NULL,
            analysis_height INTEGER NOT NULL,
            mirror_preview INTEGER NOT NULL,
            marker_id INTEGER NOT NULL,
            calibration_version INTEGER,
            calibration_stale INTEGER NOT NULL DEFAULT 0,
            schema_version INTEGER NOT NULL
        )
        """
    )
    v1.execute(
        "INSERT INTO profiles VALUES ('p1', 'Alice', 'right', '0', 640, 480, 1, 7, 1, 0, 1)"
    )
    v1.commit()
    v1.close()

    # Open migrates cleanly to v2 preserving p1.
    opened = open_aeris_database(db_path)
    assert not opened.recovered_from_corruption
    assert opened.restored_session_state is SessionState.PAUSED
    db = opened.db
    assert db.schema_version() == CURRENT_DB_SCHEMA_VERSION
    assert db.restores_action_permission() is False
    assert set(db.list_tables()) >= {
        "profiles",
        "calibrations",
        "gesture_bindings",
        "trial_summaries",
        "pose_samples",
        "schema_meta",
    }

    # Verify zero forbidden columns (passwords/keys/active sessions/raw media).
    for tbl in db.list_tables():
        cols = [str(r["name"]).lower() for r in db.connection.execute(f"PRAGMA table_info({tbl})").fetchall()]
        for col in cols:
            assert not any(bad in col for bad in FORBIDDEN_COLUMN_SUBSTRINGS)

    # Add second profile + linked records for both.
    db.save_profile(UserProfile(profile_id="p2", name="Bob", preferred_hand="left", camera_id="1"))
    for pid in ("p1", "p2"):
        db.record_calibration(pid, version=1, camera_id="0", width=640, height=480, reach={"x": [0.2, 0.8]})
        db.record_binding(pid, binding_id=f"b-{pid}", name="Canvas", mode="practice", action_id="open_canvas")
        db.record_trial_summary(pid, mode="practice", target_count=5, hit_count=4, miss_count=1)
        db.record_pose_sample(pid, sample_id=f"s-{pid}", session_id="ses1", label="three", landmarks=[[0.0, 0.0, 0.0]])

    # Delete requires explicit confirmation.
    refused = db.delete_profile_cascade("p1", confirmed=False)
    assert not refused.deleted and refused.reason == "confirmation_required"
    assert db.count_linked_records("p1")["calibrations"] == 1

    # Confirmed cascade delete removes p1 & linked records while preserving p2.
    deleted = db.delete_profile_cascade("p1", confirmed=True)
    assert deleted.deleted
    assert deleted.removed_calibrations == 1
    assert deleted.removed_bindings == 1
    assert deleted.removed_trials == 1
    assert deleted.removed_samples == 1
    assert db.count_linked_records("p1") == {
        "calibrations": 0,
        "gesture_bindings": 0,
        "trial_summaries": 0,
        "pose_samples": 0,
    }
    assert db.count_linked_records("p2")["calibrations"] == 1

    # Backup and restart preserve p2 settings while restoring NO action permission.
    bak = db.backup_to(tmp_path / "backup.sqlite")
    assert bak.is_file()
    db.close()

    reopened = open_aeris_database(db_path)
    assert reopened.restored_session_state is SessionState.PAUSED
    p2, warn = reopened.db.load_profile_or_defaults("p2")
    assert warn is None and p2.name == "Bob" and p2.preferred_hand == "left"
    assert reopened.db.restores_action_permission() is False
    reopened.db.close()
    assert ("cv2" in sys.modules) == had_cv2


def test_rollback_invalid_field_defaults_and_corruption_recovery(tmp_path: Path) -> None:
    db_path = tmp_path / "test.sqlite"
    db = AerisDatabase(db_path)
    db.save_profile(UserProfile(profile_id="u1", name="User One"))

    # Transaction rollback leaves no partial rows.
    try:
        with db.connection:
            db.connection.execute(
                "INSERT INTO trial_summaries (profile_id, mode, target_count, hit_count, miss_count, created_at) VALUES ('u1', 'practice', 5, 5, 0, 1.0)"
            )
            raise RuntimeError("simulated_crash")
    except RuntimeError:
        pass
    assert db.count_linked_records("u1")["trial_summaries"] == 0

    # Tampered invalid field restores safe defaults with explicit explanation.
    with db.connection:
        db.connection.execute("UPDATE profiles SET marker_id = 99 WHERE profile_id = 'u1'")
    restored, explanation = db.load_profile_or_defaults("u1")
    assert restored.marker_id == 7
    assert explanation is not None and "defaults" in explanation.lower()
    db.close()

    # Corrupt file is preserved intact as .corrupt.*.bak and fresh DB opens Paused.
    raw_bad = b"not a valid sqlite database file!!!"
    db_path.write_bytes(raw_bad)
    rec = open_aeris_database(db_path)
    assert rec.recovered_from_corruption is True
    assert rec.backup_path is not None and rec.backup_path.is_file()
    assert rec.backup_path.read_bytes() == raw_bad
    assert rec.restored_session_state is SessionState.PAUSED
    assert rec.db.schema_version() == CURRENT_DB_SCHEMA_VERSION
    rec.db.close()
