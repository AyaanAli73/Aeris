"""Versioned per-user SQLite storage with migrations & recovery (Part 14.4).

Design rules:
- Pure standard-library module (zero Qt, OpenCV, network, or OS-input imports).
- Separates ``profiles``, ``calibrations``, ``gesture_bindings``,
  ``trial_summaries`` (anonymized aggregate counts), and optional numerical
  ``pose_samples`` (zero raw photos/video/audio).
- Uses parameterized SQL, explicit transactions, and ``PRAGMA foreign_keys = ON``
  with deliberate ``ON DELETE CASCADE`` cleanup.
- NEVER stores ``Active`` session state, queued actions, passwords, API keys,
  raw webcam frames, or audio.
- Restores safe defaults on invalid settings with an explicit explanation.
- On database corruption, preserves the original file intact as a timestamped
  ``.corrupt.*.bak`` backup before initializing a clean fresh store.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aeris.control.session import SessionState
from aeris.services.profiles import (
    PROFILE_SCHEMA_VERSION,
    ProfileValidationError,
    UserProfile,
    validate_profile,
)

CURRENT_DB_SCHEMA_VERSION = 2
FORBIDDEN_COLUMN_SUBSTRINGS: tuple[str, ...] = (
    "password",
    "api_key",
    "secret",
    "token",
    "active_session",
    "queued_action",
    "raw_image",
    "audio_blob",
)


def default_app_data_db_path() -> Path:
    """Contain default writes strictly inside the per-user app-data folder."""
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        return Path(local_app) / "AERIS" / "aeris.sqlite"
    return Path.home() / ".local" / "share" / "aeris" / "aeris.sqlite"


@dataclass(frozen=True)
class DatabaseOpenResult:
    """Outcome of opening the local SQLite database."""

    db: "AerisDatabase"
    recovered_from_corruption: bool
    backup_path: Path | None
    note: str
    restored_session_state: SessionState = SessionState.PAUSED


@dataclass(frozen=True)
class ProfileDeleteReport:
    """Explicit confirmation & row-count summary for cascading profile delete."""

    deleted: bool
    reason: str
    profile_id: str
    removed_calibrations: int = 0
    removed_bindings: int = 0
    removed_trials: int = 0
    removed_samples: int = 0


def open_aeris_database(db_path: Path) -> DatabaseOpenResult:
    """Open local DB safely; preserve original file intact if corrupted."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        try:
            probe = sqlite3.connect(str(target))
            try:
                res = probe.execute("PRAGMA integrity_check").fetchone()
                if not res or str(res[0]).lower() != "ok":
                    raise sqlite3.DatabaseError(f"integrity_check failed: {res}")
            finally:
                probe.close()
        except sqlite3.DatabaseError as exc:
            stamp = int(time.time() * 1000)
            bak = target.with_name(f"{target.stem}.corrupt.{stamp}.bak")
            shutil.copy2(target, bak)
            target.unlink(missing_ok=True)
            db = AerisDatabase(target)
            return DatabaseOpenResult(
                db=db,
                recovered_from_corruption=True,
                backup_path=bak,
                note=(
                    f"Corrupt database preserved at {bak.name} ({exc}); "
                    "fresh default store created (session Paused)."
                ),
                restored_session_state=SessionState.PAUSED,
            )

    db = AerisDatabase(target)
    return DatabaseOpenResult(
        db=db,
        recovered_from_corruption=False,
        backup_path=None,
        note="ok",
        restored_session_state=SessionState.PAUSED,
    )


class AerisDatabase:
    """Versioned SQLite store with foreign keys, cascade delete, and safe defaults."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._migrate()

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    @staticmethod
    def restores_action_permission() -> bool:
        """Restoring local data NEVER restores active control or OS permission."""
        return False

    def schema_version(self) -> int:
        row = self._conn.execute(
            "SELECT version FROM schema_meta WHERE id = 1"
        ).fetchone()
        return int(row["version"]) if row is not None else 0

    def _migrate(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_meta (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    version INTEGER NOT NULL
                )
                """
            )
            # v1 base table (compatible with ProfileStore).
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS profiles (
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
                    pinch_close_threshold REAL,
                    pinch_release_threshold REAL,
                    schema_version INTEGER NOT NULL
                )
                """
            )
            cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(profiles)").fetchall()
            }
            if "pinch_close_threshold" not in cols:
                self._conn.execute("ALTER TABLE profiles ADD COLUMN pinch_close_threshold REAL")
            if "pinch_release_threshold" not in cols:
                self._conn.execute("ALTER TABLE profiles ADD COLUMN pinch_release_threshold REAL")

            # v2 separated tables with explicit cascading foreign keys.
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS calibrations (
                    cal_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    camera_id TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    reach_json TEXT NOT NULL,
                    pinch_close REAL,
                    pinch_release REAL,
                    stale INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gesture_bindings (
                    binding_id TEXT PRIMARY KEY,
                    profile_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    action_id TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 0,
                    validated INTEGER NOT NULL DEFAULT 0,
                    sample_count INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trial_summaries (
                    trial_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    target_count INTEGER NOT NULL,
                    hit_count INTEGER NOT NULL,
                    miss_count INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pose_samples (
                    sample_id TEXT PRIMARY KEY,
                    profile_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    label TEXT NOT NULL,
                    landmarks_json TEXT NOT NULL,
                    FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE
                )
                """
            )
            self._conn.execute(
                """
                INSERT INTO schema_meta (id, version) VALUES (1, ?)
                ON CONFLICT(id) DO UPDATE SET version = excluded.version
                """,
                (CURRENT_DB_SCHEMA_VERSION,),
            )

    def list_tables(self) -> tuple[str, ...]:
        rows = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        return tuple(str(r["name"]) for r in rows)

    def save_profile(self, profile: UserProfile) -> UserProfile:
        clean = validate_profile(profile)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO profiles (
                    profile_id, name, preferred_hand, camera_id,
                    analysis_width, analysis_height, mirror_preview,
                    marker_id, calibration_version, calibration_stale,
                    pinch_close_threshold, pinch_release_threshold, schema_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(profile_id) DO UPDATE SET
                    name = excluded.name,
                    preferred_hand = excluded.preferred_hand,
                    camera_id = excluded.camera_id,
                    analysis_width = excluded.analysis_width,
                    analysis_height = excluded.analysis_height,
                    mirror_preview = excluded.mirror_preview,
                    marker_id = excluded.marker_id,
                    calibration_version = excluded.calibration_version,
                    calibration_stale = excluded.calibration_stale,
                    pinch_close_threshold = excluded.pinch_close_threshold,
                    pinch_release_threshold = excluded.pinch_release_threshold,
                    schema_version = excluded.schema_version
                """,
                (
                    clean.profile_id,
                    clean.name,
                    clean.preferred_hand,
                    clean.camera_id,
                    clean.analysis_width,
                    clean.analysis_height,
                    1 if clean.mirror_preview else 0,
                    clean.marker_id,
                    clean.calibration_version,
                    1 if clean.calibration_stale else 0,
                    clean.pinch_close_threshold,
                    clean.pinch_release_threshold,
                    clean.schema_version,
                ),
            )
        return clean

    def load_profile_or_defaults(self, profile_id: str) -> tuple[UserProfile, str | None]:
        """Load validated profile; return safe defaults with explanation on invalid row."""
        row = self._conn.execute(
            "SELECT * FROM profiles WHERE profile_id = ?", (profile_id,)
        ).fetchone()
        if row is None:
            return (
                UserProfile(profile_id=profile_id, name="Default Profile"),
                f"Profile '{profile_id}' not found — safe defaults loaded (Paused).",
            )
        try:
            profile = UserProfile(
                profile_id=str(row["profile_id"]),
                name=str(row["name"]),
                preferred_hand=str(row["preferred_hand"]),
                camera_id=str(row["camera_id"]),
                analysis_width=int(row["analysis_width"]),
                analysis_height=int(row["analysis_height"]),
                mirror_preview=bool(int(row["mirror_preview"])),
                marker_id=int(row["marker_id"]),
                calibration_version=(
                    None if row["calibration_version"] is None else int(row["calibration_version"])
                ),
                calibration_stale=bool(int(row["calibration_stale"])),
                pinch_close_threshold=(
                    None if row["pinch_close_threshold"] is None else float(row["pinch_close_threshold"])
                ),
                pinch_release_threshold=(
                    None if row["pinch_release_threshold"] is None else float(row["pinch_release_threshold"])
                ),
                schema_version=int(row["schema_version"]),
            )
            return validate_profile(profile), None
        except (ProfileValidationError, ValueError, TypeError) as exc:
            return (
                UserProfile(
                    profile_id=profile_id,
                    name=str(row["name"]) or "Default Profile",
                    schema_version=PROFILE_SCHEMA_VERSION,
                ),
                f"Invalid saved settings ({exc}) — safe defaults restored (Paused).",
            )

    def record_calibration(
        self,
        profile_id: str,
        *,
        version: int,
        camera_id: str,
        width: int,
        height: int,
        reach: dict[str, Any],
        pinch_close: float | None = None,
        pinch_release: float | None = None,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO calibrations
                    (profile_id, version, camera_id, width, height, reach_json, pinch_close, pinch_release, stale)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (profile_id, int(version), camera_id, int(width), int(height), json.dumps(reach), pinch_close, pinch_release),
            )

    def record_binding(
        self,
        profile_id: str,
        *,
        binding_id: str,
        name: str,
        mode: str,
        action_id: str,
        enabled: bool = False,
        validated: bool = False,
        sample_count: int = 0,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO gesture_bindings
                    (binding_id, profile_id, name, mode, action_id, enabled, validated, sample_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (binding_id, profile_id, name, mode, action_id, 1 if enabled else 0, 1 if validated else 0, int(sample_count)),
            )

    def record_trial_summary(
        self,
        profile_id: str,
        *,
        mode: str,
        target_count: int,
        hit_count: int,
        miss_count: int,
        created_at: float | None = None,
    ) -> None:
        ts = time.time() if created_at is None else float(created_at)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO trial_summaries (profile_id, mode, target_count, hit_count, miss_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (profile_id, mode, int(target_count), int(hit_count), int(miss_count), ts),
            )

    def record_pose_sample(
        self,
        profile_id: str,
        *,
        sample_id: str,
        session_id: str,
        label: str,
        landmarks: list[list[float]],
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO pose_samples (sample_id, profile_id, session_id, label, landmarks_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (sample_id, profile_id, session_id, label, json.dumps(landmarks)),
            )

    def count_linked_records(self, profile_id: str) -> dict[str, int]:
        def _cnt(table: str) -> int:
            row = self._conn.execute(
                f"SELECT COUNT(*) AS c FROM {table} WHERE profile_id = ?", (profile_id,)
            ).fetchone()
            return int(row["c"])

        return {
            "calibrations": _cnt("calibrations"),
            "gesture_bindings": _cnt("gesture_bindings"),
            "trial_summaries": _cnt("trial_summaries"),
            "pose_samples": _cnt("pose_samples"),
        }

    def delete_profile_cascade(
        self,
        profile_id: str,
        *,
        confirmed: bool = False,
    ) -> ProfileDeleteReport:
        """Delete a profile and all linked rows only when explicitly confirmed."""
        if not confirmed:
            return ProfileDeleteReport(False, "confirmation_required", profile_id)
        counts = self.count_linked_records(profile_id)
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM profiles WHERE profile_id = ?", (profile_id,)
            )
        if cur.rowcount == 0:
            return ProfileDeleteReport(False, "profile_not_found", profile_id)
        return ProfileDeleteReport(
            deleted=True,
            reason="deleted_cascade",
            profile_id=profile_id,
            removed_calibrations=counts["calibrations"],
            removed_bindings=counts["gesture_bindings"],
            removed_trials=counts["trial_summaries"],
            removed_samples=counts["pose_samples"],
        )

    def reset_all_data(self, *, confirmed: bool = False) -> tuple[bool, str]:
        """Explicitly clear all stored local data inside a single transaction."""
        if not confirmed:
            return False, "confirmation_required"
        with self._conn:
            for tbl in ("pose_samples", "trial_summaries", "gesture_bindings", "calibrations", "profiles"):
                self._conn.execute(f"DELETE FROM {tbl}")
        return True, "reset_complete"

    def backup_to(self, dest_path: Path) -> Path:
        """Create a consistent SQLite backup copy."""
        target = Path(dest_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        dest_conn = sqlite3.connect(str(target))
        try:
            self._conn.backup(dest_conn)
        finally:
            dest_conn.close()
        return target

    def close(self) -> None:
        self._conn.close()
