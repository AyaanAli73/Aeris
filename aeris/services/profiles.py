"""SQLite-backed user profile storage for Phase 6 Part 6.1.

Design rules:
- Stores preferences only (preferred hand, camera ID, analysis resolution,
  mirror setting, marker ID, optional calibration version).
- NEVER stores or restores a live active session state.
- Strictly validates marker IDs (7 or 23) and schema version; never silently
  migrates invalid marker IDs.
- Marks existing calibration stale whenever camera device or source analysis
  resolution changes.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, replace
from pathlib import Path

from aeris.config import ALLOWED_PREFERRED_HANDS
from aeris.control.calibration import PinchThresholds, validate_pinch_thresholds
from aeris.vision.types import ALLOWED_MARKER_IDS

PROFILE_SCHEMA_VERSION = 1


class ProfileValidationError(ValueError):
    """Raised when a profile contains invalid or unsupported values."""


@dataclass(frozen=True)
class UserProfile:
    """Immutable local user profile (preferences only, no live session state)."""

    profile_id: str
    name: str
    preferred_hand: str = "auto"
    camera_id: str = "0"
    analysis_width: int = 640
    analysis_height: int = 480
    mirror_preview: bool = True
    marker_id: int = 7
    calibration_version: int | None = None
    calibration_stale: bool = False
    pinch_close_threshold: float | None = None
    pinch_release_threshold: float | None = None
    schema_version: int = PROFILE_SCHEMA_VERSION


def validate_profile(profile: UserProfile) -> UserProfile:
    """Validate all profile fields strictly; raise ProfileValidationError on failure."""
    if not isinstance(profile.profile_id, str) or not profile.profile_id.strip():
        raise ProfileValidationError("profile_id must be a non-empty string.")
    if not isinstance(profile.name, str) or not profile.name.strip():
        raise ProfileValidationError("name must be a non-empty string.")
    if profile.preferred_hand not in ALLOWED_PREFERRED_HANDS:
        allowed = ", ".join(ALLOWED_PREFERRED_HANDS)
        raise ProfileValidationError(
            f"preferred_hand must be one of ({allowed}), got {profile.preferred_hand!r}."
        )
    if not isinstance(profile.camera_id, str) or not profile.camera_id.strip():
        raise ProfileValidationError("camera_id must be a non-empty string.")
    if (
        isinstance(profile.analysis_width, bool)
        or not isinstance(profile.analysis_width, int)
        or profile.analysis_width <= 0
    ):
        raise ProfileValidationError("analysis_width must be a positive integer.")
    if (
        isinstance(profile.analysis_height, bool)
        or not isinstance(profile.analysis_height, int)
        or profile.analysis_height <= 0
    ):
        raise ProfileValidationError("analysis_height must be a positive integer.")
    if not isinstance(profile.mirror_preview, bool):
        raise ProfileValidationError("mirror_preview must be a boolean.")
    if (
        isinstance(profile.marker_id, bool)
        or not isinstance(profile.marker_id, int)
        or profile.marker_id not in ALLOWED_MARKER_IDS
    ):
        allowed_m = ", ".join(str(m) for m in ALLOWED_MARKER_IDS)
        raise ProfileValidationError(
            f"marker_id must be one of ({allowed_m}), got {profile.marker_id!r}. "
            "Unsupported marker IDs are rejected instead of silently migrated."
        )
    if profile.calibration_version is not None and (
        isinstance(profile.calibration_version, bool)
        or not isinstance(profile.calibration_version, int)
        or profile.calibration_version < 0
    ):
        raise ProfileValidationError("calibration_version must be a non-negative integer or None.")
    if not isinstance(profile.calibration_stale, bool):
        raise ProfileValidationError("calibration_stale must be a boolean.")
    if (profile.pinch_close_threshold is None) != (profile.pinch_release_threshold is None):
        raise ProfileValidationError(
            "pinch_close_threshold and pinch_release_threshold must both be set or both None."
        )
    if profile.pinch_close_threshold is not None and profile.pinch_release_threshold is not None:
        try:
            validate_pinch_thresholds(
                profile.pinch_close_threshold,
                profile.pinch_release_threshold,
            )
        except ValueError as exc:
            raise ProfileValidationError(str(exc)) from exc
    if (
        isinstance(profile.schema_version, bool)
        or profile.schema_version != PROFILE_SCHEMA_VERSION
    ):
        raise ProfileValidationError(
            f"Unsupported profile schema_version: {profile.schema_version!r} "
            f"(expected {PROFILE_SCHEMA_VERSION})."
        )
    return profile


def is_calibration_stale(
    profile: UserProfile,
    active_camera_id: str,
    active_width: int,
    active_height: int,
) -> bool:
    """Return True if calibration is missing, flagged stale, or camera/res changed."""
    if profile.calibration_stale or profile.calibration_version is None:
        return True
    if profile.camera_id != active_camera_id:
        return True
    if (profile.analysis_width, profile.analysis_height) != (active_width, active_height):
        return True
    return False


class ProfileStore:
    """Per-user SQLite store for AERIS profiles (no active session state stored)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._ensure_schema()

    def _ensure_schema(self) -> None:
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
        # Safe additive migration for existing Part 6.1 databases.
        cols = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(profiles)").fetchall()
        }
        if "pinch_close_threshold" not in cols:
            self._conn.execute("ALTER TABLE profiles ADD COLUMN pinch_close_threshold REAL")
        if "pinch_release_threshold" not in cols:
            self._conn.execute("ALTER TABLE profiles ADD COLUMN pinch_release_threshold REAL")
        self._conn.commit()

    def _row_to_profile(self, row: sqlite3.Row) -> UserProfile:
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
                None
                if row["pinch_close_threshold"] is None
                else float(row["pinch_close_threshold"])
            ),
            pinch_release_threshold=(
                None
                if row["pinch_release_threshold"] is None
                else float(row["pinch_release_threshold"])
            ),
            schema_version=int(row["schema_version"]),
        )
        return validate_profile(profile)

    def save_profile(self, profile: UserProfile) -> UserProfile:
        """Validate and upsert a profile into SQLite."""
        clean = validate_profile(profile)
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
        self._conn.commit()
        return clean

    def get_profile(self, profile_id: str) -> UserProfile | None:
        row = self._conn.execute(
            "SELECT * FROM profiles WHERE profile_id = ?",
            (profile_id,),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_profile(row)

    def get_profile_or_defaults(self, profile_id: str) -> tuple[UserProfile, str | None]:
        """Return validated profile or safe defaults + explanation on invalid fields."""
        try:
            prof = self.get_profile(profile_id)
        except (ProfileValidationError, ValueError, TypeError) as exc:
            return (
                UserProfile(profile_id=profile_id, name="Default Profile"),
                f"Invalid saved settings ({exc}) — safe defaults restored.",
            )
        if prof is None:
            return (
                UserProfile(profile_id=profile_id, name="Default Profile"),
                f"Profile '{profile_id}' not found — safe defaults loaded.",
            )
        return prof, None

    def list_profiles(self) -> tuple[UserProfile, ...]:
        rows = self._conn.execute("SELECT * FROM profiles ORDER BY name ASC, profile_id ASC").fetchall()
        return tuple(self._row_to_profile(r) for r in rows)

    def delete_profile(self, profile_id: str) -> bool:
        cur = self._conn.execute("DELETE FROM profiles WHERE profile_id = ?", (profile_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def check_and_mark_stale(
        self,
        profile_id: str,
        active_camera_id: str,
        active_width: int,
        active_height: int,
    ) -> UserProfile:
        """Mark calibration stale in storage if camera ID or resolution changed."""
        profile = self.get_profile(profile_id)
        if profile is None:
            raise ProfileValidationError(f"Profile not found: {profile_id!r}.")
        stale = is_calibration_stale(profile, active_camera_id, active_width, active_height)
        if stale and not profile.calibration_stale:
            updated = replace(profile, calibration_stale=True)
            return self.save_profile(updated)
        return profile

    def save_pinch_thresholds(
        self,
        profile_id: str,
        thresholds: PinchThresholds,
        active_camera_id: str,
        active_width: int,
        active_height: int,
    ) -> UserProfile:
        """Atomically persist validated pinch thresholds, camera metadata, and bumped version."""
        validate_pinch_thresholds(thresholds.close_threshold, thresholds.release_threshold)
        profile = self.get_profile(profile_id)
        if profile is None:
            raise ProfileValidationError(f"Profile not found: {profile_id!r}.")
        next_version = (profile.calibration_version or 0) + 1
        updated = replace(
            profile,
            camera_id=active_camera_id,
            analysis_width=active_width,
            analysis_height=active_height,
            calibration_version=next_version,
            calibration_stale=False,
            pinch_close_threshold=thresholds.close_threshold,
            pinch_release_threshold=thresholds.release_threshold,
        )
        with self._conn:
            self.save_profile(updated)
        return updated

    def close(self) -> None:
        self._conn.close()
