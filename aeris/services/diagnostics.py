"""Non-content diagnostics logger & independent privacy controls (Part 14.5).

Design rules:
- Pure standard-library module (zero Qt, OpenCV, network, or OS-input imports).
- Default logs store **timings, counts, and short reason codes ONLY** —
  never raw media, typed drafts, transcripts, screen crops, API keys, tokens,
  or personal filesystem paths.
- ``PrivacyPermissions`` gives camera, microphone, screen crop, and cloud
  separate OFF-by-default controls. Disabling camera or mic immediately calls
  release callbacks; disabling cloud immediately invalidates pending approvals.
- ``export_redacted_json`` writes atomically via strict allowlist projection.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DIAGNOSTIC_SCHEMA_VERSION = "aeris_diagnostics_v1"

_SAFE_CODE_RE = re.compile(r"^[a-zA-Z0-9_.:-]{1,40}$")
_SENSITIVE_SUBSTRINGS: tuple[str, ...] = (
    "aiza",
    "sk-",
    "gemini_api_key",
    "api_key",
    "password",
    "secret",
    "token",
    "bearer",
    "users\\",
    "users/",
    "c:\\",
    "d:\\",
    "draft",
    "transcript",
    "sentinel",
)

FORBIDDEN_EXPORT_KEYS: frozenset[str] = frozenset(
    {
        "draft",
        "draft_text",
        "transcript",
        "question",
        "crop",
        "crop_bytes",
        "frame",
        "video",
        "audio",
        "image",
        "api_key",
        "gemini_api_key",
        "password",
        "secret",
        "token",
        "path",
        "file_path",
        "email",
        "user",
        "username",
    }
)


def _sanitize_code(raw: str | None, fallback: str = "ok") -> str:
    if not raw:
        return fallback
    text = str(raw).strip()
    lower = text.lower()
    if any(tok in lower for tok in _SENSITIVE_SUBSTRINGS):
        return "redacted"
    if not _SAFE_CODE_RE.match(text):
        return "redacted"
    return text


def is_shortcut_allowed(mode_id: str, enabled_modes: frozenset[str]) -> bool:
    """Block shortcuts belonging to hidden or unselected modes."""
    return mode_id in enabled_modes


@dataclass(frozen=True)
class DiagnosticEvent:
    """Strictly non-content diagnostic event record."""

    event_type: str
    timestamp_ms: int
    count: int
    duration_ms: float | None
    reason_code: str


class DiagnosticLog:
    """Bounded in-memory allowlist-only diagnostic event log."""

    def __init__(self, *, max_events: int = 500) -> None:
        if max_events < 1:
            raise ValueError("max_events must be >= 1.")
        self.max_events = int(max_events)
        self._events: list[DiagnosticEvent] = []

    def record(
        self,
        event_type: str,
        *,
        count: int = 1,
        duration_ms: float | None = None,
        reason_code: str = "ok",
        timestamp_ms: int | None = None,
    ) -> DiagnosticEvent:
        safe_type = _sanitize_code(event_type, fallback="event")
        safe_reason = _sanitize_code(reason_code, fallback="ok")
        safe_count = max(0, int(count))
        safe_dur: float | None = None
        if duration_ms is not None and not isinstance(duration_ms, bool) and math.isfinite(duration_ms) and duration_ms >= 0.0:
            safe_dur = round(float(duration_ms), 3)
        ts = int(time.monotonic() * 1000) if timestamp_ms is None else int(timestamp_ms)

        ev = DiagnosticEvent(
            event_type=safe_type,
            timestamp_ms=ts,
            count=safe_count,
            duration_ms=safe_dur,
            reason_code=safe_reason,
        )
        self._events.append(ev)
        if len(self._events) > self.max_events:
            self._events = self._events[-self.max_events :]
        return ev

    def clear(self) -> int:
        dropped = len(self._events)
        self._events.clear()
        return dropped

    def build_redacted_summary(
        self,
        *,
        extra_fields: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build strict allowlist summary excluding all personal content & secrets."""
        totals_by_type: dict[str, int] = {}
        reason_counts: dict[str, int] = {}
        durations: list[float] = []
        serialized_events: list[dict[str, Any]] = []

        for ev in self._events:
            totals_by_type[ev.event_type] = totals_by_type.get(ev.event_type, 0) + ev.count
            reason_counts[ev.reason_code] = reason_counts.get(ev.reason_code, 0) + 1
            if ev.duration_ms is not None:
                durations.append(ev.duration_ms)
            serialized_events.append(
                {
                    "event_type": ev.event_type,
                    "timestamp_ms": ev.timestamp_ms,
                    "count": ev.count,
                    "duration_ms": ev.duration_ms,
                    "reason_code": ev.reason_code,
                }
            )

        summary: dict[str, Any] = {
            "schema": DIAGNOSTIC_SCHEMA_VERSION,
            "exported_at_ms": int(time.monotonic() * 1000),
            "event_count": len(self._events),
            "totals_by_type": totals_by_type,
            "reason_counts": reason_counts,
            "avg_duration_ms": round(sum(durations) / len(durations), 3) if durations else None,
            "contains_personal_content": False,
            "contains_credentials": False,
            "events": serialized_events,
        }

        # Drop ANY forbidden or non-numeric/unsafe extra metadata strictly.
        if extra_fields:
            safe_meta: dict[str, Any] = {}
            for k, v in extra_fields.items():
                key_l = str(k).strip().lower()
                if key_l in FORBIDDEN_EXPORT_KEYS or any(bad in key_l for bad in _SENSITIVE_SUBSTRINGS):
                    continue
                if isinstance(v, (bool, int)):
                    safe_meta[_sanitize_code(k, "meta")] = v
                elif isinstance(v, float) and math.isfinite(v):
                    safe_meta[_sanitize_code(k, "meta")] = round(v, 3)
            if safe_meta:
                summary["counts_meta"] = safe_meta
        return summary

    def export_redacted_json(
        self,
        path: str | Path,
        *,
        extra_fields: dict[str, Any] | None = None,
    ) -> tuple[bool, str]:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.build_redacted_summary(extra_fields=extra_fields)
        encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
        fd, tmp_name = tempfile.mkstemp(prefix=".aeris_diag_", suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, target)
        except OSError:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            return False, "write_failed"
        return True, "exported"


class PrivacyPermissions:
    """Four independent OFF-by-default privacy controls with instant revocation."""

    def __init__(
        self,
        *,
        on_release_camera: Callable[[], None] | None = None,
        on_release_mic: Callable[[], None] | None = None,
        on_invalidate_cloud: Callable[[], None] | None = None,
    ) -> None:
        self.camera_enabled = False
        self.microphone_enabled = False
        self.screen_crop_enabled = False
        self.cloud_online_enabled = False

        self.cloud_epoch = 0
        self.pending_approval_token: str | None = None
        self.camera_revocations = 0
        self.mic_revocations = 0
        self.cloud_revocations = 0

        self._on_release_camera = on_release_camera
        self._on_release_mic = on_release_mic
        self._on_invalidate_cloud = on_invalidate_cloud

    def set_camera(self, enabled: bool) -> None:
        enabled_b = bool(enabled)
        if not enabled_b and self.camera_enabled:
            self.camera_revocations += 1
            if self._on_release_camera is not None:
                self._on_release_camera()
        self.camera_enabled = enabled_b

    def set_microphone(self, enabled: bool) -> None:
        enabled_b = bool(enabled)
        if not enabled_b and self.microphone_enabled:
            self.mic_revocations += 1
            if self._on_release_mic is not None:
                self._on_release_mic()
        self.microphone_enabled = enabled_b

    def set_screen_crop(self, enabled: bool) -> None:
        enabled_b = bool(enabled)
        if not enabled_b:
            self.pending_approval_token = None
        self.screen_crop_enabled = enabled_b

    def set_cloud_online(self, enabled: bool) -> None:
        enabled_b = bool(enabled)
        if not enabled_b:
            self.pending_approval_token = None
            self.cloud_epoch += 1
            self.cloud_revocations += 1
            if self._on_invalidate_cloud is not None:
                self._on_invalidate_cloud()
        self.cloud_online_enabled = enabled_b

    def approve_single_cloud_request(self, token: str) -> tuple[bool, int, str]:
        if not self.screen_crop_enabled:
            return False, self.cloud_epoch, "screen_crop_disabled"
        if not self.cloud_online_enabled:
            return False, self.cloud_epoch, "cloud_disabled"
        if not token or not token.strip():
            return False, self.cloud_epoch, "empty_token"
        self.pending_approval_token = token
        return True, self.cloud_epoch, "approved_once"

    def is_cloud_approval_valid(self, token: str, epoch: int) -> bool:
        return (
            self.screen_crop_enabled
            and self.cloud_online_enabled
            and self.pending_approval_token == token
            and self.cloud_epoch == epoch
        )

    def reset_all(self) -> None:
        self.set_camera(False)
        self.set_microphone(False)
        self.set_screen_crop(False)
        self.set_cloud_online(False)
        self.pending_approval_token = None
