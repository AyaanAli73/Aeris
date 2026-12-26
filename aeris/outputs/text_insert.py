"""Guarded text insertion for Practice and verified external editors (Phase 9 Part 9.5).

Design rules:
- Standard-library only (no Qt, OpenCV, clipboard auto-writes, or OS input).
- Internal **practice editor** is the default destination; external insertion
  is disabled by default (opt-in only).
- For external targets, snapshots ``TargetFieldIdentity`` (``hwnd``,
  ``process_id``, ``window_class``, ``field_id``, ``field_kind``) before the
  keyboard opens and **revalidates** at commit time. Never relies on window
  title alone, never changes focus secretly, and never sends trailing Enter
  as auto-submit.
- Blocks ``PASSWORD``, ``PAYMENT``, ``SECURE_SENSITIVE``, and ``UNKNOWN`` field
  types as well as elevated/UAC or secure-desktop targets.
- On ANY blocked/failed insertion, preserves the draft (``keep_draft=True``)
  and offers deliberate manual copy (``offer_manual_copy=True``).
- Consumes exactly one single-use ``confirmation_id`` per insertion and rejects
  stale epochs.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from aeris.control.session import SessionMode


class FieldKind(str, Enum):
    """Classified destination field type inspected before insertion."""

    PLAIN_TEXT = "plain_text"
    PASSWORD = "password"
    PAYMENT = "payment"
    SECURE_SENSITIVE = "secure_sensitive"
    UNKNOWN = "unknown"


BLOCKED_FIELD_KINDS: frozenset[FieldKind] = frozenset(
    {
        FieldKind.PASSWORD,
        FieldKind.PAYMENT,
        FieldKind.SECURE_SENSITIVE,
        FieldKind.UNKNOWN,
    }
)


@dataclass(frozen=True)
class TargetFieldIdentity:
    """Verified identity of a destination window and input field."""

    hwnd: int
    process_id: int
    window_title: str
    window_class: str
    field_id: str
    field_kind: FieldKind
    is_elevated: bool = False
    is_secure_desktop: bool = False

    def display_label(self) -> str:
        title = self.window_title or "Untitled"
        return f"{title} [{self.field_kind.value}:{self.field_id}]"


@dataclass(frozen=True)
class InsertResult:
    """Explicit outcome of one Insert attempt."""

    inserted: bool
    destination: str  # "practice" | "external" | "none"
    keep_draft: bool
    offer_manual_copy: bool
    inserted_text: str
    reason: str


class TextInsertBackend(Protocol):
    """Adapter contract for internal practice or external plain-text editors."""

    def current_target(self) -> TargetFieldIdentity | None:
        ...

    def insert_text(self, text: str) -> tuple[bool, str]:
        ...


class RecordingPracticeTextBackend:
    """Internal practice editor sink (never sends OS keystrokes)."""

    def __init__(self) -> None:
        self.inserted_texts: list[str] = []

    def current_target(self) -> TargetFieldIdentity:
        return TargetFieldIdentity(
            hwnd=0,
            process_id=0,
            window_title="AERIS Practice Editor",
            window_class="PracticeWidget",
            field_id="practice_editor",
            field_kind=FieldKind.PLAIN_TEXT,
        )

    def insert_text(self, text: str) -> tuple[bool, str]:
        self.inserted_texts.append(text)
        return True, "ok"


class FakeExternalTextBackend:
    """Deterministic fake external editor backend for safe cross-platform tests."""

    def __init__(
        self,
        *,
        target: TargetFieldIdentity | None = None,
        fail_reason: str | None = None,
    ) -> None:
        self.target = target
        self.fail_reason = fail_reason
        self.inserted_texts: list[str] = []
        self.focus_change_attempts = 0

    def current_target(self) -> TargetFieldIdentity | None:
        return self.target

    def insert_text(self, text: str) -> tuple[bool, str]:
        if self.fail_reason is not None:
            return False, self.fail_reason
        self.inserted_texts.append(text)
        return True, "ok"


def validate_external_target(
    expected: TargetFieldIdentity | None,
    current: TargetFieldIdentity | None,
) -> tuple[bool, str]:
    """Revalidate window & field identity strictly (never title-only)."""
    if expected is None or current is None:
        return False, "unknown_target"
    if current.is_secure_desktop:
        return False, "blocked_secure_desktop"
    if current.is_elevated:
        return False, "blocked_elevated_window"
    if current.hwnd == 0 or current.process_id == 0 or not current.field_id:
        return False, "incomplete_target_identity"
    if current.field_kind in BLOCKED_FIELD_KINDS:
        return False, f"blocked_field:{current.field_kind.value}"

    # Strict identity match across hwnd, process_id, window_class AND field_id.
    if (
        current.hwnd != expected.hwnd
        or current.process_id != expected.process_id
        or current.window_class != expected.window_class
        or current.field_id != expected.field_id
    ):
        return False, "destination_changed"

    return True, "target_verified"


class TextInsertService:
    """Coordinates single-use confirmation, target revalidation & safe draft keeping."""

    def __init__(
        self,
        practice_backend: TextInsertBackend | None = None,
        external_backend: TextInsertBackend | None = None,
        *,
        external_enabled: bool = False,
    ) -> None:
        self.practice_backend = practice_backend if practice_backend is not None else RecordingPracticeTextBackend()
        self.external_backend = external_backend
        self.external_enabled = bool(external_enabled) and external_backend is not None

        self._expected_target: TargetFieldIdentity | None = None
        self._consumed_confirmations: set[str] = set()
        self._issued_confirmations: dict[str, int] = {}
        self._confirm_counter = 0

    @property
    def expected_target(self) -> TargetFieldIdentity | None:
        return self._expected_target

    def set_verified_target(self, target: TargetFieldIdentity | None) -> tuple[bool, str]:
        """Snapshot destination identity before opening the keyboard."""
        if target is None:
            self._expected_target = None
            return False, "unknown_target"
        ok, reason = validate_external_target(target, target)
        if not ok:
            self._expected_target = None
            return False, reason
        self._expected_target = target
        return True, "target_verified"

    def issue_confirmation(self, epoch: int) -> str:
        """Create one single-use confirmation token bound to ``epoch``."""
        self._confirm_counter += 1
        token = f"ins-e{epoch}-{self._confirm_counter}"
        self._issued_confirmations[token] = epoch
        return token

    def _consume_confirmation(self, token: str, current_epoch: int) -> tuple[bool, str]:
        if not token or token in self._consumed_confirmations:
            return False, "duplicate_confirmation"
        issued_epoch = self._issued_confirmations.get(token)
        if issued_epoch is None:
            return False, "missing_confirmation"
        if issued_epoch != current_epoch:
            return False, "stale_epoch"
        self._consumed_confirmations.add(token)
        return True, "ok"

    def insert_to_practice(
        self,
        text: str,
        *,
        confirmation_id: str,
        epoch: int,
        current_epoch: int,
        session_active: bool = True,
        mode: SessionMode = SessionMode.KEYBOARD,
    ) -> InsertResult:
        """Insert draft text once into the internal practice editor (no auto-submit)."""
        if epoch != current_epoch:
            return InsertResult(False, "none", True, False, "", "stale_epoch")
        if mode is not SessionMode.KEYBOARD:
            return InsertResult(False, "none", True, False, "", "mode_not_keyboard")
        if not session_active:
            return InsertResult(False, "none", True, False, "", "session_not_active")
        ok_conf, conf_reason = self._consume_confirmation(confirmation_id, current_epoch)
        if not ok_conf:
            return InsertResult(False, "none", True, False, "", conf_reason)

        ok, reason = self.practice_backend.insert_text(text)
        if not ok:
            return InsertResult(False, "none", True, True, "", reason)
        return InsertResult(True, "practice", False, False, text, "inserted_practice")

    def insert_to_external(
        self,
        text: str,
        *,
        confirmation_id: str,
        epoch: int,
        current_epoch: int,
        session_active: bool = True,
        lock_valid: bool = True,
        hotkey_ready: bool = True,
        mode: SessionMode = SessionMode.KEYBOARD,
    ) -> InsertResult:
        """Revalidate destination & insert once; keep draft & offer copy on any block."""
        if not self.external_enabled or self.external_backend is None:
            return InsertResult(False, "none", True, True, "", "external_insert_disabled")
        if epoch != current_epoch:
            return InsertResult(False, "none", True, True, "", "stale_epoch")
        if mode is not SessionMode.KEYBOARD:
            return InsertResult(False, "none", True, True, "", "mode_not_keyboard")
        if not session_active:
            return InsertResult(False, "none", True, True, "", "session_not_active")
        if not hotkey_ready:
            return InsertResult(False, "none", True, True, "", "hotkey_not_ready")
        if not lock_valid:
            return InsertResult(False, "none", True, True, "", "lock_invalid")

        ok_conf, conf_reason = self._consume_confirmation(confirmation_id, current_epoch)
        if not ok_conf:
            return InsertResult(False, "none", True, True, "", conf_reason)

        try:
            current = self.external_backend.current_target()
        except Exception:  # noqa: BLE001
            self.external_enabled = False
            return InsertResult(False, "none", True, True, "", "target_query_failed")

        ok_target, target_reason = validate_external_target(self._expected_target, current)
        if not ok_target:
            return InsertResult(False, "none", True, True, "", target_reason)

        ok, reason = self.external_backend.insert_text(text)
        if not ok:
            # Disable external insertion on permission/adapter failure; keep draft intact.
            self.external_enabled = False
            return InsertResult(False, "none", True, True, "", reason)

        return InsertResult(True, "external", False, False, text, "inserted_external")

    def build_manual_copy_text(self, text: str) -> str:
        """Return plain draft text for an explicit user Copy action (never auto-copies)."""
        return text
