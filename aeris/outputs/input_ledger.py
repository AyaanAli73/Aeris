"""Serialized ownership ledger for inputs pressed by AERIS (Phase 7 Part 7.4).

Design rules:
- Tracks ONLY buttons and keys pressed by AERIS *after* successful down dispatch.
- Never releases keys or buttons owned by the user.
- Deduplicates press and release events by event_id.
- Cleanup (release_all) remains permitted even after normal output is revoked.
- Any failed release latches desktop output disabled and records the error.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from enum import Enum
from typing import Protocol


class InputKind(str, Enum):
    """Input resource type tracked in the ownership ledger."""

    MOUSE_BUTTON = "mouse_button"
    KEY = "key"


@dataclass(frozen=True)
class OwnedInput:
    """Record of one currently held input owned by AERIS."""

    input_id: str
    kind: InputKind
    epoch: int
    down_event_id: str


@dataclass(frozen=True)
class ReleaseReport:
    """Summary of cleanup release execution and queue cancellation."""

    released: tuple[str, ...]
    failed: tuple[tuple[str, str], ...]
    cancelled_pending_actions: int
    desktop_latched_disabled: bool


class InputAdapter(Protocol):
    """Adapter contract for sending down/up events (fake or future OS backend)."""

    def press(self, input_id: str, kind: InputKind) -> bool:
        ...

    def release(self, input_id: str, kind: InputKind) -> bool:
        ...


class RecordingFakeAdapter:
    """Deterministic recording test adapter with optional fault injection."""

    def __init__(
        self,
        *,
        fail_press_ids: set[str] | None = None,
        fail_release_ids: set[str] | None = None,
        raise_on_release_ids: set[str] | None = None,
    ) -> None:
        self.events: list[tuple[str, str, str]] = []
        self.fail_press_ids = set(fail_press_ids or ())
        self.fail_release_ids = set(fail_release_ids or ())
        self.raise_on_release_ids = set(raise_on_release_ids or ())

    def press(self, input_id: str, kind: InputKind) -> bool:
        if input_id in self.fail_press_ids:
            return False
        self.events.append(("down", input_id, kind.value))
        return True

    def release(self, input_id: str, kind: InputKind) -> bool:
        if input_id in self.raise_on_release_ids:
            raise RuntimeError(f"Simulated release exception for {input_id}")
        if input_id in self.fail_release_ids:
            return False
        self.events.append(("up", input_id, kind.value))
        return True


class InputLedger:
    """Thread-safe ownership ledger serializing down, up, and cleanup releases."""

    def __init__(self, adapter: InputAdapter) -> None:
        self._adapter = adapter
        self._lock = threading.RLock()
        self._owned: dict[str, OwnedInput] = {}
        self._seen_down_ids: set[str] = set()
        self._seen_up_ids: set[str] = set()
        self._failed_releases: list[tuple[str, str]] = []
        self._desktop_latched_disabled = False

    @property
    def desktop_latched_disabled(self) -> bool:
        with self._lock:
            return self._desktop_latched_disabled

    def owned_inputs(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._owned.keys()))

    def is_owned(self, input_id: str) -> bool:
        with self._lock:
            return input_id in self._owned

    def owned_epoch(self, input_id: str) -> int | None:
        with self._lock:
            rec = self._owned.get(input_id)
            return rec.epoch if rec is not None else None

    def failed_releases(self) -> tuple[tuple[str, str], ...]:
        with self._lock:
            return tuple(self._failed_releases)

    def press_owned(
        self,
        event_id: str,
        input_id: str,
        kind: InputKind,
        epoch: int,
    ) -> bool:
        """Dispatch down event and record ownership ONLY if dispatch succeeded."""
        with self._lock:
            if event_id in self._seen_down_ids or input_id in self._owned:
                return False
            self._seen_down_ids.add(event_id)
            try:
                ok = bool(self._adapter.press(input_id, kind))
            except Exception:  # noqa: BLE001
                return False
            if not ok:
                return False
            self._owned[input_id] = OwnedInput(
                input_id=input_id,
                kind=kind,
                epoch=epoch,
                down_event_id=event_id,
            )
            return True

    def release_owned(self, event_id: str, input_id: str) -> bool:
        """Release one input ONLY if AERIS owns it (never touches user-owned inputs)."""
        with self._lock:
            if event_id in self._seen_up_ids:
                return False
            owned = self._owned.get(input_id)
            if owned is None:
                return False
            self._seen_up_ids.add(event_id)
            try:
                ok = bool(self._adapter.release(owned.input_id, owned.kind))
            except Exception as exc:  # noqa: BLE001
                self._failed_releases.append((owned.input_id, type(exc).__name__))
                self._desktop_latched_disabled = True
                return False
            if not ok:
                self._failed_releases.append((owned.input_id, "release_returned_false"))
                self._desktop_latched_disabled = True
                return False
            self._owned.pop(input_id, None)
            return True

    def release_all(
        self,
        reason: str = "cleanup",
        pending_cancelled: int = 0,
    ) -> ReleaseReport:
        """Release all AERIS-owned inputs exactly once (allowed even when revoked)."""
        del reason
        released: list[str] = []
        failed: list[tuple[str, str]] = []

        with self._lock:
            snapshot = list(self._owned.values())
            for owned in snapshot:
                try:
                    ok = bool(self._adapter.release(owned.input_id, owned.kind))
                except Exception as exc:  # noqa: BLE001
                    err = (owned.input_id, type(exc).__name__)
                    failed.append(err)
                    self._failed_releases.append(err)
                    self._desktop_latched_disabled = True
                    continue
                if not ok:
                    err = (owned.input_id, "release_returned_false")
                    failed.append(err)
                    self._failed_releases.append(err)
                    self._desktop_latched_disabled = True
                    continue
                self._owned.pop(owned.input_id, None)
                released.append(owned.input_id)

            return ReleaseReport(
                released=tuple(released),
                failed=tuple(failed),
                cancelled_pending_actions=int(pending_cancelled),
                desktop_latched_disabled=self._desktop_latched_disabled,
            )
