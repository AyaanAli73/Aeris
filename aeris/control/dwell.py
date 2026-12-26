"""Optional dwell-to-select controller for virtual keyboard (Phase 9 Part 9.3).

Design rules:
- Pure standard-library module (no Qt, OpenCV, MediaPipe, or OS input imports).
- Uses monotonic elapsed time passed explicitly via ``timestamp_s`` (no
  wall-clock sleep calls).
- Default trial interval is ``850 ms`` (``DEFAULT_DWELL_INTERVAL_S = 0.850``),
  adjustable per user preference within safe bounds.
- Tracks stable key ID, session epoch, ``layout_version``, and start timestamp.
- Leaving the key, changing layout, losing lock, switching mode, Stop, or a
  pinch conflict resets dwell progress to ``0.0`` immediately.
- After committing one selection, latches that key until the pointer exits and
  re-enters — holding past multiple intervals never auto-repeats.
- Mutually exclusive with pinch selection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from aeris.control.session import SessionMode

DEFAULT_DWELL_INTERVAL_S = 0.850  # trial default (850 ms)
MIN_DWELL_INTERVAL_S = 0.250
MAX_DWELL_INTERVAL_S = 3.000


class SelectionMethod(str, Enum):
    """Mutually exclusive virtual-keyboard activation method."""

    PINCH = "pinch"
    DWELL = "dwell"


@dataclass(frozen=True)
class DwellResult:
    """Immutable per-frame outcome of dwell key selection."""

    active_key_id: str | None
    progress: float
    elapsed_s: float
    committed_key_id: str | None
    latched_until_exit: bool
    cancelled: bool
    reason: str


class DwellSelector:
    """Monotonic dwell selector with exit-before-repeat latching."""

    def __init__(
        self,
        *,
        interval_s: float = DEFAULT_DWELL_INTERVAL_S,
        enabled: bool = False,
    ) -> None:
        self.interval_s = self._validate_interval(interval_s)
        self.enabled = bool(enabled)

        self._active_epoch: int | None = None
        self._last_sequence: int | None = None
        self._active_key_id: str | None = None
        self._started_at_s: float | None = None
        self._frozen_layout_version: int | None = None
        self._latched_key_id: str | None = None
        self.commit_count = 0

    @staticmethod
    def _validate_interval(interval_s: float) -> float:
        if (
            isinstance(interval_s, bool)
            or not math.isfinite(interval_s)
            or not (MIN_DWELL_INTERVAL_S <= float(interval_s) <= MAX_DWELL_INTERVAL_S)
        ):
            raise ValueError(
                f"interval_s must be finite and in [{MIN_DWELL_INTERVAL_S}, {MAX_DWELL_INTERVAL_S}]."
            )
        return float(interval_s)

    def set_interval_s(self, interval_s: float) -> None:
        self.interval_s = self._validate_interval(interval_s)
        # Restart any active timer cleanly when user adjusts interval.
        self._reset_timer()

    def _reset_timer(self) -> None:
        self._active_key_id = None
        self._started_at_s = None
        self._frozen_layout_version = None

    def cancel(self, reason: str = "cancelled") -> DwellResult:
        """Cancel active dwell immediately (e.g. Stop, hide, mode/layout change)."""
        had_active = self._active_key_id is not None
        self._reset_timer()
        return DwellResult(
            active_key_id=None,
            progress=0.0,
            elapsed_s=0.0,
            committed_key_id=None,
            latched_until_exit=self._latched_key_id is not None,
            cancelled=had_active,
            reason=reason,
        )

    def reset(self, *, new_epoch: int | None = None) -> None:
        """Full reset clearing timer, latch, epoch, and sequence state."""
        self._reset_timer()
        self._latched_key_id = None
        self._active_epoch = new_epoch
        self._last_sequence = None

    def update(
        self,
        *,
        hovered_key_id: str | None,
        timestamp_s: float,
        epoch: int,
        sequence: int,
        layout_version: int,
        mode: SessionMode = SessionMode.KEYBOARD,
        selection_method: SelectionMethod = SelectionMethod.DWELL,
        pinch_active: bool = False,
        lock_valid: bool = True,
    ) -> DwellResult:
        """Advance dwell selection state from one monotonic observation."""
        if not math.isfinite(timestamp_s):
            return self.cancel("invalid_timestamp")

        if self._active_epoch is None:
            self._active_epoch = epoch
        elif epoch != self._active_epoch:
            had_active = self._active_key_id is not None
            self.reset(new_epoch=epoch)
            return DwellResult(
                active_key_id=None,
                progress=0.0,
                elapsed_s=0.0,
                committed_key_id=None,
                latched_until_exit=False,
                cancelled=had_active,
                reason="epoch_changed",
            )

        if self._last_sequence is not None and sequence <= self._last_sequence:
            return DwellResult(
                active_key_id=self._active_key_id,
                progress=0.0,
                elapsed_s=0.0,
                committed_key_id=None,
                latched_until_exit=self._latched_key_id is not None,
                cancelled=False,
                reason="stale_sequence",
            )
        self._last_sequence = sequence

        if not self.enabled:
            return self.cancel("dwell_disabled")

        if selection_method is not SelectionMethod.DWELL:
            return self.cancel("method_not_dwell")

        if mode is not SessionMode.KEYBOARD:
            return self.cancel("mode_not_keyboard")

        if not lock_valid:
            return self.cancel("lock_lost")

        # Pinch and dwell are strictly mutually exclusive.
        if pinch_active:
            return self.cancel("pinch_conflict")

        # Pointer left any key -> reset timer AND clear exit latch.
        if hovered_key_id is None:
            had_active = self._active_key_id is not None
            self._reset_timer()
            self._latched_key_id = None
            return DwellResult(
                active_key_id=None,
                progress=0.0,
                elapsed_s=0.0,
                committed_key_id=None,
                latched_until_exit=False,
                cancelled=had_active,
                reason="left_key",
            )

        # If pointer moved onto a different key, clear any previous key latch & restart timer.
        if hovered_key_id != self._latched_key_id:
            self._latched_key_id = None

        # Still sitting on an already-committed key -> require exit before repeat.
        if hovered_key_id == self._latched_key_id:
            self._reset_timer()
            return DwellResult(
                active_key_id=hovered_key_id,
                progress=0.0,
                elapsed_s=0.0,
                committed_key_id=None,
                latched_until_exit=True,
                cancelled=False,
                reason="latched_awaiting_exit",
            )

        # Changed key OR changed layout version -> reset progress to 0.0 and start fresh.
        if self._active_key_id != hovered_key_id or self._frozen_layout_version != layout_version:
            self._active_key_id = hovered_key_id
            self._started_at_s = float(timestamp_s)
            self._frozen_layout_version = layout_version
            return DwellResult(
                active_key_id=hovered_key_id,
                progress=0.0,
                elapsed_s=0.0,
                committed_key_id=None,
                latched_until_exit=False,
                cancelled=False,
                reason="dwell_started",
            )

        started = self._started_at_s if self._started_at_s is not None else float(timestamp_s)
        elapsed = max(0.0, float(timestamp_s) - started)
        progress = min(1.0, elapsed / self.interval_s)

        if elapsed + 1e-12 < self.interval_s:
            return DwellResult(
                active_key_id=hovered_key_id,
                progress=progress,
                elapsed_s=elapsed,
                committed_key_id=None,
                latched_until_exit=False,
                cancelled=False,
                reason="dwelling",
            )

        # Dwell completed -> commit ONCE and latch until pointer leaves this key.
        committed = hovered_key_id
        self._latched_key_id = committed
        self._reset_timer()
        self.commit_count += 1
        return DwellResult(
            active_key_id=committed,
            progress=1.0,
            elapsed_s=elapsed,
            committed_key_id=committed,
            latched_until_exit=True,
            cancelled=False,
            reason="dwell_committed",
        )
