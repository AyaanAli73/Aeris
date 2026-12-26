"""Touchless virtual-keyboard key aiming & single-commit selection (Phase 9 Part 9.2).

Design rules:
- Pure standard-library module (no Qt, OpenCV, MediaPipe, or OS input imports).
- Uses stable key IDs and hit-testing against visible ``KeyRect`` bounds.
- Freezes key ID, entry coordinate, session epoch, and ``layout_version`` at
  pinch entry; commits **exactly one** key on a valid release.
- Cancels pending selection on target change, excessive drift, layout change
  (including resize/ABC-123/large-key toggle), tracking loss, mode switch,
  Stop, or hide.
- Always sets ``block_click_through=True`` so keyboard mode consumes gestures
  internally and never clicks applications behind the keyboard.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from aeris.control.session import SessionMode

DEFAULT_KEY_DRIFT_TOLERANCE_PX = 42.0  # trial tolerance in panel logical pixels


@dataclass(frozen=True)
class KeyRect:
    """Stable-ID visible key hit-box in keyboard panel coordinates."""

    key_id: str
    label: str
    left: float
    top: float
    right: float
    bottom: float


@dataclass(frozen=True)
class KeySelectionResult:
    """Per-frame outcome of aiming and pinch-selecting a virtual key."""

    hovered_key_id: str | None
    pending_key_id: str | None
    committed_key_id: str | None
    cancelled: bool
    block_click_through: bool
    reason: str


def hit_test_key(
    x: float,
    y: float,
    keys: Sequence[KeyRect],
) -> KeyRect | None:
    """Return the first visible KeyRect containing ``(x, y)``, or ``None``."""
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    for key in keys:
        if key.left <= x <= key.right and key.top <= y <= key.bottom:
            return key
    return None


class KeySelector:
    """Stateful hover + pinch-entry-freeze + release-commit virtual key selector."""

    def __init__(
        self,
        *,
        drift_tolerance_px: float = DEFAULT_KEY_DRIFT_TOLERANCE_PX,
    ) -> None:
        if isinstance(drift_tolerance_px, bool) or not math.isfinite(drift_tolerance_px) or drift_tolerance_px < 0.0:
            raise ValueError("drift_tolerance_px must be finite and non-negative.")
        self.drift_tolerance_px = float(drift_tolerance_px)

        self._active_epoch: int | None = None
        self._last_sequence: int | None = None
        self._pending_key_id: str | None = None
        self._entry_xy: tuple[float, float] | None = None
        self._origin_epoch: int | None = None
        self._entry_sequence: int | None = None
        self._frozen_layout_version: int | None = None
        self._require_open_before_new = False
        self._emitted_commit_ids: set[str] = set()

    @property
    def pending_key_id(self) -> str | None:
        return self._pending_key_id

    def _clear_pending_fields(self) -> None:
        self._pending_key_id = None
        self._entry_xy = None
        self._origin_epoch = None
        self._entry_sequence = None
        self._frozen_layout_version = None

    def clear_pending(
        self,
        reason: str = "cleared",
        *,
        require_open: bool = True,
    ) -> KeySelectionResult:
        """Clear pending key state (used on Stop, hide, resize, or loss)."""
        had_pending = self._pending_key_id is not None
        self._clear_pending_fields()
        self._require_open_before_new = bool(require_open)
        return KeySelectionResult(
            hovered_key_id=None,
            pending_key_id=None,
            committed_key_id=None,
            cancelled=had_pending,
            block_click_through=True,
            reason=reason,
        )

    def reset(self, *, new_epoch: int | None = None) -> None:
        """Reset all selector state cleanly for a new session epoch."""
        self._clear_pending_fields()
        self._active_epoch = new_epoch
        self._last_sequence = None
        self._require_open_before_new = False

    def update(
        self,
        *,
        pointer_xy: tuple[float, float] | None,
        keys: Sequence[KeyRect],
        pinch_active: bool,
        epoch: int,
        sequence: int,
        layout_version: int,
        mode: SessionMode = SessionMode.KEYBOARD,
        lock_valid: bool = True,
    ) -> KeySelectionResult:
        """Evaluate one frame of virtual keyboard aiming and key selection."""
        if self._active_epoch is None:
            self._active_epoch = epoch
        elif epoch != self._active_epoch:
            had_pending = self._pending_key_id is not None
            self._clear_pending_fields()
            self._active_epoch = epoch
            self._last_sequence = None
            self._require_open_before_new = True
            return KeySelectionResult(
                hovered_key_id=None,
                pending_key_id=None,
                committed_key_id=None,
                cancelled=had_pending,
                block_click_through=True,
                reason="epoch_changed",
            )

        if self._last_sequence is not None and sequence <= self._last_sequence:
            return KeySelectionResult(
                hovered_key_id=None,
                pending_key_id=self._pending_key_id,
                committed_key_id=None,
                cancelled=False,
                block_click_through=True,
                reason="stale_sequence",
            )
        self._last_sequence = sequence

        if mode is not SessionMode.KEYBOARD:
            return self.clear_pending("mode_switched", require_open=True)

        if not lock_valid:
            return self.clear_pending("lock_lost", require_open=True)

        if pointer_xy is None or not (math.isfinite(pointer_xy[0]) and math.isfinite(pointer_xy[1])):
            return self.clear_pending("invalid_pointer", require_open=True)

        px, py = float(pointer_xy[0]), float(pointer_xy[1])
        hovered = hit_test_key(px, py, keys)
        hovered_id = hovered.key_id if hovered is not None else None

        # After cancel/loss/hide/stop, require opening before a new pinch selects a key.
        if self._require_open_before_new:
            if not pinch_active:
                self._require_open_before_new = False
                return KeySelectionResult(
                    hovered_key_id=hovered_id,
                    pending_key_id=None,
                    committed_key_id=None,
                    cancelled=False,
                    block_click_through=True,
                    reason="rearmed_open",
                )
            return KeySelectionResult(
                hovered_key_id=hovered_id,
                pending_key_id=None,
                committed_key_id=None,
                cancelled=False,
                block_click_through=True,
                reason="awaiting_open_after_cancel",
            )

        # Active pending pinch handling.
        if self._pending_key_id is not None:
            if self._frozen_layout_version != layout_version:
                return self.clear_pending("layout_changed", require_open=True)

            if self._origin_epoch != epoch:
                return self.clear_pending("epoch_changed", require_open=True)

            ex, ey = self._entry_xy if self._entry_xy is not None else (px, py)
            if math.hypot(px - ex, py - ey) > self.drift_tolerance_px:
                return self.clear_pending("drift_exceeded", require_open=True)

            if hovered_id != self._pending_key_id:
                return self.clear_pending("target_changed", require_open=True)

            if pinch_active:
                return KeySelectionResult(
                    hovered_key_id=hovered_id,
                    pending_key_id=self._pending_key_id,
                    committed_key_id=None,
                    cancelled=False,
                    block_click_through=True,
                    reason="key_held",
                )

            # Valid release -> commit exactly ONE character.
            key_id = self._pending_key_id
            commit_id = f"key-e{epoch}-s{self._entry_sequence}-{key_id}"
            self._clear_pending_fields()
            if commit_id in self._emitted_commit_ids:
                return KeySelectionResult(
                    hovered_key_id=hovered_id,
                    pending_key_id=None,
                    committed_key_id=None,
                    cancelled=True,
                    block_click_through=True,
                    reason="duplicate_commit",
                )
            self._emitted_commit_ids.add(commit_id)
            return KeySelectionResult(
                hovered_key_id=hovered_id,
                pending_key_id=None,
                committed_key_id=key_id,
                cancelled=False,
                block_click_through=True,
                reason="key_committed",
            )

        # Idle: pinch entry freezes hovered key, position, epoch & layout version.
        if pinch_active and hovered_id is not None:
            self._pending_key_id = hovered_id
            self._entry_xy = (px, py)
            self._origin_epoch = epoch
            self._entry_sequence = sequence
            self._frozen_layout_version = layout_version
            return KeySelectionResult(
                hovered_key_id=hovered_id,
                pending_key_id=hovered_id,
                committed_key_id=None,
                cancelled=False,
                block_click_through=True,
                reason="key_pinch_started",
            )

        return KeySelectionResult(
            hovered_key_id=hovered_id,
            pending_key_id=None,
            committed_key_id=None,
            cancelled=False,
            block_click_through=True,
            reason="hover" if hovered_id is not None else "idle",
        )
