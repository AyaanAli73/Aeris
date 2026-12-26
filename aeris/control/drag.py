"""Hold-to-drag state machine wired to InputLedger (Phase 8 Part 8.3).

Design rules:
- Pure standard-library module (no Qt, OpenCV, MediaPipe, or OS input imports).
- Uses a trial ``450 ms`` continuous hold before sending **one** owned
  ``mouse_down`` through ``InputLedger``.
- Before the threshold: freezes the entry target and cancels excessive
  displacement (no mouse-down sent).
- While dragging: allows movement while the pinch remains closed without
  repeating mouse-down.
- On release: sends **one** owned ``mouse_up`` and sets ``suppress_click=True``
  so no click follows the drop.
- Handles target changes, emergency stop, out-of-bounds movement, marker loss,
  epoch change, and press/release errors via ``InputLedger``.
- Confined to practice / fake adapters until the OS output gate in Part 8.5.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from aeris.control.session import SessionMode
from aeris.outputs.input_ledger import InputKind, InputLedger

DEFAULT_DRAG_HOLD_S = 0.450  # trial hold duration (450 ms)
DEFAULT_PRE_DRAG_MAX_DRIFT = 0.04  # normalized units
DEFAULT_DRAG_BUTTON_ID = "left_button"
DEFAULT_DRAG_BOUNDS: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
DRAG_ALLOWED_MODES: frozenset[SessionMode] = frozenset({SessionMode.PRACTICE, SessionMode.DESKTOP})


class DragState(str, Enum):
    """Lifecycle states for hold-to-drag."""

    IDLE = "idle"
    ARMING = "arming"
    DRAGGING = "dragging"
    CANCELLED = "cancelled"


class DragEventKind(str, Enum):
    """Events emitted by DragController for practice rendering / dispatch."""

    NONE = "none"
    ARMING = "arming"
    DRAG_START = "drag_start"
    DRAG_MOVE = "drag_move"
    DRAG_END = "drag_end"
    DRAG_CANCEL = "drag_cancel"


@dataclass(frozen=True)
class DragStepResult:
    """Outcome of a single DragController frame evaluation."""

    state: DragState
    event: DragEventKind
    button_down_sent: bool
    button_up_sent: bool
    suppress_click: bool
    target_x: float | None
    target_y: float | None
    hold_elapsed_s: float
    down_event_id: str | None
    up_event_id: str | None
    reason: str


class DragController:
    """Enforces 450 ms hold, single owned down/up, and safe cancellation."""

    def __init__(
        self,
        ledger: InputLedger,
        *,
        button_id: str = DEFAULT_DRAG_BUTTON_ID,
        hold_duration_s: float = DEFAULT_DRAG_HOLD_S,
        pre_drag_max_drift: float = DEFAULT_PRE_DRAG_MAX_DRIFT,
        bounds: tuple[float, float, float, float] = DEFAULT_DRAG_BOUNDS,
    ) -> None:
        if isinstance(hold_duration_s, bool) or not math.isfinite(hold_duration_s) or hold_duration_s <= 0.0:
            raise ValueError("hold_duration_s must be a positive finite number.")
        if isinstance(pre_drag_max_drift, bool) or not math.isfinite(pre_drag_max_drift) or pre_drag_max_drift < 0.0:
            raise ValueError("pre_drag_max_drift must be finite and non-negative.")
        self.ledger = ledger
        self.button_id = str(button_id)
        self.hold_duration_s = float(hold_duration_s)
        self.pre_drag_max_drift = float(pre_drag_max_drift)
        self.bounds = bounds

        self._state = DragState.IDLE
        self._active_epoch: int | None = None
        self._last_sequence: int | None = None
        self._arm_started_at_s: float | None = None
        self._arm_sequence: int | None = None
        self._frozen_target: tuple[float, float] | None = None
        self._origin_xy: tuple[float, float] | None = None
        self._target_id: str | None = None
        self._down_event_id: str | None = None
        self._up_event_id: str | None = None
        self._require_open_before_new_drag = False

        self.drag_start_count = 0
        self.drag_end_count = 0

    @property
    def state(self) -> DragState:
        return self._state

    @property
    def frozen_target(self) -> tuple[float, float] | None:
        return self._frozen_target

    def _in_bounds(self, x: float, y: float) -> bool:
        min_x, min_y, max_x, max_y = self.bounds
        return min_x <= x <= max_x and min_y <= y <= max_y

    def _clear_tracking(self) -> None:
        self._arm_started_at_s = None
        self._arm_sequence = None
        self._frozen_target = None
        self._origin_xy = None
        self._target_id = None
        self._down_event_id = None
        self._up_event_id = None

    def _release_if_owned(self, *, sequence: int | None, epoch: int | None) -> tuple[bool, str | None]:
        if not self.ledger.is_owned(self.button_id):
            return False, None
        ev_epoch = epoch if epoch is not None else (self._active_epoch or 0)
        ev_seq = sequence if sequence is not None else (self._last_sequence or 0)
        up_id = f"drag-up-{self.button_id}-e{ev_epoch}-s{ev_seq}"
        if self._down_event_id is not None:
            up_id = f"{self._down_event_id}-up"
        released = self.ledger.release_owned(up_id, self.button_id)
        return released, up_id

    def _cancel_and_release(
        self,
        *,
        reason: str,
        suppress_click: bool = True,
        require_open: bool = True,
        sequence: int | None = None,
        epoch: int | None = None,
    ) -> DragStepResult:
        had_active = self._state in (DragState.ARMING, DragState.DRAGGING)
        released, up_id = self._release_if_owned(sequence=sequence, epoch=epoch)
        down_id = self._down_event_id
        frozen = self._frozen_target
        self._clear_tracking()
        self._state = DragState.CANCELLED if had_active else DragState.IDLE
        self._require_open_before_new_drag = bool(require_open)
        return DragStepResult(
            state=self._state,
            event=DragEventKind.DRAG_CANCEL if had_active else DragEventKind.NONE,
            button_down_sent=False,
            button_up_sent=released,
            suppress_click=suppress_click or released,
            target_x=frozen[0] if frozen is not None else None,
            target_y=frozen[1] if frozen is not None else None,
            hold_elapsed_s=0.0,
            down_event_id=down_id,
            up_event_id=up_id,
            reason=reason,
        )

    def reset(self, *, new_epoch: int | None = None, require_open: bool = False) -> DragStepResult:
        """Cancel/release any owned drag and clear history for a new epoch."""
        res = self._cancel_and_release(
            reason="reset",
            suppress_click=self._state is DragState.DRAGGING,
            require_open=require_open,
            epoch=self._active_epoch,
        )
        self._active_epoch = new_epoch
        self._last_sequence = None
        self._state = DragState.IDLE
        return res

    def stop(self, reason: str = "stop") -> DragStepResult:
        """Emergency/manual stop releasing owned drag button via ledger."""
        return self._cancel_and_release(reason=reason, suppress_click=True, require_open=True)

    def update(
        self,
        *,
        pinch_active: bool,
        pointer_xy: tuple[float, float] | None,
        epoch: int,
        sequence: int,
        timestamp_s: float,
        mode: SessionMode = SessionMode.PRACTICE,
        lock_valid: bool = True,
        session_active: bool = True,
        target_id: str | None = None,
        adapter: str = "practice",
    ) -> DragStepResult:
        """Advance hold-to-drag state for one monotonic source frame."""
        if not math.isfinite(timestamp_s):
            return self._cancel_and_release(reason="invalid_timestamp", sequence=sequence, epoch=epoch)

        if adapter != "practice":
            return self._cancel_and_release(reason="os_adapter_disabled_until_8_5", sequence=sequence, epoch=epoch)

        # Epoch boundary cancels any prior drag and blocks stale held pinch.
        if self._active_epoch is None:
            self._active_epoch = epoch
        elif epoch != self._active_epoch:
            self._cancel_and_release(reason="epoch_changed", suppress_click=True, require_open=True, sequence=sequence, epoch=self._active_epoch)
            self._active_epoch = epoch
            self._last_sequence = None

        if self._last_sequence is not None and sequence <= self._last_sequence:
            return DragStepResult(
                state=self._state,
                event=DragEventKind.NONE,
                button_down_sent=False,
                button_up_sent=False,
                suppress_click=self._state is DragState.DRAGGING,
                target_x=self._frozen_target[0] if self._frozen_target is not None else None,
                target_y=self._frozen_target[1] if self._frozen_target is not None else None,
                hold_elapsed_s=0.0,
                down_event_id=self._down_event_id,
                up_event_id=self._up_event_id,
                reason="stale_sequence",
            )
        self._last_sequence = sequence

        if self.ledger.desktop_latched_disabled:
            return self._cancel_and_release(reason="release_failure_latched", sequence=sequence, epoch=epoch)

        if not session_active:
            return self._cancel_and_release(reason="session_not_active", sequence=sequence, epoch=epoch)

        if mode not in DRAG_ALLOWED_MODES:
            return self._cancel_and_release(reason="mode_not_allowed", sequence=sequence, epoch=epoch)

        if not lock_valid:
            return self._cancel_and_release(reason="lock_invalid", sequence=sequence, epoch=epoch)

        if pointer_xy is None or not (math.isfinite(pointer_xy[0]) and math.isfinite(pointer_xy[1])):
            return self._cancel_and_release(reason="invalid_pointer", sequence=sequence, epoch=epoch)

        px, py = float(pointer_xy[0]), float(pointer_xy[1])

        if not self._in_bounds(px, py):
            return self._cancel_and_release(reason="out_of_bounds", sequence=sequence, epoch=epoch)

        # Require an open hand before starting a new drag after cancel/loss/epoch change.
        if self._require_open_before_new_drag:
            if not pinch_active:
                self._require_open_before_new_drag = False
                self._state = DragState.IDLE
                return DragStepResult(
                    state=DragState.IDLE,
                    event=DragEventKind.NONE,
                    button_down_sent=False,
                    button_up_sent=False,
                    suppress_click=True,
                    target_x=px,
                    target_y=py,
                    hold_elapsed_s=0.0,
                    down_event_id=None,
                    up_event_id=None,
                    reason="rearmed_after_open",
                )
            return DragStepResult(
                state=self._state,
                event=DragEventKind.NONE,
                button_down_sent=False,
                button_up_sent=False,
                suppress_click=True,
                target_x=None,
                target_y=None,
                hold_elapsed_s=0.0,
                down_event_id=None,
                up_event_id=None,
                reason="awaiting_open_after_cancel",
            )

        # Active drag handling.
        if self._state is DragState.DRAGGING:
            if not pinch_active:
                released, up_id = self._release_if_owned(sequence=sequence, epoch=epoch)
                down_id = self._down_event_id
                self._clear_tracking()
                self._state = DragState.IDLE
                if not released and self.ledger.desktop_latched_disabled:
                    return DragStepResult(
                        state=DragState.CANCELLED,
                        event=DragEventKind.DRAG_CANCEL,
                        button_down_sent=False,
                        button_up_sent=False,
                        suppress_click=True,
                        target_x=px,
                        target_y=py,
                        hold_elapsed_s=0.0,
                        down_event_id=down_id,
                        up_event_id=up_id,
                        reason="release_failed_latched",
                    )
                if released:
                    self.drag_end_count += 1
                return DragStepResult(
                    state=DragState.IDLE,
                    event=DragEventKind.DRAG_END,
                    button_down_sent=False,
                    button_up_sent=released,
                    suppress_click=True,
                    target_x=px,
                    target_y=py,
                    hold_elapsed_s=0.0,
                    down_event_id=down_id,
                    up_event_id=up_id,
                    reason="drag_dropped",
                )

            if self._target_id is not None and target_id != self._target_id:
                return self._cancel_and_release(reason="target_changed", sequence=sequence, epoch=epoch)

            return DragStepResult(
                state=DragState.DRAGGING,
                event=DragEventKind.DRAG_MOVE,
                button_down_sent=False,
                button_up_sent=False,
                suppress_click=True,
                target_x=px,
                target_y=py,
                hold_elapsed_s=max(0.0, timestamp_s - (self._arm_started_at_s or timestamp_s)),
                down_event_id=self._down_event_id,
                up_event_id=None,
                reason="drag_move",
            )

        # Idle -> Arming when pinch starts.
        if self._state is DragState.IDLE or self._state is DragState.CANCELLED:
            if not pinch_active:
                self._state = DragState.IDLE
                return DragStepResult(
                    state=DragState.IDLE,
                    event=DragEventKind.NONE,
                    button_down_sent=False,
                    button_up_sent=False,
                    suppress_click=False,
                    target_x=px,
                    target_y=py,
                    hold_elapsed_s=0.0,
                    down_event_id=None,
                    up_event_id=None,
                    reason="idle",
                )
            self._state = DragState.ARMING
            self._arm_started_at_s = timestamp_s
            self._arm_sequence = sequence
            self._origin_xy = (px, py)
            self._frozen_target = (px, py)
            self._target_id = target_id
            return DragStepResult(
                state=DragState.ARMING,
                event=DragEventKind.ARMING,
                button_down_sent=False,
                button_up_sent=False,
                suppress_click=False,
                target_x=px,
                target_y=py,
                hold_elapsed_s=0.0,
                down_event_id=None,
                up_event_id=None,
                reason="drag_arming",
            )

        # Arming state (waiting for continuous 450 ms hold without excessive drift).
        if not pinch_active:
            self._clear_tracking()
            self._state = DragState.IDLE
            return DragStepResult(
                state=DragState.IDLE,
                event=DragEventKind.NONE,
                button_down_sent=False,
                button_up_sent=False,
                suppress_click=False,
                target_x=px,
                target_y=py,
                hold_elapsed_s=0.0,
                down_event_id=None,
                up_event_id=None,
                reason="released_before_drag_threshold",
            )

        if self._target_id is not None and target_id != self._target_id:
            return self._cancel_and_release(reason="target_changed_before_drag", sequence=sequence, epoch=epoch)

        origin = self._origin_xy if self._origin_xy is not None else (px, py)
        frozen = self._frozen_target if self._frozen_target is not None else (px, py)
        drift = math.hypot(px - origin[0], py - origin[1])
        if drift > self.pre_drag_max_drift:
            return self._cancel_and_release(reason="pre_drag_drift_exceeded", sequence=sequence, epoch=epoch)

        elapsed = max(0.0, timestamp_s - (self._arm_started_at_s or timestamp_s))
        if elapsed + 1e-12 < self.hold_duration_s:
            return DragStepResult(
                state=DragState.ARMING,
                event=DragEventKind.ARMING,
                button_down_sent=False,
                button_up_sent=False,
                suppress_click=False,
                target_x=frozen[0],
                target_y=frozen[1],
                hold_elapsed_s=elapsed,
                down_event_id=None,
                up_event_id=None,
                reason="drag_arming",
            )

        # Hold threshold reached -> send exactly ONE owned mouse-down at captured target.
        down_id = f"drag-down-{self.button_id}-e{epoch}-s{self._arm_sequence or sequence}"
        ok = self.ledger.press_owned(down_id, self.button_id, InputKind.MOUSE_BUTTON, epoch)
        if not ok:
            return self._cancel_and_release(
                reason="down_dispatch_failed",
                suppress_click=True,
                require_open=True,
                sequence=sequence,
                epoch=epoch,
            )

        self._state = DragState.DRAGGING
        self._down_event_id = down_id
        self.drag_start_count += 1
        return DragStepResult(
            state=DragState.DRAGGING,
            event=DragEventKind.DRAG_START,
            button_down_sent=True,
            button_up_sent=False,
            suppress_click=True,
            target_x=frozen[0],
            target_y=frozen[1],
            hold_elapsed_s=elapsed,
            down_event_id=down_id,
            up_event_id=None,
            reason="drag_started",
        )
