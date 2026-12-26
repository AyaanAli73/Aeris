"""Central action-authorization gate scoped by state, mode, epoch, and adapter.

Phase 7 Part 7.1 safety invariant:
- Ordinary mouse and keyboard actions are permitted **only** in
  ``SessionState.ACTIVE`` with matching epoch, locked control hand, matching
  mode, verified target, and strictly newer sequence number.
- Internal UI-only controls remain usable in Paused/Ready without enabling
  ordinary OS events.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from aeris.control.session import ControlEvent, ControlStateMachine, Session, SessionMode, SessionState
from aeris.outputs.input_ledger import InputLedger, ReleaseReport


class ActionCategory(str, Enum):
    """Action classes with distinct authorization requirements."""

    UI_INTERNAL = "ui_internal"
    POINTER_MOVE = "pointer_move"
    MOUSE_CLICK = "mouse_click"
    MOUSE_DRAG = "mouse_drag"
    KEYBOARD_INPUT = "keyboard_input"


@dataclass(frozen=True)
class ActionRequest:
    """Request crossing the control authorization boundary."""

    action_id: str
    category: ActionCategory
    epoch: int
    sequence: int
    mode: SessionMode
    target_verified: bool
    adapter: str = "practice"


@dataclass(frozen=True)
class ActionDecision:
    """Explicit allow/deny result with a machine-readable reason code."""

    allowed: bool
    reason: str


def authorize_action(
    request: ActionRequest,
    session: Session,
    *,
    allow_desktop_output: bool = False,
    desktop_release_latched: bool = False,
) -> ActionDecision:
    """Authorize or reject ``request`` strictly against ``session``."""
    # Internal UI-only controls never send OS input events.
    if request.category is ActionCategory.UI_INTERNAL:
        return ActionDecision(True, "ui_internal_allowed")

    if request.adapter != "practice":
        if desktop_release_latched:
            return ActionDecision(False, "release_failure_latched")
        if not allow_desktop_output:
            return ActionDecision(False, "desktop_output_disabled")

    if request.epoch != session.epoch:
        return ActionDecision(False, "stale_epoch")

    if session.state is not SessionState.ACTIVE:
        return ActionDecision(False, f"state_not_active:{session.state.value}")

    if not session.selected_hand:
        return ActionDecision(False, "no_control_hand")

    if request.mode is not session.mode:
        return ActionDecision(False, "mode_mismatch")

    if not request.target_verified:
        return ActionDecision(False, "target_not_verified")

    if request.sequence <= session.last_accepted_sequence:
        return ActionDecision(False, "duplicate_or_old_sequence")

    return ActionDecision(True, "allowed")


@dataclass(frozen=True)
class QueuedAction:
    """Pending click, swipe, or voice action awaiting dispatch."""

    event_id: str
    queue_name: str  # "click" | "swipe" | "voice"
    epoch: int
    sequence: int
    description: str


class ActionCoordinator:
    """Serializes pending action queues, state transitions, and input release."""

    def __init__(self, state_machine: ControlStateMachine, ledger: InputLedger) -> None:
        self.state_machine = state_machine
        self.ledger = ledger
        self._queues: dict[str, list[QueuedAction]] = {
            "click": [],
            "swipe": [],
            "voice": [],
        }

    def enqueue(self, action: QueuedAction) -> bool:
        if action.queue_name not in self._queues:
            return False
        if action.epoch != self.state_machine.session.epoch:
            return False
        if self.state_machine.session.state is not SessionState.ACTIVE:
            return False
        self._queues[action.queue_name].append(action)
        return True

    def pending_count(self) -> int:
        return sum(len(items) for items in self._queues.values())

    def cancel_all_queues(self) -> int:
        count = self.pending_count()
        for items in self._queues.values():
            items.clear()
        return count

    def halt_and_release(
        self,
        event: ControlEvent,
        *,
        new_mode: SessionMode | None = None,
        reason: str = "",
    ) -> ReleaseReport:
        """Transition state, cancel click/swipe/voice queues, and release owned inputs."""
        cancelled = self.cancel_all_queues()
        self.state_machine.transition(event, new_mode=new_mode)
        report = self.ledger.release_all(
            reason=reason or event.value,
            pending_cancelled=cancelled,
        )
        self.state_machine.set_held_inputs(self.ledger.owned_inputs())
        return report
