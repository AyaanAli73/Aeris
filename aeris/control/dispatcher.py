"""Single central dispatcher enforcing all safety gates (Phase 8 Part 8.5).

Rules:
- Defaults to ``adapter="practice"``; Windows output is opt-in only and never
  active on startup.
- Before EVERY action verifies:
  1. Emergency stop hotkey ready
  2. Watchdog healthy
  3. Release ledger not latched disabled
  4. Active session + locked control hand + valid lock
  5. Current matching epoch
  6. Strictly newer sequence and unseen ``event_id`` (replay produces zero second click)
  7. Visible mode matches request mode & allows the action category
  8. For Windows adapter: verified non-elevated approved foreground target window
- On any OS adapter failure: disables OS output immediately while keeping
  ``release_all_owned()`` permitted so held inputs are always released.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from aeris.control.actions import ActionCategory
from aeris.control.session import ControlEvent, ControlStateMachine, SessionMode, SessionState
from aeris.control.voice_commands import (
    MODE_ALLOWED_VOICE_COMMANDS,
    LocalVoiceCommand,
    VoiceCommandProposal,
)
from aeris.outputs.input_ledger import InputKind, InputLedger, ReleaseReport
from aeris.outputs.windows_input import WindowsInputAdapter

MODE_ALLOWED_CATEGORIES: dict[SessionMode, frozenset[ActionCategory]] = {
    SessionMode.PRACTICE: frozenset(
        {
            ActionCategory.UI_INTERNAL,
            ActionCategory.POINTER_MOVE,
            ActionCategory.MOUSE_CLICK,
            ActionCategory.MOUSE_DRAG,
        }
    ),
    SessionMode.DESKTOP: frozenset(
        {
            ActionCategory.UI_INTERNAL,
            ActionCategory.POINTER_MOVE,
            ActionCategory.MOUSE_CLICK,
            ActionCategory.MOUSE_DRAG,
        }
    ),
    SessionMode.KEYBOARD: frozenset({ActionCategory.UI_INTERNAL, ActionCategory.KEYBOARD_INPUT}),
    SessionMode.SLIDES: frozenset({ActionCategory.UI_INTERNAL, ActionCategory.POINTER_MOVE}),
    SessionMode.DRAW: frozenset({ActionCategory.UI_INTERNAL, ActionCategory.POINTER_MOVE}),
}


@dataclass(frozen=True)
class DispatchRequest:
    """Single action crossing the Phase 8.5 control dispatcher."""

    event_id: str
    category: ActionCategory
    action: str  # "move" | "click" | "down" | "up" | "scroll"
    epoch: int
    sequence: int
    mode: SessionMode
    button_id: str = "left_button"
    x_px: float = 0.0
    y_px: float = 0.0
    scroll_steps: int = 0
    expected_hwnd: int | None = None
    adapter: str = "practice"


@dataclass(frozen=True)
class DispatchDecision:
    """Outcome of attempting to authorize and execute one DispatchRequest."""

    allowed: bool
    dispatched: bool
    adapter: str
    reason: str


class ControlDispatcher:
    """Single guarded dispatcher routing actions to practice or opt-in Windows adapter."""

    def __init__(
        self,
        state_machine: ControlStateMachine,
        ledger: InputLedger,
        *,
        windows_adapter: WindowsInputAdapter | None = None,
        os_output_enabled: bool = False,
    ) -> None:
        self.state_machine = state_machine
        self.ledger = ledger
        self.windows_adapter = windows_adapter
        # OS output is ALWAYS opt-in and disabled by default on startup.
        self.os_output_enabled = bool(os_output_enabled) and windows_adapter is not None
        if self.windows_adapter is not None and not self.os_output_enabled:
            self.windows_adapter.enabled = False

        self._seen_event_ids: set[str] = set()
        self._last_sequence_by_epoch: dict[int, int] = {}
        self.practice_log: list[DispatchRequest] = []
        self.last_error: str | None = None

    def set_os_output_enabled(self, enabled: bool) -> tuple[bool, str]:
        if not enabled:
            self.os_output_enabled = False
            if self.windows_adapter is not None:
                self.windows_adapter.disable("disabled_by_user")
            return True, "os_output_disabled"
        if self.windows_adapter is None:
            return False, "no_windows_adapter"
        if self.ledger.desktop_latched_disabled:
            return False, "release_failure_latched"
        self.os_output_enabled = True
        self.windows_adapter.enabled = True
        self.windows_adapter.disabled_reason = None
        return True, "os_output_enabled"

    def release_all_owned(self, reason: str = "cleanup") -> ReleaseReport:
        """Always-permitted cleanup releasing all AERIS-owned held inputs."""
        report = self.ledger.release_all(reason=reason)
        self.state_machine.set_held_inputs(self.ledger.owned_inputs())
        if report.desktop_latched_disabled:
            self.os_output_enabled = False
            if self.windows_adapter is not None:
                self.windows_adapter.disable("release_failure_latched")
        return report

    def dispatch(
        self,
        request: DispatchRequest,
        *,
        hotkey_ready: bool = True,
        watchdog_ok: bool = True,
        lock_valid: bool = True,
    ) -> DispatchDecision:
        session = self.state_machine.session

        # 1. Deduplication (replay NEVER produces a second click).
        if request.event_id in self._seen_event_ids:
            return DispatchDecision(False, False, request.adapter, "duplicate_event_id")

        # 2. Epoch isolation.
        if request.epoch != session.epoch:
            return DispatchDecision(False, False, request.adapter, "stale_epoch")

        # 3. Sequence monotonicity within epoch.
        last_seq = self._last_sequence_by_epoch.get(request.epoch)
        if last_seq is not None and request.sequence <= last_seq:
            return DispatchDecision(False, False, request.adapter, "stale_sequence")

        # 4. Mode matching and allowed categories.
        if request.mode is not session.mode:
            return DispatchDecision(False, False, request.adapter, "mode_mismatch")
        if request.category not in MODE_ALLOWED_CATEGORIES.get(session.mode, frozenset()):
            return DispatchDecision(False, False, request.adapter, "category_not_allowed_for_mode")

        # 5. Session & safety gates.
        if request.category is not ActionCategory.UI_INTERNAL:
            if not hotkey_ready:
                return DispatchDecision(False, False, request.adapter, "hotkey_not_ready")
            if not watchdog_ok:
                return DispatchDecision(False, False, request.adapter, "watchdog_not_ok")
            if session.state is not SessionState.ACTIVE:
                return DispatchDecision(False, False, request.adapter, f"state_not_active:{session.state.value}")
            if not session.selected_hand or not lock_valid:
                return DispatchDecision(False, False, request.adapter, "lock_invalid")

        # 6. Practice adapter (default safe sink).
        if request.adapter == "practice":
            if request.action == "down":
                ok = self.ledger.press_owned(request.event_id, request.button_id, InputKind.MOUSE_BUTTON, request.epoch)
                if not ok:
                    return DispatchDecision(True, False, "practice", "press_failed")
            elif request.action == "up":
                ok = self.ledger.release_owned(request.event_id, request.button_id)
                if not ok:
                    return DispatchDecision(True, False, "practice", "release_failed")
            self._seen_event_ids.add(request.event_id)
            self._last_sequence_by_epoch[request.epoch] = request.sequence
            self.practice_log.append(request)
            return DispatchDecision(True, True, "practice", "ok")

        # 7. Opt-in Windows SendInput adapter checks.
        if request.adapter != "windows_sendinput":
            return DispatchDecision(False, False, request.adapter, "unknown_adapter")
        if self.ledger.desktop_latched_disabled:
            return DispatchDecision(False, False, request.adapter, "release_failure_latched")
        if not self.os_output_enabled or self.windows_adapter is None or not self.windows_adapter.enabled:
            return DispatchDecision(False, False, request.adapter, "os_output_disabled")

        target_ok, target_reason, _target = self.windows_adapter.verify_foreground_target(
            expected_hwnd=request.expected_hwnd
        )
        if not target_ok:
            return DispatchDecision(False, False, request.adapter, target_reason)

        # Execute through single WindowsInputAdapter + InputLedger ownership.
        ok = False
        if request.action == "move":
            ok = self.windows_adapter.move_abs(request.x_px, request.y_px)
        elif request.action == "scroll":
            ok = self.windows_adapter.scroll(request.scroll_steps)
        elif request.action == "down":
            ok = self.ledger.press_owned(request.event_id, request.button_id, InputKind.MOUSE_BUTTON, request.epoch)
        elif request.action == "up":
            ok = self.ledger.release_owned(request.event_id, request.button_id)
        elif request.action == "click":
            down_id = f"{request.event_id}:down"
            up_id = f"{request.event_id}:up"
            pressed = self.ledger.press_owned(down_id, request.button_id, InputKind.MOUSE_BUTTON, request.epoch)
            if pressed:
                ok = self.ledger.release_owned(up_id, request.button_id)
            else:
                ok = False
        else:
            return DispatchDecision(False, False, request.adapter, "unknown_action")

        if not ok:
            reason = self.windows_adapter.disabled_reason or "adapter_dispatch_failed"
            self.last_error = reason
            self.os_output_enabled = False
            self.windows_adapter.disable(reason)
            return DispatchDecision(True, False, request.adapter, reason)

        self._seen_event_ids.add(request.event_id)
        self._last_sequence_by_epoch[request.epoch] = request.sequence
        self.state_machine.record_accepted_sequence(request.sequence)
        self.state_machine.set_held_inputs(self.ledger.owned_inputs())
        return DispatchDecision(True, True, request.adapter, "ok")

    def dispatch_voice_command(
        self,
        proposal: VoiceCommandProposal,
        *,
        hotkey_ready: bool = True,
        watchdog_ok: bool = True,
        lock_valid: bool = True,
        on_execute: Callable[[LocalVoiceCommand], None] | None = None,
    ) -> DispatchDecision:
        """Dispatch one conservative offline local voice command with full safety gates."""
        session = self.state_machine.session

        if proposal.command is LocalVoiceCommand.NONE or proposal.needs_review:
            return DispatchDecision(False, False, "voice_local", proposal.reason or "needs_review")

        if proposal.event_id in self._seen_event_ids:
            return DispatchDecision(False, False, "voice_local", "duplicate_event_id")

        if proposal.epoch != session.epoch:
            return DispatchDecision(False, False, "voice_local", "stale_epoch")

        last_seq = self._last_sequence_by_epoch.get(proposal.epoch)
        if last_seq is not None and proposal.sequence <= last_seq:
            return DispatchDecision(False, False, "voice_local", "stale_sequence")

        if proposal.mode is not session.mode:
            return DispatchDecision(False, False, "voice_local", "mode_mismatch")

        allowed = MODE_ALLOWED_VOICE_COMMANDS.get(session.mode, frozenset())
        if proposal.command not in allowed:
            return DispatchDecision(False, False, "voice_local", "command_not_allowed_for_mode")

        # Voice PAUSE revokes control & releases owned inputs (never replaces physical STOP).
        if proposal.command is LocalVoiceCommand.PAUSE:
            self._seen_event_ids.add(proposal.event_id)
            self._last_sequence_by_epoch[proposal.epoch] = proposal.sequence
            self.release_all_owned("voice_pause")
            self.state_machine.transition(ControlEvent.PAUSE)
            if on_execute is not None:
                on_execute(LocalVoiceCommand.PAUSE)
            return DispatchDecision(True, True, "voice_local", "voice_paused")

        # Normal local commands require active session, ready stop hotkey, watchdog & valid lock.
        if not hotkey_ready:
            return DispatchDecision(False, False, "voice_local", "hotkey_not_ready")
        if not watchdog_ok:
            return DispatchDecision(False, False, "voice_local", "watchdog_not_ok")
        if session.state is not SessionState.ACTIVE:
            return DispatchDecision(False, False, "voice_local", f"state_not_active:{session.state.value}")
        if not session.selected_hand or not lock_valid:
            return DispatchDecision(False, False, "voice_local", "lock_invalid")

        self._seen_event_ids.add(proposal.event_id)
        self._last_sequence_by_epoch[proposal.epoch] = proposal.sequence
        self.state_machine.record_accepted_sequence(proposal.sequence)
        if on_execute is not None:
            on_execute(proposal.command)
        return DispatchDecision(True, True, "voice_local", "ok")
