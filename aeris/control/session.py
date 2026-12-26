"""Live session state types and explicit control state machine (Phase 7 Part 7.1)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum

from aeris.config import AerisSettings


class SessionState(str, Enum):
    """Typed session lifecycle states (always starts in PAUSED)."""

    PAUSED = "Paused"
    SEARCHING = "Searching"
    READY = "Ready"
    ACTIVE = "Active"
    LOST = "Lost"
    STOPPED = "Stopped"


class SessionMode(str, Enum):
    """Scoped operating mode for action authorization."""

    PRACTICE = "practice"
    DESKTOP = "desktop"
    KEYBOARD = "keyboard"
    SLIDES = "slides"
    DRAW = "draw"
    MEDIA = "media"
    VIEWER_3D = "viewer_3d"


class ControlEvent(str, Enum):
    """Explicit events accepted by ControlStateMachine."""

    START = "start"
    LOCK_ACQUIRED = "lock_acquired"
    ENABLE_ACTIVE = "enable_active"
    TRACKING_LOST = "tracking_lost"
    PAUSE = "pause"
    STOP = "stop"
    RESTART = "restart"
    MODE_SWITCH = "mode_switch"


@dataclass(frozen=True)
class Session:
    """Immutable snapshot of a live session starting paused."""

    state: SessionState = SessionState.PAUSED
    selected_hand: str | None = None
    held_inputs: tuple[str, ...] = ()
    settings: AerisSettings = field(default_factory=AerisSettings)
    epoch: int = 0
    mode: SessionMode = SessionMode.PRACTICE
    last_accepted_sequence: int = -1
    mode_generation: int = 0


@dataclass(frozen=True)
class TransitionResult:
    """Outcome of applying a ControlEvent to ControlStateMachine."""

    accepted: bool
    session: Session
    reason: str
    released_inputs: tuple[str, ...] = ()
    cancel_queued: bool = False


def create_session(
    settings: AerisSettings,
    epoch: int = 0,
    mode: SessionMode = SessionMode.PRACTICE,
) -> Session:
    """Create a fresh paused session with no selected hand or held inputs."""
    return Session(
        state=SessionState.PAUSED,
        selected_hand=None,
        held_inputs=(),
        settings=settings,
        epoch=epoch,
        mode=mode,
        last_accepted_sequence=-1,
    )


def pause_session(session: Session) -> Session:
    """Return a clean Paused session keeping epoch while clearing hand and held inputs."""
    return Session(
        state=SessionState.PAUSED,
        selected_hand=None,
        held_inputs=(),
        settings=session.settings,
        epoch=session.epoch,
        mode=session.mode,
        last_accepted_sequence=session.last_accepted_sequence,
    )


def next_session_epoch(session: Session) -> Session:
    """Start a fresh Paused session with an incremented epoch."""
    return Session(
        state=SessionState.PAUSED,
        selected_hand=None,
        held_inputs=(),
        settings=session.settings,
        epoch=session.epoch + 1,
        mode=session.mode,
        last_accepted_sequence=-1,
    )


def mark_lost_session(session: Session) -> Session:
    """Transition a session to Lost, clearing selected hand and held inputs."""
    return Session(
        state=SessionState.LOST,
        selected_hand=None,
        held_inputs=(),
        settings=session.settings,
        epoch=session.epoch,
        mode=session.mode,
        last_accepted_sequence=session.last_accepted_sequence,
    )


def is_frame_epoch_current(session: Session, frame_epoch: int) -> bool:
    """Return True only when ``frame_epoch`` matches the active session epoch."""
    return frame_epoch == session.epoch


def is_ai_context_current(
    session: Session,
    *,
    epoch: int,
    mode_generation: int,
) -> bool:
    """Return True only when both epoch and mode generation match ``session``."""
    return epoch == session.epoch and mode_generation == session.mode_generation


class ControlStateMachine:
    """Single owner of live control state, epoch, mode, and accepted sequence.

    Rules:
    - Starts in PAUSED with practice mode enabled.
    - STOP takes precedence from every state, increments epoch, releases held
      inputs, cancels queued work, and never resumes on a vision callback.
    - Entering ACTIVE requires READY + neutral pose + deliberate user approval.
    """

    def __init__(self, initial_session: Session) -> None:
        self._session = Session(
            state=SessionState.PAUSED,
            selected_hand=None,
            held_inputs=(),
            settings=initial_session.settings,
            epoch=initial_session.epoch,
            mode=initial_session.mode,
            last_accepted_sequence=-1,
            mode_generation=initial_session.mode_generation,
        )

    @property
    def session(self) -> Session:
        return self._session

    def record_accepted_sequence(self, sequence: int) -> None:
        if sequence > self._session.last_accepted_sequence:
            self._session = replace(self._session, last_accepted_sequence=sequence)

    def set_held_inputs(self, held_inputs: tuple[str, ...]) -> None:
        self._session = replace(self._session, held_inputs=tuple(held_inputs))

    def transition(
        self,
        event: ControlEvent,
        *,
        epoch: int | None = None,
        selected_hand: str | None = None,
        neutral_pose: bool = False,
        user_approved: bool = False,
        new_mode: SessionMode | None = None,
        sequence: int | None = None,
        advance_epoch: bool = False,
    ) -> TransitionResult:
        current = self._session

        # STOP always takes highest precedence regardless of current state or vision epoch.
        if event is ControlEvent.STOP:
            released = current.held_inputs
            self._session = Session(
                state=SessionState.STOPPED,
                selected_hand=None,
                held_inputs=(),
                settings=current.settings,
                epoch=current.epoch + 1,
                mode=current.mode,
                last_accepted_sequence=-1,
                mode_generation=current.mode_generation + 1,
            )
            return TransitionResult(
                accepted=True,
                session=self._session,
                reason="emergency_stop",
                released_inputs=released,
                cancel_queued=True,
            )

        # Manual restart from STOPPED moves to a fresh PAUSED epoch.
        if event is ControlEvent.RESTART:
            if current.state is not SessionState.STOPPED:
                return TransitionResult(False, current, "restart_only_from_stopped")
            self._session = Session(
                state=SessionState.PAUSED,
                selected_hand=None,
                held_inputs=(),
                settings=current.settings,
                epoch=current.epoch + 1,
                mode=current.mode,
                last_accepted_sequence=-1,
                mode_generation=current.mode_generation + 1,
            )
            return TransitionResult(True, self._session, "restarted_paused", cancel_queued=True)

        # Once STOPPED, no vision or ordinary event may resume control.
        if current.state is SessionState.STOPPED:
            return TransitionResult(False, current, "session_stopped")

        # Reject events from stale epochs.
        if epoch is not None and epoch != current.epoch:
            return TransitionResult(False, current, "stale_epoch")

        # Reject duplicate or out-of-order sequences when provided.
        if sequence is not None and sequence <= current.last_accepted_sequence:
            return TransitionResult(False, current, "stale_sequence")

        if event is ControlEvent.MODE_SWITCH:
            if new_mode is None:
                return TransitionResult(False, current, "missing_mode")
            released = current.held_inputs
            self._session = Session(
                state=SessionState.PAUSED,
                selected_hand=None,
                held_inputs=(),
                settings=current.settings,
                epoch=current.epoch + 1,
                mode=new_mode,
                last_accepted_sequence=-1,
                mode_generation=current.mode_generation + 1,
            )
            return TransitionResult(
                accepted=True,
                session=self._session,
                reason="mode_switched_paused",
                released_inputs=released,
                cancel_queued=True,
            )

        if event is ControlEvent.PAUSE:
            if current.state is SessionState.PAUSED:
                return TransitionResult(False, current, "already_paused")
            released = current.held_inputs
            self._session = pause_session(current)
            return TransitionResult(
                accepted=True,
                session=self._session,
                reason="paused",
                released_inputs=released,
                cancel_queued=True,
            )

        if event is ControlEvent.START:
            if current.state is not SessionState.PAUSED:
                return TransitionResult(False, current, "start_requires_paused")
            self._session = replace(current, state=SessionState.SEARCHING, selected_hand=None, held_inputs=())
            return TransitionResult(True, self._session, "searching")

        if event is ControlEvent.LOCK_ACQUIRED:
            if current.state not in (SessionState.SEARCHING, SessionState.LOST):
                return TransitionResult(False, current, "lock_requires_searching_or_lost")
            if not selected_hand:
                return TransitionResult(False, current, "missing_selected_hand")
            next_seq = (
                sequence if sequence is not None else current.last_accepted_sequence
            )
            self._session = replace(
                current,
                state=SessionState.READY,
                selected_hand=selected_hand,
                held_inputs=(),
                last_accepted_sequence=next_seq,
            )
            return TransitionResult(True, self._session, "ready")

        if event is ControlEvent.ENABLE_ACTIVE:
            if current.state is not SessionState.READY:
                return TransitionResult(False, current, "active_requires_ready")
            if not current.selected_hand:
                return TransitionResult(False, current, "no_control_hand")
            if not neutral_pose:
                return TransitionResult(False, current, "neutral_pose_required")
            if not user_approved:
                return TransitionResult(False, current, "user_approval_required")
            if advance_epoch:
                self._session = replace(
                    current,
                    state=SessionState.ACTIVE,
                    epoch=current.epoch + 1,
                    last_accepted_sequence=-1,
                )
            else:
                self._session = replace(current, state=SessionState.ACTIVE)
            return TransitionResult(True, self._session, "active")

        if event is ControlEvent.TRACKING_LOST:
            if current.state not in (SessionState.SEARCHING, SessionState.READY, SessionState.ACTIVE):
                return TransitionResult(False, current, "tracking_lost_ignored")
            released = current.held_inputs
            self._session = mark_lost_session(current)
            return TransitionResult(
                accepted=True,
                session=self._session,
                reason="tracking_lost",
                released_inputs=released,
                cancel_queued=True,
            )

        return TransitionResult(False, current, "unknown_event")
