"""Live session state types (separate from user preferences)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from aeris.config import AerisSettings


class SessionState(str, Enum):
    """Typed session lifecycle states (Phase 1 stays in PAUSED)."""

    PAUSED = "Paused"
    SEARCHING = "Searching"
    READY = "Ready"
    ACTIVE = "Active"
    LOST = "Lost"
    STOPPED = "Stopped"


@dataclass(frozen=True)
class Session:
    """Immutable snapshot of a live session starting paused."""

    state: SessionState = SessionState.PAUSED
    selected_hand: str | None = None
    held_inputs: tuple[str, ...] = ()
    settings: AerisSettings = field(default_factory=AerisSettings)
    epoch: int = 0


def create_session(settings: AerisSettings, epoch: int = 0) -> Session:
    """Create a fresh paused session with no selected hand or held inputs."""
    return Session(
        state=SessionState.PAUSED,
        selected_hand=None,
        held_inputs=(),
        settings=settings,
        epoch=epoch,
    )


def pause_session(session: Session) -> Session:
    """Return a clean Paused session keeping epoch while clearing hand and held inputs."""
    return Session(
        state=SessionState.PAUSED,
        selected_hand=None,
        held_inputs=(),
        settings=session.settings,
        epoch=session.epoch,
    )


def next_session_epoch(session: Session) -> Session:
    """Start a fresh Paused session with an incremented epoch."""
    return Session(
        state=SessionState.PAUSED,
        selected_hand=None,
        held_inputs=(),
        settings=session.settings,
        epoch=session.epoch + 1,
    )


def mark_lost_session(session: Session) -> Session:
    """Transition a session to Lost, clearing selected hand and held inputs."""
    return Session(
        state=SessionState.LOST,
        selected_hand=None,
        held_inputs=(),
        settings=session.settings,
        epoch=session.epoch,
    )


def is_frame_epoch_current(session: Session, frame_epoch: int) -> bool:
    """Return True only when ``frame_epoch`` matches the active session epoch."""
    return frame_epoch == session.epoch
