"""Viewer-local media playback action controller (Phase 13 Part 13.1).

Design rules:
- Pure standard-library module (no Qt, OpenCV, OS input, or system-volume APIs).
- Scoped strictly to ``SessionMode.MEDIA`` and ``SessionState.ACTIVE`` with a
  valid hand lock and matching session epoch.
- One short pinch on ``PLAY_PAUSE_BUTTON`` emits exactly ONE
  ``TOGGLE_PLAY_PAUSE`` action (continuous hold cannot repeat).
- Dragging ``VOLUME_HANDLE`` adjusts **viewer-local volume only** with bounded
  relative values in ``[0.0, 1.0]`` and stops immediately on release, loss,
  pause, wrong mode, epoch change, or explicit Stop.
- ``affects_system_volume`` is ALWAYS ``False``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from aeris.control.session import SessionMode, SessionState

DEFAULT_VIEWER_VOLUME = 0.50
DEFAULT_VOLUME_SENSITIVITY = 1.0


class MediaPlaybackState(str, Enum):
    """Explicit playback states surfaced inside the AERIS media viewer."""

    STOPPED = "Stopped"
    PLAYING = "Playing"
    PAUSED = "Paused"
    ERROR = "Error"


class MediaTarget(str, Enum):
    """Interactive viewer targets hit-tested internally."""

    NONE = "none"
    PLAY_PAUSE_BUTTON = "play_pause_button"
    VOLUME_HANDLE = "volume_handle"


class MediaActionKind(str, Enum):
    """Internal viewer-only media action events."""

    NONE = "none"
    PLAY = "play"
    PAUSE = "pause"
    TOGGLE_PLAY_PAUSE = "toggle_play_pause"
    VOLUME_START = "volume_start"
    VOLUME_CHANGE = "volume_change"
    VOLUME_RELEASE = "volume_release"
    STOP = "stop"


@dataclass(frozen=True)
class MediaActionEvent:
    """Immutable internal event targeting the AERIS media viewer only."""

    kind: MediaActionKind
    volume: float | None
    reason: str
    affects_system_volume: bool = False


def clamp_viewer_volume(value: float) -> float:
    """Clamp viewer volume strictly to finite ``[0.0, 1.0]``."""
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))


class MediaActionController:
    """Maps guarded pinch/drag gestures to viewer-local media commands."""

    def __init__(
        self,
        *,
        initial_volume: float = DEFAULT_VIEWER_VOLUME,
        volume_sensitivity: float = DEFAULT_VOLUME_SENSITIVITY,
    ) -> None:
        if volume_sensitivity <= 0.0 or not math.isfinite(volume_sensitivity):
            raise ValueError("volume_sensitivity must be finite and > 0.")
        self.volume = clamp_viewer_volume(initial_volume)
        self.volume_sensitivity = float(volume_sensitivity)

        self._active_epoch: int | None = None
        self._dragging_volume = False
        self._anchor_x: float | None = None
        self._anchor_volume: float = self.volume
        self._latched_button = False
        self._prev_pinch = False

    @property
    def is_dragging_volume(self) -> bool:
        return self._dragging_volume

    def set_volume(self, value: float) -> float:
        """Directly set bounded viewer-local volume (e.g., slider drag)."""
        self.volume = clamp_viewer_volume(value)
        return self.volume

    def release_all(self, reason: str = "released") -> MediaActionEvent:
        """Immediately stop dragging volume and clear any latched button."""
        was_dragging = self._dragging_volume
        self._dragging_volume = False
        self._anchor_x = None
        self._latched_button = False
        if was_dragging:
            return MediaActionEvent(MediaActionKind.VOLUME_RELEASE, self.volume, reason, False)
        return MediaActionEvent(MediaActionKind.NONE, None, reason, False)

    def stop(self) -> MediaActionEvent:
        """Stop playback and immediately release any active volume drag."""
        self._dragging_volume = False
        self._anchor_x = None
        self._latched_button = False
        self._prev_pinch = False
        return MediaActionEvent(MediaActionKind.STOP, self.volume, "stop_requested", False)

    def step(
        self,
        *,
        target: MediaTarget,
        pinch_active: bool,
        pointer_x: float,
        epoch: int,
        session_state: SessionState,
        mode: SessionMode,
        lock_valid: bool,
    ) -> MediaActionEvent:
        """Advance media gesture state for one frame; viewer-local only."""
        if self._active_epoch is None:
            self._active_epoch = epoch
        elif epoch != self._active_epoch:
            self._active_epoch = epoch
            self._prev_pinch = pinch_active
            return self.release_all("epoch_changed")

        if session_state is not SessionState.ACTIVE or not lock_valid:
            self._prev_pinch = pinch_active
            return self.release_all("session_inactive_or_unlocked")

        if mode is not SessionMode.MEDIA:
            self._prev_pinch = pinch_active
            return self.release_all("wrong_mode")

        if not math.isfinite(pointer_x):
            self._prev_pinch = pinch_active
            return self.release_all("non_finite_pointer")

        pinch_entered = pinch_active and not self._prev_pinch
        pinch_exited = (not pinch_active) and self._prev_pinch
        self._prev_pinch = pinch_active

        # Active volume handle drag takes priority until release.
        if self._dragging_volume:
            if not pinch_active:
                self._dragging_volume = False
                self._anchor_x = None
                return MediaActionEvent(
                    MediaActionKind.VOLUME_RELEASE, self.volume, "handle_released", False
                )
            assert self._anchor_x is not None
            delta = (pointer_x - self._anchor_x) * self.volume_sensitivity
            self.volume = clamp_viewer_volume(self._anchor_volume + delta)
            return MediaActionEvent(
                MediaActionKind.VOLUME_CHANGE, self.volume, "volume_drag", False
            )

        # Fresh pinch starts either a single button latch or a volume handle drag.
        if pinch_entered:
            if target is MediaTarget.VOLUME_HANDLE:
                self._dragging_volume = True
                self._anchor_x = pointer_x
                self._anchor_volume = self.volume
                return MediaActionEvent(
                    MediaActionKind.VOLUME_START, self.volume, "handle_grabbed", False
                )
            if target is MediaTarget.PLAY_PAUSE_BUTTON:
                self._latched_button = True
                return MediaActionEvent(
                    MediaActionKind.NONE, None, "button_latched", False
                )

        # Button action fires ONCE strictly on pinch release while still on the button.
        if self._latched_button:
            if pinch_exited:
                self._latched_button = False
                if target is MediaTarget.PLAY_PAUSE_BUTTON:
                    return MediaActionEvent(
                        MediaActionKind.TOGGLE_PLAY_PAUSE,
                        None,
                        "play_pause_pinch",
                        False,
                    )
                return MediaActionEvent(
                    MediaActionKind.NONE, None, "pinch_released_off_button", False
                )
            if target is not MediaTarget.PLAY_PAUSE_BUTTON:
                self._latched_button = False
                return MediaActionEvent(
                    MediaActionKind.NONE, None, "left_button_before_release", False
                )

        return MediaActionEvent(MediaActionKind.NONE, None, "idle", False)
