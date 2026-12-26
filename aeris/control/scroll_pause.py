"""Two-finger vertical scrolling and open-palm pause dwell (Phase 8 Part 8.4).

Design rules:
- Pure standard-library module (no Qt, OpenCV, MediaPipe, or OS input imports).
- Two-finger scroll pose: index + middle extended, ring + pinky curled.
  * Measures relative vertical movement normalized by ``ReachRange`` height
    (or ``1.0`` when no reach profile is provided).
  * Applies dead zone (ignores small tremors), accumulator, single-frame delta
    cap, step-count cap, and configurable scroll direction.
  * Always sets ``suppress_click=True`` in scroll pose and stops immediately
    (resetting accumulator and anchor) when the pose ends.
- Open-palm pause pose: index + middle + ring + pinky extended, no pinch.
  * Requires uninterrupted trial ``1.0 s`` dwell; resets to ``0.0`` on any
    interruption or pinch conflict.
  * Preempts normal outputs and fires **one** ``PAUSE`` transition while
    releasing any active drag/owned inputs via ``ActionCoordinator`` or
    ``InputLedger``.
  * Vision pause is NEVER a substitute for the physical emergency Stop hotkey.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from aeris.control.actions import ActionCoordinator
from aeris.control.calibration import ReachRange
from aeris.control.gestures import (
    INDEX_MCP_INDEX,
    INDEX_PIP_INDEX,
    INDEX_TIP_INDEX,
    MIDDLE_MCP_INDEX,
    MIDDLE_PIP_INDEX,
    MIDDLE_TIP_INDEX,
    PINKY_MCP_INDEX,
    PINKY_PIP_INDEX,
    PINKY_TIP_INDEX,
    RING_MCP_INDEX,
    RING_PIP_INDEX,
    RING_TIP_INDEX,
    is_finger_curled,
    is_finger_extended,
    validate_landmarks,
)
from aeris.control.session import ControlEvent, ControlStateMachine, SessionState
from aeris.outputs.input_ledger import InputLedger, ReleaseReport

DEFAULT_SCROLL_DEAD_ZONE = 0.02  # reach-normalized tremor dead zone (trial)
DEFAULT_SCROLL_STEP = 0.05  # reach-normalized travel per scroll notch (trial)
DEFAULT_MAX_SCROLL_DELTA = 0.25  # max single-frame reach-normalized delta (trial)
DEFAULT_MAX_SCROLL_STEPS_PER_FRAME = 3
DEFAULT_OPEN_PALM_PAUSE_S = 1.0  # trial uninterrupted dwell duration (1000 ms)


class ScrollPausePose(str, Enum):
    """Classified pose relevant to scrolling and open-palm pause."""

    NONE = "none"
    SCROLL = "scroll"
    OPEN_PALM = "open_palm"
    INVALID = "invalid"


@dataclass(frozen=True)
class ScrollPauseResult:
    """Immutable per-frame output of ScrollPauseController."""

    pose: ScrollPausePose
    scroll_steps: int
    scroll_accumulator: float
    pause_progress: float
    pause_elapsed_s: float
    pause_triggered: bool
    suppress_click: bool
    released_inputs: tuple[str, ...]
    reason: str


def classify_two_finger_scroll_pose(
    hand: object | None,
    *,
    frame_width: float = 1.0,
    frame_height: float = 1.0,
) -> tuple[bool, str]:
    """True when index and middle are extended while ring and pinky are curled."""
    ok, reason = validate_landmarks(hand)
    if not ok:
        return False, reason
    if (
        not (math.isfinite(frame_width) and math.isfinite(frame_height))
        or frame_width <= 0.0
        or frame_height <= 0.0
    ):
        return False, "invalid_frame_dimensions"

    lm = hand.landmarks  # type: ignore[union-attr]
    idx_ext = is_finger_extended(lm, INDEX_MCP_INDEX, INDEX_PIP_INDEX, INDEX_TIP_INDEX, frame_width=frame_width, frame_height=frame_height)
    mid_ext = is_finger_extended(lm, MIDDLE_MCP_INDEX, MIDDLE_PIP_INDEX, MIDDLE_TIP_INDEX, frame_width=frame_width, frame_height=frame_height)
    ring_curled = is_finger_curled(lm, RING_PIP_INDEX, RING_TIP_INDEX, frame_width=frame_width, frame_height=frame_height)
    pinky_curled = is_finger_curled(lm, PINKY_PIP_INDEX, PINKY_TIP_INDEX, frame_width=frame_width, frame_height=frame_height)
    if idx_ext and mid_ext and ring_curled and pinky_curled:
        return True, "two_finger_scroll"
    return False, "not_scroll_pose"


def classify_open_palm_pose(
    hand: object | None,
    *,
    frame_width: float = 1.0,
    frame_height: float = 1.0,
) -> tuple[bool, str]:
    """True when index, middle, ring, and pinky are all clearly extended."""
    ok, reason = validate_landmarks(hand)
    if not ok:
        return False, reason
    if (
        not (math.isfinite(frame_width) and math.isfinite(frame_height))
        or frame_width <= 0.0
        or frame_height <= 0.0
    ):
        return False, "invalid_frame_dimensions"

    lm = hand.landmarks  # type: ignore[union-attr]
    all_ext = (
        is_finger_extended(lm, INDEX_MCP_INDEX, INDEX_PIP_INDEX, INDEX_TIP_INDEX, frame_width=frame_width, frame_height=frame_height)
        and is_finger_extended(lm, MIDDLE_MCP_INDEX, MIDDLE_PIP_INDEX, MIDDLE_TIP_INDEX, frame_width=frame_width, frame_height=frame_height)
        and is_finger_extended(lm, RING_MCP_INDEX, RING_PIP_INDEX, RING_TIP_INDEX, frame_width=frame_width, frame_height=frame_height)
        and is_finger_extended(lm, PINKY_MCP_INDEX, PINKY_PIP_INDEX, PINKY_TIP_INDEX, frame_width=frame_width, frame_height=frame_height)
    )
    if all_ext:
        return True, "open_palm"
    return False, "not_open_palm"


class ScrollPauseController:
    """Combines two-finger vertical scroll with 1 s open-palm pause dwell."""

    def __init__(
        self,
        *,
        reach_range: ReachRange | None = None,
        dead_zone: float = DEFAULT_SCROLL_DEAD_ZONE,
        scroll_step: float = DEFAULT_SCROLL_STEP,
        max_delta: float = DEFAULT_MAX_SCROLL_DELTA,
        max_steps_per_frame: int = DEFAULT_MAX_SCROLL_STEPS_PER_FRAME,
        pause_dwell_s: float = DEFAULT_OPEN_PALM_PAUSE_S,
        mirrored: bool = True,
        natural_scroll: bool = True,
        coordinator: ActionCoordinator | None = None,
        state_machine: ControlStateMachine | None = None,
        ledger: InputLedger | None = None,
    ) -> None:
        if dead_zone < 0.0 or not math.isfinite(dead_zone):
            raise ValueError("dead_zone must be finite and non-negative.")
        if scroll_step <= 0.0 or not math.isfinite(scroll_step):
            raise ValueError("scroll_step must be positive and finite.")
        if max_delta <= 0.0 or not math.isfinite(max_delta):
            raise ValueError("max_delta must be positive and finite.")
        if max_steps_per_frame < 1:
            raise ValueError("max_steps_per_frame must be >= 1.")
        if pause_dwell_s <= 0.0 or not math.isfinite(pause_dwell_s):
            raise ValueError("pause_dwell_s must be positive and finite.")

        self.reach_range = reach_range
        self.dead_zone = float(dead_zone)
        self.scroll_step = float(scroll_step)
        self.max_delta = float(max_delta)
        self.max_steps_per_frame = int(max_steps_per_frame)
        self.pause_dwell_s = float(pause_dwell_s)
        self.mirrored = bool(mirrored)
        self.natural_scroll = bool(natural_scroll)

        self._coordinator = coordinator
        self._sm = state_machine or (coordinator.state_machine if coordinator is not None else None)
        self._ledger = ledger or (coordinator.ledger if coordinator is not None else None)

        self._active_epoch: int | None = None
        self._last_sequence: int | None = None
        self._scroll_anchor_y: float | None = None
        self._scroll_accumulator = 0.0
        self._pause_started_at_s: float | None = None
        self._pause_consumed = False
        self.pause_event_count = 0

    def _reach_height(self) -> float:
        if self.reach_range is None:
            return 1.0
        span = self.reach_range.max_y - self.reach_range.min_y
        if not math.isfinite(span) or span <= 0.01:
            return 1.0
        return float(span)

    def _reset_scroll(self) -> None:
        self._scroll_anchor_y = None
        self._scroll_accumulator = 0.0

    def _reset_pause(self) -> None:
        self._pause_started_at_s = None

    def reset(self, *, new_epoch: int | None = None) -> None:
        self._reset_scroll()
        self._reset_pause()
        self._pause_consumed = False
        self._active_epoch = new_epoch
        self._last_sequence = None

    def _execute_pause(self) -> tuple[str, ...]:
        """Fire a single PAUSE event (never STOP) and release owned drag/inputs."""
        already_paused = self._sm is not None and self._sm.session.state is SessionState.PAUSED
        if self._coordinator is not None:
            report: ReleaseReport = self._coordinator.halt_and_release(
                ControlEvent.PAUSE,
                reason="open_palm_pause",
            )
            if not already_paused:
                self.pause_event_count += 1
            return report.released

        released: tuple[str, ...] = ()
        if self._ledger is not None:
            released = self._ledger.release_all(reason="open_palm_pause").released
        if self._sm is not None:
            res = self._sm.transition(ControlEvent.PAUSE)
            self._sm.set_held_inputs(self._ledger.owned_inputs() if self._ledger is not None else ())
            if res.accepted:
                self.pause_event_count += 1
        else:
            self.pause_event_count += 1
        return released

    def update(
        self,
        hand: object | None,
        *,
        frame_width: float,
        frame_height: float,
        epoch: int,
        sequence: int,
        timestamp_s: float,
        lock_valid: bool = True,
        pinch_active: bool = False,
    ) -> ScrollPauseResult:
        """Process one unmirrored source frame for scrolling and open-palm pause."""
        if not math.isfinite(timestamp_s):
            self._reset_scroll()
            self._reset_pause()
            return ScrollPauseResult(
                pose=ScrollPausePose.INVALID,
                scroll_steps=0,
                scroll_accumulator=0.0,
                pause_progress=0.0,
                pause_elapsed_s=0.0,
                pause_triggered=False,
                suppress_click=False,
                released_inputs=(),
                reason="invalid_timestamp",
            )

        if self._active_epoch is None:
            self._active_epoch = epoch
        elif epoch != self._active_epoch:
            self.reset(new_epoch=epoch)

        if self._last_sequence is not None and sequence <= self._last_sequence:
            return ScrollPauseResult(
                pose=ScrollPausePose.NONE,
                scroll_steps=0,
                scroll_accumulator=self._scroll_accumulator,
                pause_progress=0.0,
                pause_elapsed_s=0.0,
                pause_triggered=False,
                suppress_click=self._scroll_anchor_y is not None,
                released_inputs=(),
                reason="stale_sequence",
            )
        self._last_sequence = sequence

        if not lock_valid:
            self._reset_scroll()
            self._reset_pause()
            return ScrollPauseResult(
                pose=ScrollPausePose.INVALID,
                scroll_steps=0,
                scroll_accumulator=0.0,
                pause_progress=0.0,
                pause_elapsed_s=0.0,
                pause_triggered=False,
                suppress_click=False,
                released_inputs=(),
                reason="lock_invalid",
            )

        ok, lm_reason = validate_landmarks(hand)
        if not ok:
            self._reset_scroll()
            self._reset_pause()
            return ScrollPauseResult(
                pose=ScrollPausePose.INVALID,
                scroll_steps=0,
                scroll_accumulator=0.0,
                pause_progress=0.0,
                pause_elapsed_s=0.0,
                pause_triggered=False,
                suppress_click=False,
                released_inputs=(),
                reason=lm_reason,
            )

        is_palm, _ = classify_open_palm_pose(hand, frame_width=frame_width, frame_height=frame_height)
        is_scroll, _ = classify_two_finger_scroll_pose(hand, frame_width=frame_width, frame_height=frame_height)

        # Open-palm pause preempts normal outputs (but never replaces physical Stop).
        if is_palm and not pinch_active:
            self._reset_scroll()
            if self._pause_consumed:
                return ScrollPauseResult(
                    pose=ScrollPausePose.OPEN_PALM,
                    scroll_steps=0,
                    scroll_accumulator=0.0,
                    pause_progress=1.0,
                    pause_elapsed_s=self.pause_dwell_s,
                    pause_triggered=False,
                    suppress_click=True,
                    released_inputs=(),
                    reason="pause_already_consumed",
                )
            if self._pause_started_at_s is None:
                self._pause_started_at_s = timestamp_s
            elapsed = max(0.0, timestamp_s - self._pause_started_at_s)
            progress = min(1.0, elapsed / self.pause_dwell_s)
            if elapsed + 1e-12 < self.pause_dwell_s:
                return ScrollPauseResult(
                    pose=ScrollPausePose.OPEN_PALM,
                    scroll_steps=0,
                    scroll_accumulator=0.0,
                    pause_progress=progress,
                    pause_elapsed_s=elapsed,
                    pause_triggered=False,
                    suppress_click=True,
                    released_inputs=(),
                    reason="open_palm_dwelling",
                )

            # Uninterrupted 1.0 s open-palm dwell completed -> emit single PAUSE.
            self._pause_consumed = True
            self._reset_pause()
            released = self._execute_pause()
            return ScrollPauseResult(
                pose=ScrollPausePose.OPEN_PALM,
                scroll_steps=0,
                scroll_accumulator=0.0,
                pause_progress=1.0,
                pause_elapsed_s=elapsed,
                pause_triggered=True,
                suppress_click=True,
                released_inputs=released,
                reason="open_palm_paused",
            )

        # Leaving open palm resets dwell progress and re-arms future pause.
        self._reset_pause()
        self._pause_consumed = False

        # Two-finger scroll pose (always suppresses clicks).
        if is_scroll:
            if pinch_active:
                # Pinch conflict suppresses both click and scroll safely.
                self._reset_scroll()
                return ScrollPauseResult(
                    pose=ScrollPausePose.SCROLL,
                    scroll_steps=0,
                    scroll_accumulator=0.0,
                    pause_progress=0.0,
                    pause_elapsed_s=0.0,
                    pause_triggered=False,
                    suppress_click=True,
                    released_inputs=(),
                    reason="pinch_conflict_suppressed",
                )

            lm = hand.landmarks  # type: ignore[union-attr]
            mid_y = (float(lm[INDEX_TIP_INDEX].y) + float(lm[MIDDLE_TIP_INDEX].y)) * 0.5
            if self._scroll_anchor_y is None:
                self._scroll_anchor_y = mid_y
                return ScrollPauseResult(
                    pose=ScrollPausePose.SCROLL,
                    scroll_steps=0,
                    scroll_accumulator=0.0,
                    pause_progress=0.0,
                    pause_elapsed_s=0.0,
                    pause_triggered=False,
                    suppress_click=True,
                    released_inputs=(),
                    reason="scroll_engaged",
                )

            reach_h = self._reach_height()
            raw_delta = (mid_y - self._scroll_anchor_y) / reach_h
            self._scroll_anchor_y = mid_y

            # Ignore small tremors inside dead zone.
            if abs(raw_delta) <= self.dead_zone:
                return ScrollPauseResult(
                    pose=ScrollPausePose.SCROLL,
                    scroll_steps=0,
                    scroll_accumulator=self._scroll_accumulator,
                    pause_progress=0.0,
                    pause_elapsed_s=0.0,
                    pause_triggered=False,
                    suppress_click=True,
                    released_inputs=(),
                    reason="scroll_dead_zone",
                )

            # Cap extreme single-frame jumps.
            capped_delta = max(-self.max_delta, min(self.max_delta, raw_delta))
            # Image Y grows downward: hand moving UP gives raw_delta < 0.
            # With natural_scroll=True, moving hand UP emits positive scroll-up steps.
            # Horizontal mirroring does not invert vertical axis.
            direction = -1.0 if self.natural_scroll else 1.0
            self._scroll_accumulator += capped_delta * direction

            raw_steps = int(self._scroll_accumulator / self.scroll_step)
            steps = max(-self.max_steps_per_frame, min(self.max_steps_per_frame, raw_steps))
            if steps != 0:
                self._scroll_accumulator -= steps * self.scroll_step
                # Bound residual accumulator after clamping large jumps.
                self._scroll_accumulator = max(
                    -self.scroll_step,
                    min(self.scroll_step, self._scroll_accumulator),
                )

            return ScrollPauseResult(
                pose=ScrollPausePose.SCROLL,
                scroll_steps=steps,
                scroll_accumulator=self._scroll_accumulator,
                pause_progress=0.0,
                pause_elapsed_s=0.0,
                pause_triggered=False,
                suppress_click=True,
                released_inputs=(),
                reason="scrolling" if steps != 0 else "scroll_accumulating",
            )

        # Pose exited -> stop scrolling immediately and reset state.
        self._reset_scroll()
        return ScrollPauseResult(
            pose=ScrollPausePose.NONE,
            scroll_steps=0,
            scroll_accumulator=0.0,
            pause_progress=0.0,
            pause_elapsed_s=0.0,
            pause_triggered=False,
            suppress_click=False,
            released_inputs=(),
            reason="idle",
        )
