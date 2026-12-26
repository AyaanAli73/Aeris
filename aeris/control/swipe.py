"""Time-windowed horizontal swipe detector for Slides mode (Phase 10 Part 10.2).

Design rules:
- Pure standard-library module (no Qt, OpenCV, MediaPipe, or OS input imports).
- Uses calibrated reach width (trial travel fraction ``0.25``) and monotonic
  elapsed window ``250-800 ms``.
- Determines direction **once** in displayed coordinates (accounting for
  horizontal mirror preference).
- Checks vertical drift ratio, consistent direction, and continuous valid lock.
- Latches after one trigger (or expiry) until the hand settles for
  ``settle_time_s`` before accepting another swipe.
- Restricted strictly to ``Slides`` mode; discards stale observations on mode
  generation change, epoch change, or Stop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

DEFAULT_SWIPE_MIN_TRAVEL_FRACTION = 0.25  # 25% of calibrated width (trial)
DEFAULT_SWIPE_MIN_DURATION_S = 0.250  # 250 ms minimum elapsed (trial)
DEFAULT_SWIPE_MAX_DURATION_S = 0.800  # 800 ms maximum elapsed (trial)
DEFAULT_SWIPE_MAX_VERTICAL_RATIO = 0.45  # max |dy| / |dx|
DEFAULT_SWIPE_SETTLE_TIME_S = 0.200  # settle hold before re-arming (trial)
DEFAULT_SWIPE_SETTLE_STEP_FRACTION = 0.025  # step size considered still
DEFAULT_SWIPE_START_STEP_FRACTION = 0.015  # jitter threshold to start swipe
DEFAULT_SWIPE_REVERSAL_TOL_FRACTION = 0.03  # max allowed backward bounce


class SwipeDirection(str, Enum):
    """Displayed-coordinate horizontal swipe direction."""

    NONE = "none"
    LEFT = "left"
    RIGHT = "right"


@dataclass(frozen=True)
class SwipeResult:
    """Immutable outcome of one SwipeDetector frame evaluation."""

    direction: SwipeDirection
    triggered: bool
    travel_fraction: float
    elapsed_s: float
    state: str  # "idle" | "tracking" | "latched_settling" | "blocked"
    reason: str


class SwipeDetector:
    """Detects single clean horizontal open-hand swipes in Slides mode."""

    def __init__(
        self,
        *,
        calibrated_width: float = 1.0,
        mirrored: bool = True,
        min_travel_fraction: float = DEFAULT_SWIPE_MIN_TRAVEL_FRACTION,
        min_duration_s: float = DEFAULT_SWIPE_MIN_DURATION_S,
        max_duration_s: float = DEFAULT_SWIPE_MAX_DURATION_S,
        max_vertical_ratio: float = DEFAULT_SWIPE_MAX_VERTICAL_RATIO,
        settle_time_s: float = DEFAULT_SWIPE_SETTLE_TIME_S,
        settle_step_fraction: float = DEFAULT_SWIPE_SETTLE_STEP_FRACTION,
        start_step_fraction: float = DEFAULT_SWIPE_START_STEP_FRACTION,
        reversal_tol_fraction: float = DEFAULT_SWIPE_REVERSAL_TOL_FRACTION,
    ) -> None:
        if calibrated_width <= 0.0 or not math.isfinite(calibrated_width):
            raise ValueError("calibrated_width must be positive and finite.")
        if min_travel_fraction <= 0.0 or not math.isfinite(min_travel_fraction):
            raise ValueError("min_travel_fraction must be positive and finite.")
        if min_duration_s <= 0.0 or max_duration_s < min_duration_s:
            raise ValueError("Require 0 < min_duration_s <= max_duration_s.")

        self.calibrated_width = float(calibrated_width)
        self.mirrored = bool(mirrored)
        self.min_travel_fraction = float(min_travel_fraction)
        self.min_duration_s = float(min_duration_s)
        self.max_duration_s = float(max_duration_s)
        self.max_vertical_ratio = float(max_vertical_ratio)
        self.settle_time_s = float(settle_time_s)
        self.settle_step_fraction = float(settle_step_fraction)
        self.start_step_fraction = float(start_step_fraction)
        self.reversal_tol_fraction = float(reversal_tol_fraction)

        self._active_epoch: int | None = None
        self._active_generation: int | None = None
        self._last_sequence: int | None = None
        self._state = "idle"

        self._prev_disp_x: float | None = None
        self._prev_y: float | None = None
        self._start_disp_x: float | None = None
        self._start_y: float | None = None
        self._start_t: float | None = None
        self._dir_sign: int = 0  # -1 = left, +1 = right
        self._peak_travel: float = 0.0
        self._settle_started_t: float | None = None
        self.trigger_count = 0

    def _clear_tracking(self) -> None:
        self._start_disp_x = None
        self._start_y = None
        self._start_t = None
        self._dir_sign = 0
        self._peak_travel = 0.0

    def reset(
        self,
        *,
        epoch: int | None = None,
        mode_generation: int | None = None,
    ) -> None:
        """Discard all tracking/settle state cleanly on mode switch, pause, or Stop."""
        self._clear_tracking()
        self._prev_disp_x = None
        self._prev_y = None
        self._settle_started_t = None
        self._state = "idle"
        self._active_epoch = epoch
        self._active_generation = mode_generation
        self._last_sequence = None

    def _to_displayed_x(self, x: float) -> float:
        return (1.0 - x) if self.mirrored else x

    def _enter_latch(self, timestamp_s: float) -> None:
        self._clear_tracking()
        self._state = "latched_settling"
        self._settle_started_t = timestamp_s

    def update(
        self,
        *,
        hand_x: float | None,
        hand_y: float | None,
        timestamp_s: float,
        epoch: int,
        sequence: int,
        mode_generation: int = 0,
        active_tool: str = "slides",
        open_hand: bool = True,
        lock_valid: bool = True,
        calibrated_width: float | None = None,
    ) -> SwipeResult:
        """Evaluate one source frame for a horizontal open-hand swipe."""
        if not math.isfinite(timestamp_s):
            self.reset(epoch=epoch, mode_generation=mode_generation)
            return SwipeResult(SwipeDirection.NONE, False, 0.0, 0.0, "blocked", "invalid_timestamp")

        if (
            self._active_epoch is not None
            and epoch != self._active_epoch
        ) or (
            self._active_generation is not None
            and mode_generation != self._active_generation
        ):
            self.reset(epoch=epoch, mode_generation=mode_generation)
            return SwipeResult(SwipeDirection.NONE, False, 0.0, 0.0, "idle", "stale_context_reset")

        self._active_epoch = epoch
        self._active_generation = mode_generation

        if self._last_sequence is not None and sequence <= self._last_sequence:
            return SwipeResult(SwipeDirection.NONE, False, 0.0, 0.0, self._state, "stale_sequence")
        self._last_sequence = sequence

        if active_tool != "slides":
            self.reset(epoch=epoch, mode_generation=mode_generation)
            return SwipeResult(SwipeDirection.NONE, False, 0.0, 0.0, "blocked", "not_slides_mode")

        if not lock_valid:
            self.reset(epoch=epoch, mode_generation=mode_generation)
            return SwipeResult(SwipeDirection.NONE, False, 0.0, 0.0, "blocked", "lock_invalid")

        if not open_hand:
            self._clear_tracking()
            if self._state == "tracking":
                self._state = "idle"
            return SwipeResult(SwipeDirection.NONE, False, 0.0, 0.0, "blocked", "not_open_hand")

        if (
            hand_x is None
            or hand_y is None
            or not (math.isfinite(hand_x) and math.isfinite(hand_y))
        ):
            self.reset(epoch=epoch, mode_generation=mode_generation)
            return SwipeResult(SwipeDirection.NONE, False, 0.0, 0.0, "blocked", "invalid_coordinates")

        width = self.calibrated_width if calibrated_width is None else float(calibrated_width)
        if width <= 0.0 or not math.isfinite(width):
            return SwipeResult(SwipeDirection.NONE, False, 0.0, 0.0, "blocked", "invalid_calibrated_width")

        disp_x = self._to_displayed_x(float(hand_x))
        cur_y = float(hand_y)

        if self._prev_disp_x is None or self._prev_y is None:
            self._prev_disp_x = disp_x
            self._prev_y = cur_y
            return SwipeResult(SwipeDirection.NONE, False, 0.0, 0.0, self._state, "anchor_initialized")

        step_dx = (disp_x - self._prev_disp_x) / width
        step_dy = (cur_y - self._prev_y) / width
        self._prev_disp_x = disp_x
        self._prev_y = cur_y

        # Wait until hand settles before accepting another swipe.
        if self._state == "latched_settling":
            if abs(step_dx) <= self.settle_step_fraction and abs(step_dy) <= self.settle_step_fraction:
                if self._settle_started_t is None:
                    self._settle_started_t = timestamp_s
                if (timestamp_s - self._settle_started_t) + 1e-12 >= self.settle_time_s:
                    self._state = "idle"
                    self._settle_started_t = None
                    return SwipeResult(SwipeDirection.NONE, False, 0.0, 0.0, "idle", "settled_rearmed")
            else:
                # Still moving -> restart settle countdown.
                self._settle_started_t = timestamp_s
            return SwipeResult(SwipeDirection.NONE, False, 0.0, 0.0, "latched_settling", "awaiting_settle")

        # Idle -> start tracking only on deliberate horizontal motion above jitter threshold.
        if self._state == "idle":
            if abs(step_dx) < self.start_step_fraction:
                return SwipeResult(SwipeDirection.NONE, False, 0.0, 0.0, "idle", "below_jitter_threshold")
            if abs(step_dy) > abs(step_dx) * self.max_vertical_ratio and abs(step_dy) >= self.start_step_fraction:
                return SwipeResult(SwipeDirection.NONE, False, 0.0, 0.0, "idle", "vertical_motion_ignored")
            self._state = "tracking"
            self._start_disp_x = disp_x - step_dx * width
            self._start_y = cur_y - step_dy * width
            self._start_t = timestamp_s
            self._dir_sign = 1 if step_dx > 0 else -1
            self._peak_travel = abs(step_dx)
            return SwipeResult(SwipeDirection.NONE, False, abs(step_dx), 0.0, "tracking", "swipe_started")

        # Active tracking evaluation.
        start_x = self._start_disp_x if self._start_disp_x is not None else disp_x
        start_y = self._start_y if self._start_y is not None else cur_y
        start_t = self._start_t if self._start_t is not None else timestamp_s

        dx_frac = (disp_x - start_x) / width
        dy_frac = (cur_y - start_y) / width
        elapsed_s = max(0.0, timestamp_s - start_t)
        signed_travel = dx_frac * self._dir_sign

        # Check vertical drift.
        if abs(dy_frac) > max(0.03, abs(dx_frac) * self.max_vertical_ratio):
            self._clear_tracking()
            self._state = "idle"
            return SwipeResult(SwipeDirection.NONE, False, abs(dx_frac), elapsed_s, "idle", "vertical_drift")

        # Check consistent direction (reject sharp bounce/reversal).
        if signed_travel < self._peak_travel - self.reversal_tol_fraction:
            self._clear_tracking()
            self._state = "idle"
            return SwipeResult(SwipeDirection.NONE, False, max(0.0, signed_travel), elapsed_s, "idle", "direction_reversed")

        if signed_travel > self._peak_travel:
            self._peak_travel = signed_travel

        # Check upper time bound (prolonged sweep expires and latches until settled).
        if elapsed_s - 1e-12 > self.max_duration_s:
            self._enter_latch(timestamp_s)
            return SwipeResult(
                SwipeDirection.NONE,
                False,
                max(0.0, signed_travel),
                elapsed_s,
                "latched_settling",
                "exceeded_max_duration",
            )

        # Wait until travel crosses 25% of calibrated width.
        if signed_travel + 1e-12 < self.min_travel_fraction:
            return SwipeResult(
                SwipeDirection.NONE,
                False,
                max(0.0, signed_travel),
                elapsed_s,
                "tracking",
                "insufficient_travel",
            )

        # Wait until elapsed reaches minimum duration (250 ms).
        if elapsed_s + 1e-12 < self.min_duration_s:
            return SwipeResult(
                SwipeDirection.NONE,
                False,
                signed_travel,
                elapsed_s,
                "tracking",
                "below_min_duration",
            )

        # Valid swipe inside [250 ms, 800 ms] with >= 25% travel!
        direction = SwipeDirection.RIGHT if self._dir_sign > 0 else SwipeDirection.LEFT
        self.trigger_count += 1
        self._enter_latch(timestamp_s)
        return SwipeResult(
            direction=direction,
            triggered=True,
            travel_fraction=signed_travel,
            elapsed_s=elapsed_s,
            state="latched_settling",
            reason="swipe_triggered",
        )
