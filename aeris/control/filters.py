"""Pure signal filters and hysteresis helpers for AERIS Phase 8.

Standard-library only (no Qt, OpenCV, MediaPipe, or OS input imports).
Numeric defaults are starting trial values to tune per profile on real video.
"""

from __future__ import annotations

import math

from aeris.control.calibration import (
    DEFAULT_PINCH_CLOSE_THRESHOLD,
    DEFAULT_PINCH_RELEASE_THRESHOLD,
    validate_pinch_thresholds,
)

DEFAULT_SMOOTHING_ALPHA = 0.35  # output = 0.65 * prev + 0.35 * target
MIN_SMOOTHING_ALPHA = 0.05
MAX_SMOOTHING_ALPHA = 1.00
DEFAULT_DEAD_ZONE_RADIUS = 0.0


def clamp_alpha(alpha: float) -> float:
    """Clamp smoothing alpha strictly into ``[MIN_SMOOTHING_ALPHA, MAX_SMOOTHING_ALPHA]``."""
    if isinstance(alpha, bool) or not math.isfinite(alpha):
        raise ValueError("alpha must be a finite float.")
    return max(MIN_SMOOTHING_ALPHA, min(MAX_SMOOTHING_ALPHA, float(alpha)))


def smooth_axis(
    previous: float,
    target: float,
    alpha: float = DEFAULT_SMOOTHING_ALPHA,
) -> float:
    """Apply one scalar EMA step: ``(1 - alpha) * previous + alpha * target``."""
    if isinstance(alpha, bool) or not math.isfinite(alpha) or not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be finite and in (0.0, 1.0].")
    if not (math.isfinite(previous) and math.isfinite(target)):
        raise ValueError("previous and target must be finite.")
    a = float(alpha)
    return (1.0 - a) * float(previous) + a * float(target)


class ExponentialFilter:
    """2D exponential moving average filter with clean reset on loss/epoch change."""

    def __init__(self, alpha: float = DEFAULT_SMOOTHING_ALPHA) -> None:
        if isinstance(alpha, bool) or not math.isfinite(alpha) or not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must be finite and in (0.0, 1.0].")
        self.alpha = float(alpha)
        self._value: tuple[float, float] | None = None
        self._last_timestamp_s: float | None = None

    @property
    def value(self) -> tuple[float, float] | None:
        return self._value

    @property
    def last_timestamp_s(self) -> float | None:
        return self._last_timestamp_s

    def reset(self) -> None:
        self._value = None
        self._last_timestamp_s = None

    def update(
        self,
        x: float,
        y: float,
        *,
        timestamp_s: float | None = None,
    ) -> tuple[float, float] | None:
        if not (math.isfinite(x) and math.isfinite(y)):
            return self._value
        if timestamp_s is not None and not (isinstance(timestamp_s, bool) or not math.isfinite(timestamp_s)):
            self._last_timestamp_s = float(timestamp_s)
        if self._value is None:
            self._value = (float(x), float(y))
        else:
            px, py = self._value
            self._value = (
                smooth_axis(px, float(x), self.alpha),
                smooth_axis(py, float(y), self.alpha),
            )
        return self._value


class DeadZoneFilter:
    """2D radial dead-zone filter suppressing micro-jitter inside ``radius``."""

    def __init__(self, radius: float = DEFAULT_DEAD_ZONE_RADIUS) -> None:
        if isinstance(radius, bool) or not math.isfinite(radius) or radius < 0.0:
            raise ValueError("radius must be finite and non-negative.")
        self.radius = float(radius)
        self._anchor: tuple[float, float] | None = None

    @property
    def value(self) -> tuple[float, float] | None:
        return self._anchor

    def reset(self) -> None:
        self._anchor = None

    def update(self, x: float, y: float) -> tuple[float, float] | None:
        if not (math.isfinite(x) and math.isfinite(y)):
            return self._anchor
        if self._anchor is None:
            self._anchor = (float(x), float(y))
            return self._anchor
        ax, ay = self._anchor
        if math.hypot(float(x) - ax, float(y) - ay) >= self.radius:
            self._anchor = (float(x), float(y))
        return self._anchor


class PointerFilter:
    """Combined exponential smoothing + optional dead-zone with full reset.

    Stores strictly the latest sample (never queues intermediate pointer moves)
    and keeps smoothing (``smoothed_value``) distinct from optional dead-zone
    output (``value``).
    """

    def __init__(
        self,
        *,
        alpha: float = DEFAULT_SMOOTHING_ALPHA,
        dead_zone_radius: float = DEFAULT_DEAD_ZONE_RADIUS,
    ) -> None:
        self._ema = ExponentialFilter(alpha=alpha)
        self._dead_zone = DeadZoneFilter(radius=dead_zone_radius)
        self._profile_id: str | None = None
        self._resolution: tuple[int, int] | None = None

    @property
    def value(self) -> tuple[float, float] | None:
        return self._dead_zone.value

    @property
    def smoothed_value(self) -> tuple[float, float] | None:
        return self._ema.value

    @property
    def last_timestamp_s(self) -> float | None:
        return self._ema.last_timestamp_s

    def reset(self) -> None:
        self._ema.reset()
        self._dead_zone.reset()

    def sync_context(
        self,
        *,
        profile_id: str | None = None,
        resolution: tuple[int, int] | None = None,
        lock_valid: bool = True,
        resumed: bool = False,
    ) -> bool:
        """Reset filter on tracking loss, profile switch, resolution change, or resume."""
        changed = False
        if not lock_valid or resumed:
            changed = True
        if profile_id is not None and self._profile_id is not None and profile_id != self._profile_id:
            changed = True
        if resolution is not None and self._resolution is not None and resolution != self._resolution:
            changed = True
        if profile_id is not None:
            self._profile_id = profile_id
        if resolution is not None:
            self._resolution = resolution
        if changed:
            self.reset()
        return changed

    def update(
        self,
        x: float,
        y: float,
        *,
        timestamp_s: float | None = None,
    ) -> tuple[float, float] | None:
        smoothed = self._ema.update(x, y, timestamp_s=timestamp_s)
        if smoothed is None:
            return None
        return self._dead_zone.update(smoothed[0], smoothed[1])


class PinchHysteresis:
    """Schmitt-trigger pinch hysteresis using calibrated close/release ratios.

    - ``ratio <= close_threshold`` transitions to pinched (unless disarmed
      until an open reading is observed after resume/epoch reset).
    - ``ratio >= release_threshold`` transitions to open and clears any
      post-resume disarm guard.
    - Values strictly between ``close_threshold`` and ``release_threshold``
      preserve the previous state.
    """

    def __init__(
        self,
        close_threshold: float = DEFAULT_PINCH_CLOSE_THRESHOLD,
        release_threshold: float = DEFAULT_PINCH_RELEASE_THRESHOLD,
    ) -> None:
        validate_pinch_thresholds(close_threshold, release_threshold)
        self.close_threshold = float(close_threshold)
        self.release_threshold = float(release_threshold)
        self._is_pinched = False
        self._require_open_before_entry = False

    @property
    def is_pinched(self) -> bool:
        return self._is_pinched

    @property
    def awaiting_open_release(self) -> bool:
        return self._require_open_before_entry

    def set_thresholds(self, close_threshold: float, release_threshold: float) -> None:
        validate_pinch_thresholds(close_threshold, release_threshold)
        self.close_threshold = float(close_threshold)
        self.release_threshold = float(release_threshold)

    def reset(self, *, require_open_before_entry: bool = False) -> None:
        self._is_pinched = False
        self._require_open_before_entry = bool(require_open_before_entry)

    def update(self, ratio: float | None) -> tuple[bool, str]:
        """Advance hysteresis state and return ``(is_pinched, transition_tag)``.

        ``transition_tag`` is one of: ``"invalid"``, ``"awaiting_open"``,
        ``"armed_open"``, ``"enter"``, ``"exit"``, ``"hold_pinched"``,
        ``"hold_open"``.
        """
        if ratio is None or isinstance(ratio, bool) or not math.isfinite(ratio) or ratio < 0.0:
            return self._is_pinched, "invalid"

        r = float(ratio)
        if self._require_open_before_entry:
            if r >= self.release_threshold:
                self._require_open_before_entry = False
                self._is_pinched = False
                return False, "armed_open"
            return False, "awaiting_open"

        if not self._is_pinched:
            if r <= self.close_threshold:
                self._is_pinched = True
                return True, "enter"
            return False, "hold_open"

        # Currently pinched: stay pinched until ratio reaches release_threshold.
        if r >= self.release_threshold:
            self._is_pinched = False
            return False, "exit"
        return True, "hold_pinched"
