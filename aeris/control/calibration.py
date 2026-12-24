"""5-point comfortable-range calibration model (Phase 6 Part 6.2).

Pure Python / standard-library module (no Qt, OpenCV, or OS input imports).
Uses component-wise medians so single outlier samples do not distort a corner.
Always preserves the previous valid calibration on failure or cancellation.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

CALIBRATION_POINTS: tuple[str, ...] = (
    "top_left",
    "top_right",
    "bottom_left",
    "bottom_right",
    "center",
)

MIN_SAMPLES_PER_POINT = 3
MIN_RANGE_WIDTH = 0.08
MIN_RANGE_HEIGHT = 0.08


@dataclass(frozen=True)
class ReachRange:
    """Validated comfortable reach bounds in unmirrored normalized space."""

    min_x: float
    max_x: float
    min_y: float
    max_y: float
    center_x: float
    center_y: float


@dataclass(frozen=True)
class CalibrationOutcome:
    """Immutable outcome of a calibration session (preserves prior valid range on fail)."""

    accepted: bool
    reach_range: ReachRange | None
    reason: str


def robust_point_center(
    samples: Sequence[tuple[float, float]],
    min_samples: int = MIN_SAMPLES_PER_POINT,
) -> tuple[float, float] | None:
    """Compute median (x, y) across finite samples; returns None if invalid/too few."""
    xs: list[float] = []
    ys: list[float] = []
    for x, y in samples:
        if not (isinstance(x, (int, float)) and isinstance(y, (int, float))):
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        xs.append(float(x))
        ys.append(float(y))
    if len(xs) < min_samples:
        return None
    return float(statistics.median(xs)), float(statistics.median(ys))


class ReachCalibrationSession:
    """Stateful 5-point wizard model preserving previous valid calibration on cancel/fail."""

    def __init__(
        self,
        previous_valid: ReachRange | None = None,
        min_samples: int = MIN_SAMPLES_PER_POINT,
        min_width: float = MIN_RANGE_WIDTH,
        min_height: float = MIN_RANGE_HEIGHT,
    ) -> None:
        self.previous_valid = previous_valid
        self.min_samples = int(min_samples)
        self.min_width = float(min_width)
        self.min_height = float(min_height)
        self._step_index = 0
        self._centers: dict[str, tuple[float, float]] = {}

    @property
    def current_point(self) -> str:
        if self._step_index >= len(CALIBRATION_POINTS):
            return CALIBRATION_POINTS[-1]
        return CALIBRATION_POINTS[self._step_index]

    @property
    def step_index(self) -> int:
        return self._step_index

    @property
    def captured_points(self) -> dict[str, tuple[float, float]]:
        return dict(self._centers)

    def record_samples(
        self,
        samples: Sequence[tuple[float, float]],
        *,
        point_id: str | None = None,
        lock_held: bool = True,
        camera_shifted: bool = False,
    ) -> tuple[bool, str]:
        """Record explicitly confirmed samples for the current (or named) target."""
        if not lock_held:
            return False, "lock_lost"
        if camera_shifted:
            return False, "camera_shifted"

        target = self.current_point if point_id is None else point_id
        if target not in CALIBRATION_POINTS:
            return False, "invalid_point"

        for x, y in samples:
            if not (isinstance(x, (int, float)) and isinstance(y, (int, float))) or not (
                math.isfinite(x) and math.isfinite(y)
            ):
                return False, "non_finite_sample"

        center = robust_point_center(samples, min_samples=self.min_samples)
        if center is None:
            return False, "insufficient_samples"

        self._centers[target] = center
        if point_id is None and self._step_index < len(CALIBRATION_POINTS) - 1:
            self._step_index += 1
        return True, "ok"

    def retry_current(self) -> None:
        self._centers.pop(self.current_point, None)

    def step_back(self) -> str:
        if self._step_index > 0:
            self._step_index -= 1
        return self.current_point

    def cancel(self) -> CalibrationOutcome:
        return CalibrationOutcome(
            accepted=False,
            reach_range=self.previous_valid,
            reason="cancelled",
        )

    def finalize(self) -> CalibrationOutcome:
        """Validate all 5 points and return ReachRange (or preserve prior valid on fail)."""
        if any(pt not in self._centers for pt in CALIBRATION_POINTS):
            return CalibrationOutcome(False, self.previous_valid, "insufficient_samples")

        tl_x, tl_y = self._centers["top_left"]
        tr_x, tr_y = self._centers["top_right"]
        bl_x, bl_y = self._centers["bottom_left"]
        br_x, br_y = self._centers["bottom_right"]
        cx, cy = self._centers["center"]

        left_x = (tl_x + bl_x) / 2.0
        right_x = (tr_x + br_x) / 2.0
        top_y = (tl_y + tr_y) / 2.0
        bottom_y = (bl_y + br_y) / 2.0

        if right_x < left_x or bottom_y < top_y:
            return CalibrationOutcome(False, self.previous_valid, "inverted_range")

        if (right_x - left_x) < self.min_width or (bottom_y - top_y) < self.min_height:
            return CalibrationOutcome(False, self.previous_valid, "narrow_range")

        return CalibrationOutcome(
            accepted=True,
            reach_range=ReachRange(
                min_x=left_x,
                max_x=right_x,
                min_y=top_y,
                max_y=bottom_y,
                center_x=cx,
                center_y=cy,
            ),
            reason="ok",
        )


# ---------------------------------------------------------------------------
# Pinch threshold calibration (Phase 6 Part 6.5)
# ---------------------------------------------------------------------------

DEFAULT_PINCH_CLOSE_THRESHOLD = 0.22
DEFAULT_PINCH_RELEASE_THRESHOLD = 0.35
MIN_PINCH_SAMPLES_PER_CLASS = 5
MIN_PINCH_SEPARATION = 0.05
THUMB_TIP_INDEX = 4
INDEX_TIP_INDEX = 8
INDEX_MCP_INDEX = 5
PINKY_MCP_INDEX = 17
DEFAULT_MIN_PINCH_PALM_WIDTH_PX = 18.0


@dataclass(frozen=True)
class PinchThresholds:
    """Validated non-overlapping hysteresis thresholds (close < release)."""

    close_threshold: float
    release_threshold: float
    open_median: float
    closed_median: float
    sample_count_open: int
    sample_count_closed: int


@dataclass(frozen=True)
class PinchCalibrationOutcome:
    """Immutable outcome of pinch threshold calibration."""

    accepted: bool
    thresholds: PinchThresholds | None
    reason: str


def validate_pinch_thresholds(close_threshold: float, release_threshold: float) -> None:
    """Raise ValueError unless both values are finite, positive, and close < release."""
    if (
        isinstance(close_threshold, bool)
        or isinstance(release_threshold, bool)
        or not isinstance(close_threshold, (int, float))
        or not isinstance(release_threshold, (int, float))
        or not math.isfinite(close_threshold)
        or not math.isfinite(release_threshold)
    ):
        raise ValueError("Pinch thresholds must be finite numbers.")
    if close_threshold <= 0.0 or release_threshold <= 0.0:
        raise ValueError("Pinch thresholds must be positive.")
    if close_threshold >= release_threshold:
        raise ValueError(
            f"close_threshold ({close_threshold}) must be strictly less than "
            f"release_threshold ({release_threshold})."
        )


def compute_pinch_ratio(
    hand: object | None,
    frame_width: float,
    frame_height: float,
    min_palm_width_px: float = DEFAULT_MIN_PINCH_PALM_WIDTH_PX,
) -> tuple[float | None, str]:
    """Compute Euclidean thumb(4)-to-index(8) distance divided by palm width(5-17)."""
    landmarks = getattr(hand, "landmarks", None)
    if hand is None or landmarks is None or len(landmarks) != 21:
        return None, "missing_hand"
    if not (math.isfinite(frame_width) and math.isfinite(frame_height)) or frame_width <= 0 or frame_height <= 0:
        return None, "invalid_frame_dimensions"

    coords = []
    for idx in (THUMB_TIP_INDEX, INDEX_TIP_INDEX, INDEX_MCP_INDEX, PINKY_MCP_INDEX):
        lm = landmarks[idx]
        if not (math.isfinite(lm.x) and math.isfinite(lm.y)):
            return None, "non_finite_sample"
        coords.append((lm.x * frame_width, lm.y * frame_height))

    (tx, ty), (ix, iy), (imx, imy), (pmx, pmy) = coords
    palm_w = math.hypot(imx - pmx, imy - pmy)
    if not math.isfinite(palm_w) or palm_w <= 0.0 or palm_w < min_palm_width_px:
        return None, "palm_width_too_small"

    pinch_d = math.hypot(tx - ix, ty - iy)
    return pinch_d / palm_w, "ok"


def _quantile(sorted_vals: list[float], q: float) -> float:
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def derive_pinch_thresholds(
    open_ratios: Sequence[float],
    closed_ratios: Sequence[float],
    *,
    min_samples: int = MIN_PINCH_SAMPLES_PER_CLASS,
    min_separation: float = MIN_PINCH_SEPARATION,
) -> PinchCalibrationOutcome:
    """Derive non-overlapping close/release thresholds from open & closed samples."""
    clean_open: list[float] = []
    for r in open_ratios:
        if not isinstance(r, (int, float)) or isinstance(r, bool) or not math.isfinite(r) or r <= 0.0:
            return PinchCalibrationOutcome(False, None, "non_finite_sample")
        clean_open.append(float(r))

    clean_closed: list[float] = []
    for r in closed_ratios:
        if not isinstance(r, (int, float)) or isinstance(r, bool) or not math.isfinite(r) or r < 0.0:
            return PinchCalibrationOutcome(False, None, "non_finite_sample")
        clean_closed.append(float(r))

    if len(clean_open) < min_samples or len(clean_closed) < min_samples:
        return PinchCalibrationOutcome(False, None, "insufficient_samples")

    s_open = sorted(clean_open)
    s_closed = sorted(clean_closed)
    open_low = _quantile(s_open, 0.20)
    closed_high = _quantile(s_closed, 0.80)

    gap = open_low - closed_high
    if gap < min_separation:
        return PinchCalibrationOutcome(False, None, "overlapping_samples")

    close_th = round(closed_high + 0.30 * gap, 4)
    release_th = round(closed_high + 0.70 * gap, 4)
    validate_pinch_thresholds(close_th, release_th)

    return PinchCalibrationOutcome(
        accepted=True,
        thresholds=PinchThresholds(
            close_threshold=close_th,
            release_threshold=release_th,
            open_median=round(float(statistics.median(s_open)), 4),
            closed_median=round(float(statistics.median(s_closed)), 4),
            sample_count_open=len(s_open),
            sample_count_closed=len(s_closed),
        ),
        reason="ok",
    )


class PinchCalibrationSession:
    """Collects open/closed pinch samples and preserves prior valid values on cancel."""

    def __init__(
        self,
        previous_valid: PinchThresholds | None = None,
        min_samples: int = MIN_PINCH_SAMPLES_PER_CLASS,
        min_separation: float = MIN_PINCH_SEPARATION,
    ) -> None:
        self.previous_valid = previous_valid
        self.min_samples = int(min_samples)
        self.min_separation = float(min_separation)
        self.open_samples: list[float] = []
        self.closed_samples: list[float] = []

    def add_open_sample(self, ratio: float, *, lock_held: bool = True) -> tuple[bool, str]:
        if not lock_held:
            return False, "lock_lost"
        if not isinstance(ratio, (int, float)) or isinstance(ratio, bool) or not math.isfinite(ratio) or ratio <= 0.0:
            return False, "non_finite_sample"
        self.open_samples.append(float(ratio))
        return True, "ok"

    def add_closed_sample(self, ratio: float, *, lock_held: bool = True) -> tuple[bool, str]:
        if not lock_held:
            return False, "lock_lost"
        if not isinstance(ratio, (int, float)) or isinstance(ratio, bool) or not math.isfinite(ratio) or ratio < 0.0:
            return False, "non_finite_sample"
        self.closed_samples.append(float(ratio))
        return True, "ok"

    def cancel(self) -> PinchCalibrationOutcome:
        return PinchCalibrationOutcome(False, self.previous_valid, "cancelled")

    def finalize(self) -> PinchCalibrationOutcome:
        outcome = derive_pinch_thresholds(
            self.open_samples,
            self.closed_samples,
            min_samples=self.min_samples,
            min_separation=self.min_separation,
        )
        if not outcome.accepted:
            return PinchCalibrationOutcome(False, self.previous_valid, outcome.reason)
        return outcome
