"""Two-hand 3D zoom controller using unique ID 07 and ID 23 wrists (Part 13.4).

Design rules:
- Pure standard-library module (zero Qt, OpenCV, or OS-input imports).
- Requires unambiguous association of BOTH ``ID 07`` and ``ID 23`` to two
  distinct valid wrists on the **same current frame**.
- Rejects unmarked second hand, duplicate markers, same wrist for both tags,
  ID swaps, stale/reordered frames, and zero/tiny starting baselines.
- Computes ``current_distance / start_distance`` multiplier relative to the
  object's starting zoom, clamped strictly to ``[min_zoom, max_zoom]``.
- Two-handed mode owns gesture routing; one-hand position history can never
  substitute for a missing second hand.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from aeris.control.hand_lock import (
    DEFAULT_MAX_WRIST_SCORE,
    DEFAULT_MIN_PALM_WIDTH_PX,
    DEFAULT_MIN_SCORE_MARGIN,
    select_two_control_hands,
)
from aeris.control.session import SessionMode, SessionState
from aeris.control.viewer_gestures import INITIAL_ZOOM, MAX_ZOOM, MIN_ZOOM
from aeris.vision.coordinates import AnalysisPixel, pixel_distance
from aeris.vision.types import HandObservation, MarkerObservation

DEFAULT_MIN_BASELINE_PX = 20.0
DEFAULT_ZOOM_SMOOTHING_ALPHA = 1.0  # 1.0 = exact unsmoothed ratio; <1.0 adds EMA smoothing
DEFAULT_SWAP_MIN_MOVE_PX = 25.0


@dataclass(frozen=True)
class TwoHandZoomResult:
    """Immutable per-frame outcome for two-hand 3D zoom."""

    active: bool
    emitted: bool
    distance_px: float | None
    baseline_distance_px: float | None
    multiplier: float | None
    zoom: float
    command: dict[str, object] | None
    owns_routing: bool
    reason: str


def compute_zoom_multiplier(
    current_distance_px: float,
    start_distance_px: float,
    *,
    min_baseline_px: float = DEFAULT_MIN_BASELINE_PX,
) -> tuple[float | None, str]:
    """Return ``current_distance / start_distance`` rejecting zero/invalid baselines."""
    if not (math.isfinite(current_distance_px) and math.isfinite(start_distance_px)):
        return None, "non_finite_distance"
    if start_distance_px <= 0.0 or start_distance_px < min_baseline_px:
        return None, "baseline_too_small"
    if current_distance_px < 0.0:
        return None, "invalid_current_distance"
    return float(current_distance_px / start_distance_px), "ok"


class TwoHandZoomController:
    """Owns two-hand zoom routing strictly when ID 07 and ID 23 are valid."""

    def __init__(
        self,
        *,
        initial_zoom: float = INITIAL_ZOOM,
        min_zoom: float = MIN_ZOOM,
        max_zoom: float = MAX_ZOOM,
        min_baseline_px: float = DEFAULT_MIN_BASELINE_PX,
        smoothing_alpha: float = DEFAULT_ZOOM_SMOOTHING_ALPHA,
    ) -> None:
        if min_zoom <= 0.0 or max_zoom <= min_zoom:
            raise ValueError("Invalid zoom bounds.")
        if min_baseline_px <= 0.0 or not math.isfinite(min_baseline_px):
            raise ValueError("min_baseline_px must be finite and > 0.")
        if not (0.0 < smoothing_alpha <= 1.0) or not math.isfinite(smoothing_alpha):
            raise ValueError("smoothing_alpha must be in (0, 1].")

        self.min_zoom = float(min_zoom)
        self.max_zoom = float(max_zoom)
        self.min_baseline_px = float(min_baseline_px)
        self.smoothing_alpha = float(smoothing_alpha)
        self.zoom = max(self.min_zoom, min(self.max_zoom, float(initial_zoom)))

        self._active = False
        self._awaiting_rearm = False
        self._baseline_distance_px: float | None = None
        self._baseline_zoom: float = self.zoom
        self._prev_w07: AnalysisPixel | None = None
        self._prev_w23: AnalysisPixel | None = None
        self._active_epoch: int | None = None
        self._last_sequence: int | None = None
        self._last_timestamp_s: float | None = None

    @property
    def awaiting_rearm(self) -> bool:
        return self._awaiting_rearm

    def _clear(self, *, require_rearm: bool = False) -> None:
        was_active = self._active
        self._active = False
        self._baseline_distance_px = None
        self._prev_w07 = None
        self._prev_w23 = None
        if require_rearm and was_active:
            self._awaiting_rearm = True

    def rearm(self) -> None:
        """Explicitly allow a fresh baseline on the next valid two-hand frame."""
        self._awaiting_rearm = False
        self._active = False
        self._baseline_distance_px = None
        self._prev_w07 = None
        self._prev_w23 = None

    def set_zoom(self, value: float) -> float:
        """Sync zoom from one-hand slider / Reset without reviving old baseline."""
        clamped = max(self.min_zoom, min(self.max_zoom, float(value))) if math.isfinite(value) else self.zoom
        self.zoom = clamped
        self._active = False
        self._baseline_distance_px = None
        self._baseline_zoom = clamped
        self._prev_w07 = None
        self._prev_w23 = None
        return self.zoom

    def deactivate(self) -> None:
        self._clear(require_rearm=False)
        self._awaiting_rearm = False

    def step(
        self,
        hands: Sequence[HandObservation],
        markers: Sequence[MarkerObservation],
        frame_width: float,
        frame_height: float,
        *,
        two_hand_mode_enabled: bool,
        zoom_active: bool,
        epoch: int,
        sequence: int,
        timestamp_s: float,
        session_state: SessionState,
        mode: SessionMode,
        min_palm_width_px: float = DEFAULT_MIN_PALM_WIDTH_PX,
        max_wrist_score: float = DEFAULT_MAX_WRIST_SCORE,
        min_margin: float = DEFAULT_MIN_SCORE_MARGIN,
    ) -> TwoHandZoomResult:
        """Process one unmirrored frame for two-hand zoom."""
        owns = bool(two_hand_mode_enabled)
        if not two_hand_mode_enabled:
            self._clear(require_rearm=False)
            self._awaiting_rearm = False
            return TwoHandZoomResult(False, False, None, None, None, self.zoom, None, False, "two_hand_mode_off")

        if self._active_epoch is None:
            self._active_epoch = epoch
        elif epoch != self._active_epoch:
            self._active_epoch = epoch
            self._last_sequence = None
            self._last_timestamp_s = None
            self._clear(require_rearm=True)
            return TwoHandZoomResult(False, False, None, None, None, self.zoom, None, True, "epoch_changed")

        if session_state is not SessionState.ACTIVE or mode is not SessionMode.VIEWER_3D:
            self._clear(require_rearm=True)
            return TwoHandZoomResult(False, False, None, None, None, self.zoom, None, True, "inactive_or_wrong_mode")

        if not math.isfinite(timestamp_s):
            self._clear(require_rearm=True)
            return TwoHandZoomResult(False, False, None, None, None, self.zoom, None, True, "invalid_timestamp")

        if (self._last_sequence is not None and sequence <= self._last_sequence) or (
            self._last_timestamp_s is not None and timestamp_s < self._last_timestamp_s
        ):
            return TwoHandZoomResult(False, False, None, self._baseline_distance_px, None, self.zoom, None, True, "stale_or_reordered_frame")

        self._last_sequence = sequence
        self._last_timestamp_s = timestamp_s

        if not zoom_active:
            self._clear(require_rearm=False)
            self._awaiting_rearm = False
            return TwoHandZoomResult(False, False, None, None, None, self.zoom, None, True, "zoom_released")

        assoc = select_two_control_hands(
            hands,
            markers,
            frame_width,
            frame_height,
            min_palm_width_px=min_palm_width_px,
            max_wrist_score=max_wrist_score,
            min_margin=min_margin,
        )
        if not assoc.accepted or assoc.wrist_07_px is None or assoc.wrist_23_px is None or assoc.distance_px is None:
            self._clear(require_rearm=True)
            return TwoHandZoomResult(False, False, None, None, None, self.zoom, None, owns, assoc.reason)

        if self._awaiting_rearm:
            return TwoHandZoomResult(
                False,
                False,
                assoc.distance_px,
                None,
                None,
                self.zoom,
                None,
                True,
                "frozen_awaiting_rearm",
            )

        w07 = assoc.wrist_07_px
        w23 = assoc.wrist_23_px
        cur_dist = assoc.distance_px

        # Detect sudden ID swap between the two tracked wrists.
        if self._active and self._prev_w07 is not None and self._prev_w23 is not None:
            stay_cost = pixel_distance(w07, self._prev_w07) + pixel_distance(w23, self._prev_w23)
            swap_cost = pixel_distance(w07, self._prev_w23) + pixel_distance(w23, self._prev_w07)
            moved_07 = pixel_distance(w07, self._prev_w07)
            moved_23 = pixel_distance(w23, self._prev_w23)
            if (
                moved_07 > DEFAULT_SWAP_MIN_MOVE_PX
                and moved_23 > DEFAULT_SWAP_MIN_MOVE_PX
                and swap_cost + 1e-6 < stay_cost * 0.5
            ):
                self._clear(require_rearm=True)
                return TwoHandZoomResult(False, False, cur_dist, None, None, self.zoom, None, True, "marker_id_swap_detected")

        # Capture baseline distance & starting zoom on deliberate zoom activation.
        if not self._active:
            if cur_dist <= 0.0 or cur_dist < self.min_baseline_px:
                self._clear()
                return TwoHandZoomResult(False, False, cur_dist, None, None, self.zoom, None, True, "baseline_too_small")
            self._active = True
            self._baseline_distance_px = cur_dist
            self._baseline_zoom = self.zoom
            self._prev_w07 = w07
            self._prev_w23 = w23
            return TwoHandZoomResult(True, False, cur_dist, cur_dist, 1.0, self.zoom, None, True, "baseline_captured")

        assert self._baseline_distance_px is not None
        mult, mult_reason = compute_zoom_multiplier(
            cur_dist,
            self._baseline_distance_px,
            min_baseline_px=self.min_baseline_px,
        )
        if mult is None:
            self._clear()
            return TwoHandZoomResult(False, False, cur_dist, None, None, self.zoom, None, True, mult_reason)

        target_zoom = max(self.min_zoom, min(self.max_zoom, self._baseline_zoom * mult))
        self.zoom = self.zoom + self.smoothing_alpha * (target_zoom - self.zoom)
        self.zoom = max(self.min_zoom, min(self.max_zoom, self.zoom))
        self._prev_w07 = w07
        self._prev_w23 = w23

        cmd: dict[str, object] = {
            "action": "transform",
            "tool": "zoom",
            "dx": 0.0,
            "dy": 0.0,
            "scale_delta": target_zoom - self._baseline_zoom,
        }
        return TwoHandZoomResult(
            True,
            True,
            cur_dist,
            self._baseline_distance_px,
            mult,
            self.zoom,
            cmd,
            True,
            "zoom_updated",
        )
