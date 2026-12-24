"""Local near-tip HSV sleeve colour sampling and scoring (Phase 4 Part 4.4).

Design rules:
- Lazy-imports cv2 so module import stays side-effect free.
- Samples ONLY a small clipped ROI around each valid fingertip (landmarks 8/4)
  on the original unmirrored BGR frame.
- Handles circular OpenCV hue wraparound (0..179) and rejects low-saturation /
  low-brightness pixels.
- Stores numeric HSV ranges and sample counts only — never raw photos/frames.
- Never uses full-frame colour blobs to select a hand.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from aeris.vision.types import LANDMARKS_PER_HAND, HandObservation

DEFAULT_ROI_RADIUS_PX = 10
MIN_SATURATION = 40
MIN_VALUE = 40
MIN_VALID_SAMPLES = 15
DEFAULT_HUE_MARGIN = 10.0
DEFAULT_SV_MARGIN = 25.0
DEFAULT_MIN_MATCH_SCORE = 0.35


@dataclass(frozen=True)
class HSVRange:
    """Numeric HSV acceptance range (OpenCV scale: H 0..179, S/V 0..255).

    When ``wraps_hue`` is True, ``h_low > h_high`` and matching hues satisfy
    ``(h >= h_low) | (h <= h_high)``. Stores numbers only — never raw frames.
    """

    h_low: float
    h_high: float
    s_low: float
    s_high: float
    v_low: float
    v_high: float
    sample_count: int
    wraps_hue: bool = False


@dataclass(frozen=True)
class SleeveProfile:
    """Calibrated numeric HSV profiles for index (8) and thumb (4) sleeves."""

    index_green: HSVRange | None = None
    thumb_blue: HSVRange | None = None
    enabled: bool = True


@dataclass(frozen=True)
class SleeveScore:
    """Local near-tip colour evidence score (supporting evidence only)."""

    index_score: float
    thumb_score: float
    index_confidence_ok: bool
    thumb_confidence_ok: bool
    reason: str = ""


def clip_roi(
    cx: float,
    cy: float,
    radius_px: int,
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    """Return clipped ``(x0, y0, x1, y1)`` ROI bounds around ``(cx, cy)``."""
    if width <= 0 or height <= 0 or radius_px <= 0:
        return None
    if not (math.isfinite(cx) and math.isfinite(cy)):
        return None
    x0 = max(0, int(math.floor(cx)) - radius_px)
    y0 = max(0, int(math.floor(cy)) - radius_px)
    x1 = min(width, int(math.floor(cx)) + radius_px + 1)
    y1 = min(height, int(math.floor(cy)) + radius_px + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _bgr_roi_to_hsv(roi_bgr: np.ndarray) -> np.ndarray:
    import cv2  # noqa: PLC0415

    return cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)


def extract_hsv_samples(
    bgr: np.ndarray,
    cx: float,
    cy: float,
    radius_px: int = DEFAULT_ROI_RADIUS_PX,
    min_s: int = MIN_SATURATION,
    min_v: int = MIN_VALUE,
) -> np.ndarray:
    """Extract valid (H, S, V) pixels from a small clipped ROI around ``(cx, cy)``."""
    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] < 3:
        return np.empty((0, 3), dtype=np.float32)

    height, width = int(bgr.shape[0]), int(bgr.shape[1])
    bounds = clip_roi(cx, cy, radius_px, width, height)
    if bounds is None:
        return np.empty((0, 3), dtype=np.float32)

    x0, y0, x1, y1 = bounds
    roi_bgr = bgr[y0:y1, x0:x1, :3]
    roi_hsv = _bgr_roi_to_hsv(roi_bgr).reshape(-1, 3).astype(np.float32)
    mask = (roi_hsv[:, 1] >= float(min_s)) & (roi_hsv[:, 2] >= float(min_v))
    return roi_hsv[mask]


def hue_in_range(h_values: np.ndarray, h_low: float, h_high: float) -> np.ndarray:
    """Return boolean mask handling circular wraparound on OpenCV hue [0, 180)."""
    if h_low <= h_high:
        return (h_values >= h_low) & (h_values <= h_high)
    return (h_values >= h_low) | (h_values <= h_high)


def estimate_hsv_range(
    samples: np.ndarray,
    hue_margin: float = DEFAULT_HUE_MARGIN,
    sv_margin: float = DEFAULT_SV_MARGIN,
    min_samples: int = MIN_VALID_SAMPLES,
) -> HSVRange | None:
    """Derive a robust HSVRange using circular hue quantiles + margins.

    Returns ``None`` if fewer than ``min_samples`` valid samples are present.
    """
    if not isinstance(samples, np.ndarray) or samples.ndim != 2 or samples.shape[1] != 3:
        return None
    count = int(samples.shape[0])
    if count < min_samples:
        return None

    h = samples[:, 0].astype(np.float64) % 180.0
    s = samples[:, 1].astype(np.float64)
    v = samples[:, 2].astype(np.float64)

    # Map hue [0, 180) to unit circle [0, 2pi) to compute circular mean safely.
    angles = h * (2.0 * math.pi / 180.0)
    mean_angle = math.atan2(float(np.mean(np.sin(angles))), float(np.mean(np.cos(angles))))
    mean_hue = (mean_angle * 180.0 / (2.0 * math.pi)) % 180.0

    # Signed shortest offset in [-90, 90) from circular mean hue.
    deltas = (h - mean_hue + 90.0) % 180.0 - 90.0
    d_low = float(np.quantile(deltas, 0.10)) - float(hue_margin)
    d_high = float(np.quantile(deltas, 0.90)) + float(hue_margin)

    # If the span covers the full circle, clamp to [0, 179].
    if (d_high - d_low) >= 179.0:
        h_low, h_high, wraps = 0.0, 179.0, False
    else:
        h_low = (mean_hue + d_low) % 180.0
        h_high = (mean_hue + d_high) % 180.0
        wraps = h_low > h_high

    s_low = max(float(MIN_SATURATION), float(np.quantile(s, 0.10)) - float(sv_margin))
    s_high = min(255.0, float(np.quantile(s, 0.90)) + float(sv_margin))
    v_low = max(float(MIN_VALUE), float(np.quantile(v, 0.10)) - float(sv_margin))
    v_high = min(255.0, float(np.quantile(v, 0.90)) + float(sv_margin))

    return HSVRange(
        h_low=round(h_low, 2),
        h_high=round(h_high, 2),
        s_low=round(s_low, 2),
        s_high=round(s_high, 2),
        v_low=round(v_low, 2),
        v_high=round(v_high, 2),
        sample_count=count,
        wraps_hue=wraps,
    )


def score_roi_match(
    bgr: np.ndarray,
    cx: float,
    cy: float,
    hsv_range: HSVRange | None,
    radius_px: int = DEFAULT_ROI_RADIUS_PX,
) -> float:
    """Return the fraction (0..1) of pixels inside the near-tip ROI matching ``hsv_range``."""
    if hsv_range is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] < 3:
        return 0.0
    height, width = int(bgr.shape[0]), int(bgr.shape[1])
    bounds = clip_roi(cx, cy, radius_px, width, height)
    if bounds is None:
        return 0.0

    x0, y0, x1, y1 = bounds
    roi_hsv = _bgr_roi_to_hsv(bgr[y0:y1, x0:x1, :3]).reshape(-1, 3).astype(np.float32)
    if roi_hsv.shape[0] == 0:
        return 0.0

    h_ok = hue_in_range(roi_hsv[:, 0], hsv_range.h_low, hsv_range.h_high)
    s_ok = (roi_hsv[:, 1] >= hsv_range.s_low) & (roi_hsv[:, 1] <= hsv_range.s_high)
    v_ok = (roi_hsv[:, 2] >= hsv_range.v_low) & (roi_hsv[:, 2] <= hsv_range.v_high)
    matches = h_ok & s_ok & v_ok
    return float(np.mean(matches))


def score_hand_sleeves(
    bgr: np.ndarray,
    hand: HandObservation | None,
    profile: SleeveProfile,
    radius_px: int = DEFAULT_ROI_RADIUS_PX,
    min_match_score: float = DEFAULT_MIN_MATCH_SCORE,
) -> SleeveScore:
    """Score local colour evidence at landmarks 8 (index) and 4 (thumb)."""
    if not profile.enabled:
        return SleeveScore(0.0, 0.0, False, False, reason="sleeve_checks_disabled")
    if hand is None or len(hand.landmarks) != LANDMARKS_PER_HAND:
        return SleeveScore(0.0, 0.0, False, False, reason="missing_hand_landmarks")
    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] < 3:
        return SleeveScore(0.0, 0.0, False, False, reason="invalid_frame")

    height, width = int(bgr.shape[0]), int(bgr.shape[1])
    idx_lm = hand.landmarks[8]
    thb_lm = hand.landmarks[4]

    idx_score = score_roi_match(
        bgr, idx_lm.x * width, idx_lm.y * height, profile.index_green, radius_px=radius_px
    )
    thb_score = score_roi_match(
        bgr, thb_lm.x * width, thb_lm.y * height, profile.thumb_blue, radius_px=radius_px
    )
    return SleeveScore(
        index_score=idx_score,
        thumb_score=thb_score,
        index_confidence_ok=idx_score >= min_match_score,
        thumb_confidence_ok=thb_score >= min_match_score,
        reason="ok" if (idx_score >= min_match_score and thb_score >= min_match_score) else "low_confidence",
    )


class SleeveColourSampler:
    """Accumulates numeric HSV samples only (never stores raw BGR frames)."""

    def __init__(self, radius_px: int = DEFAULT_ROI_RADIUS_PX) -> None:
        self._radius_px = radius_px
        self._index_samples: list[np.ndarray] = []
        self._thumb_samples: list[np.ndarray] = []

    def add_sample(
        self,
        bgr: np.ndarray,
        index_px: tuple[float, float] | None,
        thumb_px: tuple[float, float] | None,
    ) -> None:
        """Append valid numeric HSV pixels from near-tip ROIs only."""
        if index_px is not None:
            pts = extract_hsv_samples(bgr, index_px[0], index_px[1], radius_px=self._radius_px)
            if pts.shape[0] > 0:
                self._index_samples.append(pts)
        if thumb_px is not None:
            pts = extract_hsv_samples(bgr, thumb_px[0], thumb_px[1], radius_px=self._radius_px)
            if pts.shape[0] > 0:
                self._thumb_samples.append(pts)

    @property
    def index_sample_count(self) -> int:
        return sum(int(arr.shape[0]) for arr in self._index_samples)

    @property
    def thumb_sample_count(self) -> int:
        return sum(int(arr.shape[0]) for arr in self._thumb_samples)

    def build_profile(
        self,
        enabled: bool = True,
        min_samples: int = MIN_VALID_SAMPLES,
    ) -> SleeveProfile:
        idx_arr = (
            np.concatenate(self._index_samples, axis=0)
            if self._index_samples
            else np.empty((0, 3), dtype=np.float32)
        )
        thb_arr = (
            np.concatenate(self._thumb_samples, axis=0)
            if self._thumb_samples
            else np.empty((0, 3), dtype=np.float32)
        )
        return SleeveProfile(
            index_green=estimate_hsv_range(idx_arr, min_samples=min_samples),
            thumb_blue=estimate_hsv_range(thb_arr, min_samples=min_samples),
            enabled=enabled,
        )

    def reset(self) -> None:
        self._index_samples.clear()
        self._thumb_samples.clear()
