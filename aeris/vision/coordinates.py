"""Centralised coordinate transforms between analysis, normalized, and display spaces.

Pixel-edge convention:
- Normalized landmark coordinates ``(x, y)`` span ``[0.0, 1.0]`` from the
  left/top edge to the right/bottom edge of the **unmirrored** source frame.
- Analysis pixel coordinates span ``[0.0, frame_width] x [0.0, frame_height]``.
- Horizontal mirroring is applied **only** in the display transform (never to
  ArUco detections, landmark observations, or source-space distance checks).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

ROUND_TRIP_TOLERANCE_PX = 1e-6


@dataclass(frozen=True)
class NormalizedPoint:
    """Point in unmirrored normalized frame space (0..1)."""

    x: float
    y: float


@dataclass(frozen=True)
class AnalysisPixel:
    """Point in unmirrored source-image pixel space."""

    x: float
    y: float


@dataclass(frozen=True)
class DisplayPoint:
    """Point in display widget logical pixel coordinates."""

    x: float
    y: float


@dataclass(frozen=True)
class ContentRect:
    """Aspect-fitted content rectangle and offsets inside a viewport."""

    offset_x: float
    offset_y: float
    width: float
    height: float
    viewport_width: float
    viewport_height: float
    scale: float


def _require_positive_finite(name: str, value: float) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}.")
    return float(value)


def _require_finite(name: str, value: float) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return float(value)


def compute_content_rect(
    frame_width: float,
    frame_height: float,
    viewport_width: float,
    viewport_height: float,
) -> ContentRect:
    """Compute an exact aspect-fit content rectangle and letterbox offsets."""
    fw = _require_positive_finite("frame_width", frame_width)
    fh = _require_positive_finite("frame_height", frame_height)
    vw = _require_positive_finite("viewport_width", viewport_width)
    vh = _require_positive_finite("viewport_height", viewport_height)

    scale = min(vw / fw, vh / fh)
    content_w = fw * scale
    content_h = fh * scale
    offset_x = (vw - content_w) / 2.0
    offset_y = (vh - content_h) / 2.0
    return ContentRect(
        offset_x=offset_x,
        offset_y=offset_y,
        width=content_w,
        height=content_h,
        viewport_width=vw,
        viewport_height=vh,
        scale=scale,
    )


def pixel_distance(a: AnalysisPixel, b: AnalysisPixel) -> float:
    """Euclidean distance strictly in unmirrored source analysis pixel space."""
    return math.hypot(a.x - b.x, a.y - b.y)


def normalized_to_analysis_pixel(
    norm_x: float,
    norm_y: float,
    frame_width: float,
    frame_height: float,
) -> AnalysisPixel:
    """Convert unmirrored normalized coordinates (0..1) to source pixels."""
    fw = _require_positive_finite("frame_width", frame_width)
    fh = _require_positive_finite("frame_height", frame_height)
    nx = _require_finite("norm_x", norm_x)
    ny = _require_finite("norm_y", norm_y)
    return AnalysisPixel(x=nx * fw, y=ny * fh)


@dataclass(frozen=True)
class CoordinateTransform:
    """Bijective transform between normalized, analysis-pixel, and display spaces."""

    frame_width: float
    frame_height: float
    content_rect: ContentRect
    mirrored: bool = False

    @classmethod
    def from_dimensions(
        cls,
        frame_width: float,
        frame_height: float,
        viewport_width: float,
        viewport_height: float,
        mirrored: bool = False,
    ) -> CoordinateTransform:
        fw = _require_positive_finite("frame_width", frame_width)
        fh = _require_positive_finite("frame_height", frame_height)
        rect = compute_content_rect(fw, fh, viewport_width, viewport_height)
        return cls(
            frame_width=fw,
            frame_height=fh,
            content_rect=rect,
            mirrored=bool(mirrored),
        )

    def normalized_to_analysis(self, point: NormalizedPoint) -> AnalysisPixel:
        nx = _require_finite("point.x", point.x)
        ny = _require_finite("point.y", point.y)
        return AnalysisPixel(x=nx * self.frame_width, y=ny * self.frame_height)

    def analysis_to_normalized(self, point: AnalysisPixel) -> NormalizedPoint:
        px = _require_finite("point.x", point.x)
        py = _require_finite("point.y", point.y)
        return NormalizedPoint(x=px / self.frame_width, y=py / self.frame_height)

    def analysis_to_display(self, point: AnalysisPixel) -> DisplayPoint:
        px = _require_finite("point.x", point.x)
        py = _require_finite("point.y", point.y)
        display_px = (self.frame_width - px) if self.mirrored else px
        dx = self.content_rect.offset_x + display_px * self.content_rect.scale
        dy = self.content_rect.offset_y + py * self.content_rect.scale
        return DisplayPoint(x=dx, y=dy)

    def display_to_analysis(self, point: DisplayPoint) -> AnalysisPixel:
        dx = _require_finite("point.x", point.x)
        dy = _require_finite("point.y", point.y)
        display_px = (dx - self.content_rect.offset_x) / self.content_rect.scale
        py = (dy - self.content_rect.offset_y) / self.content_rect.scale
        px = (self.frame_width - display_px) if self.mirrored else display_px
        return AnalysisPixel(x=px, y=py)

    def normalized_to_display(self, point: NormalizedPoint) -> DisplayPoint:
        return self.analysis_to_display(self.normalized_to_analysis(point))

    def display_to_normalized(self, point: DisplayPoint) -> NormalizedPoint:
        return self.analysis_to_normalized(self.display_to_analysis(point))
