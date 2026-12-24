"""Pure calibration-range-to-practice-window cursor mapping (Phase 6 Part 6.3).

Maps unmirrored normalized fingertip coordinates through a calibrated
``ReachRange`` into a clamped Qt logical ``PracticeRect``:
    u = clamp((x - x_min) / (x_max - x_min), 0, 1)
    v = clamp((y - y_min) / (y_max - y_min), 0, 1)
    pixel_x = left + round(display_u * (width - 1))
    pixel_y = top  + round(v * (height - 1))

Never imports or calls any OS input injection adapter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from aeris.control.calibration import ReachRange


@dataclass(frozen=True)
class PracticeRect:
    """Destination rectangle in Qt logical pixels (Phase 6 practice window only)."""

    left: int = 0
    top: int = 0
    width: int = 1
    height: int = 1


@dataclass(frozen=True)
class MappedCursorPoint:
    """Clamped destination pixel and mapping diagnostics."""

    u: float
    v: float
    pixel_x: int
    pixel_y: int
    clamped_x: bool
    clamped_y: bool
    mirrored: bool


def clamp01(value: float) -> tuple[float, bool]:
    """Clamp a finite value to ``[0.0, 1.0]`` and report whether clamping occurred."""
    if value < 0.0:
        return 0.0, True
    if value > 1.0:
        return 1.0, True
    return value, False


def map_reach_to_practice(
    raw_x: float | None,
    raw_y: float | None,
    reach: ReachRange | None,
    rect: PracticeRect,
    *,
    mirrored: bool = True,
    is_stale: bool = False,
) -> MappedCursorPoint | None:
    """Map an unmirrored normalized fingertip point to a valid practice pixel.

    Returns ``None`` when the observation is missing or stale. Raises
    ``ValueError`` for invalid/degenerate reach ranges or destination rects.
    """
    if is_stale or raw_x is None or raw_y is None or reach is None:
        return None

    if not (math.isfinite(raw_x) and math.isfinite(raw_y)):
        return None

    if rect.width <= 0 or rect.height <= 0:
        raise ValueError(f"PracticeRect dimensions must be positive, got {rect.width}x{rect.height}.")

    span_x = reach.max_x - reach.min_x
    span_y = reach.max_y - reach.min_y
    if not (math.isfinite(span_x) and math.isfinite(span_y)) or span_x <= 0.0 or span_y <= 0.0:
        raise ValueError("ReachRange must have strictly positive finite spans.")

    u_raw = (float(raw_x) - reach.min_x) / span_x
    v_raw = (float(raw_y) - reach.min_y) / span_y
    u, clamped_x = clamp01(u_raw)
    v, clamped_y = clamp01(v_raw)

    # Apply horizontal mirroring strictly once at display destination mapping.
    display_u = (1.0 - u) if mirrored else u
    last_x = max(0, rect.width - 1)
    last_y = max(0, rect.height - 1)
    px = rect.left + int(round(display_u * last_x))
    py = rect.top + int(round(v * last_y))

    return MappedCursorPoint(
        u=u,
        v=v,
        pixel_x=px,
        pixel_y=py,
        clamped_x=clamped_x,
        clamped_y=clamped_y,
        mirrored=bool(mirrored),
    )
