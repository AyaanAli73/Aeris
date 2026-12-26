"""Pointer dot and normalized Air Canvas stroke controller (Phase 10 Part 10.3).

Design rules:
- Pure standard-library module (no Qt, OpenCV, MediaPipe, or OS input imports).
- Strictly separates ``Point`` mode (moving dot only, zero strokes, zero clicks)
  from ``Draw`` mode (pinch starts stroke, movement appends spaced normalized
  points, release ends stroke).
- Stores normalized ``[0..1]`` canvas coordinates so resizing and slide
  navigation preserve exact annotation alignment without modifying original
  slides.
- On tracking loss, mode switch, epoch change, or Stop, ends the active stroke
  at the **last valid point** and requires an open hand before starting a new
  separate stroke (new tracking can never join an old stroke).
- Always blocks slide changes while in ``Point`` or ``Draw`` mode.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

DEFAULT_MIN_POINT_SPACING = 0.004  # normalized canvas units
DEFAULT_STROKE_COLOR = "#2DD4BF"
DEFAULT_STROKE_WIDTH_PX = 3.5


@dataclass(frozen=True)
class StrokePoint:
    """Normalized [0..1] canvas coordinate."""

    x: float
    y: float


@dataclass(frozen=True)
class Stroke:
    """Immutable annotation stroke bound to one slide ID (original slide untouched)."""

    stroke_id: str
    slide_id: str
    points: tuple[StrokePoint, ...]
    color: str = DEFAULT_STROKE_COLOR
    width_px: float = DEFAULT_STROKE_WIDTH_PX
    closed_reason: str = "released"


@dataclass(frozen=True)
class PointerPenResult:
    """Outcome of one frame routed to Point or Draw mode."""

    tool: str
    pointer_pos: tuple[float, float] | None
    active_stroke_id: str | None
    completed_stroke: Stroke | None
    point_appended: bool
    click_blocked: bool
    slide_change_blocked: bool
    reason: str


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class PointerPenController:
    """Manages isolated Point laser dot and Draw normalized stroke history."""

    def __init__(
        self,
        *,
        min_point_spacing: float = DEFAULT_MIN_POINT_SPACING,
        stroke_color: str = DEFAULT_STROKE_COLOR,
        stroke_width_px: float = DEFAULT_STROKE_WIDTH_PX,
    ) -> None:
        if min_point_spacing < 0.0 or not math.isfinite(min_point_spacing):
            raise ValueError("min_point_spacing must be finite and non-negative.")
        self.min_point_spacing = float(min_point_spacing)
        self.stroke_color = str(stroke_color)
        self.stroke_width_px = float(stroke_width_px)

        self._strokes_by_slide: dict[str, list[Stroke]] = {}
        self._active_epoch: int | None = None
        self._last_sequence: int | None = None
        self._pointer_pos: tuple[float, float] | None = None

        self._active_stroke_id: str | None = None
        self._active_slide_id: str | None = None
        self._active_points: list[StrokePoint] = []
        self._stroke_counter = 0
        self._require_open_before_new_stroke = False

    def strokes_for_slide(self, slide_id: str) -> tuple[Stroke, ...]:
        return tuple(self._strokes_by_slide.get(slide_id, ()))

    def active_stroke_points(self) -> tuple[StrokePoint, ...]:
        return tuple(self._active_points)

    def active_stroke_id(self) -> str | None:
        return self._active_stroke_id

    def pointer_dot(self) -> tuple[float, float] | None:
        return self._pointer_pos

    def clear_pointer(self) -> None:
        self._pointer_pos = None

    def finish_active_stroke(
        self,
        reason: str = "ended",
        *,
        require_open: bool = False,
    ) -> Stroke | None:
        """Close any active stroke at its last valid point and store it."""
        self._require_open_before_new_stroke = bool(require_open) or self._require_open_before_new_stroke
        if self._active_stroke_id is None or self._active_slide_id is None:
            self._active_stroke_id = None
            self._active_slide_id = None
            self._active_points.clear()
            return None

        stroke = Stroke(
            stroke_id=self._active_stroke_id,
            slide_id=self._active_slide_id,
            points=tuple(self._active_points),
            color=self.stroke_color,
            width_px=self.stroke_width_px,
            closed_reason=reason,
        )
        self._strokes_by_slide.setdefault(self._active_slide_id, []).append(stroke)
        self._active_stroke_id = None
        self._active_slide_id = None
        self._active_points.clear()
        return stroke

    def reset_for_mode_switch(self) -> Stroke | None:
        """Finish active stroke cleanly and hide pointer dot on tool switch."""
        self._pointer_pos = None
        return self.finish_active_stroke(reason="mode_switch", require_open=True)

    def update(
        self,
        *,
        tool: str,
        slide_id: str,
        pointer_xy: tuple[float, float] | None,
        pinch_active: bool,
        epoch: int,
        sequence: int,
        lock_valid: bool = True,
    ) -> PointerPenResult:
        """Route one observation strictly according to active tool."""
        if self._active_epoch is None:
            self._active_epoch = epoch
        elif epoch != self._active_epoch:
            done = self.finish_active_stroke(reason="epoch_changed", require_open=True)
            self._pointer_pos = None
            self._active_epoch = epoch
            self._last_sequence = None
            return PointerPenResult(tool, None, None, done, False, True, True, "epoch_changed")

        if self._last_sequence is not None and sequence <= self._last_sequence:
            return PointerPenResult(
                tool,
                self._pointer_pos if tool == "point" else None,
                self._active_stroke_id,
                None,
                False,
                True,
                True,
                "stale_sequence",
            )
        self._last_sequence = sequence

        # Slides mode owns neither pointer dot nor ink strokes.
        if tool == "slides":
            done = self.finish_active_stroke(reason="mode_switch", require_open=True)
            self._pointer_pos = None
            return PointerPenResult(tool, None, None, done, False, False, False, "slides_mode_no_pen")

        # Tracking loss or invalid coordinates end stroke at last valid point.
        coords_valid = (
            pointer_xy is not None
            and math.isfinite(pointer_xy[0])
            and math.isfinite(pointer_xy[1])
        )
        if not lock_valid or not coords_valid:
            reason = "tracking_loss" if not lock_valid else "invalid_pointer"
            done = self.finish_active_stroke(reason=reason, require_open=True)
            self._pointer_pos = None
            return PointerPenResult(tool, None, None, done, False, True, True, reason)

        nx = _clamp01(pointer_xy[0])  # type: ignore[index]
        ny = _clamp01(pointer_xy[1])  # type: ignore[index]

        # POINT mode: move dot only (never creates strokes or clicks).
        if tool == "point":
            done = self.finish_active_stroke(reason="mode_switch", require_open=True)
            self._pointer_pos = (nx, ny)
            return PointerPenResult("point", self._pointer_pos, None, done, False, True, True, "pointer_moved")

        if tool != "draw":
            done = self.finish_active_stroke(reason="unknown_tool", require_open=True)
            self._pointer_pos = None
            return PointerPenResult(tool, None, None, done, False, True, True, "unknown_tool")

        # DRAW mode: pointer dot hidden; manage pinch-delimited normalized stroke.
        self._pointer_pos = None

        # Slide changed mid-stroke -> finish old stroke on its original slide.
        if self._active_slide_id is not None and self._active_slide_id != slide_id:
            done = self.finish_active_stroke(reason="slide_changed", require_open=True)
            return PointerPenResult("draw", None, None, done, False, True, True, "slide_changed")

        # After loss/cancel, require an open hand before starting a new stroke.
        if self._require_open_before_new_stroke:
            if not pinch_active:
                self._require_open_before_new_stroke = False
                return PointerPenResult("draw", None, None, None, False, True, True, "rearmed_after_open")
            return PointerPenResult("draw", None, None, None, False, True, True, "awaiting_open_after_loss")

        # Idle in Draw mode.
        if self._active_stroke_id is None:
            if not pinch_active:
                return PointerPenResult("draw", None, None, None, False, True, True, "draw_idle")
            self._stroke_counter += 1
            self._active_stroke_id = f"stroke-{slide_id}-e{epoch}-{self._stroke_counter}"
            self._active_slide_id = slide_id
            self._active_points = [StrokePoint(nx, ny)]
            return PointerPenResult("draw", None, self._active_stroke_id, None, True, True, True, "stroke_started")

        # Active stroke: release finishes stroke cleanly.
        if not pinch_active:
            done = self.finish_active_stroke(reason="released", require_open=False)
            return PointerPenResult("draw", None, None, done, False, True, True, "stroke_finished")

        # Active stroke: append valid point only if spaced beyond min_point_spacing.
        last = self._active_points[-1]
        if math.hypot(nx - last.x, ny - last.y) >= self.min_point_spacing:
            self._active_points.append(StrokePoint(nx, ny))
            return PointerPenResult("draw", None, self._active_stroke_id, None, True, True, True, "point_appended")
        return PointerPenResult("draw", None, self._active_stroke_id, None, False, True, True, "point_spaced_skip")
