"""Document-scoped immutable stroke history with Undo/Redo/Eraser (Part 10.4).

Design rules:
- Pure standard-library module (no Qt, OpenCV, MediaPipe, disk I/O, or OS input).
- Shared by both the blank Air Canvas (``"blank_canvas"``) and per-slide
  annotations (e.g. ``"slide_01"``) so marks stay strictly scoped per document.
- Uses explicit edit commands and bounded Undo/Redo stacks while preserving
  stable ``stroke_id`` values and immutable tuple snapshots.
- Any new edit (add, erase, or clear) clears that document's Redo stack.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from aeris.control.strokes import Stroke

DEFAULT_ERASER_TOLERANCE = 0.025  # normalized canvas distance (trial)
DEFAULT_MAX_HISTORY_DEPTH = 100


def point_to_segment_distance(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> float:
    """Euclidean distance from point ``(px, py)`` to line segment ``A-B``."""
    dx = bx - ax
    dy = by - ay
    denom = dx * dx + dy * dy
    if denom <= 1e-18:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def hit_test_stroke(
    x: float,
    y: float,
    strokes: Sequence[Stroke],
    *,
    tolerance: float = DEFAULT_ERASER_TOLERANCE,
) -> Stroke | None:
    """Return the topmost stroke within ``tolerance`` of normalized ``(x, y)``."""
    if not (math.isfinite(x) and math.isfinite(y)) or tolerance < 0.0:
        return None
    # Iterate topmost (most recently drawn) first.
    for stroke in reversed(strokes):
        pts = stroke.points
        if not pts:
            continue
        if len(pts) == 1:
            if math.hypot(x - pts[0].x, y - pts[0].y) <= tolerance:
                return stroke
            continue
        for i in range(len(pts) - 1):
            a = pts[i]
            b = pts[i + 1]
            if point_to_segment_distance(x, y, a.x, a.y, b.x, b.y) <= tolerance:
                return stroke
    return None


@dataclass(frozen=True)
class AddStrokeCommand:
    stroke: Stroke


@dataclass(frozen=True)
class RemoveStrokeCommand:
    stroke: Stroke
    index: int


@dataclass(frozen=True)
class ClearDocumentCommand:
    previous_strokes: tuple[Stroke, ...]


HistoryCommand = AddStrokeCommand | RemoveStrokeCommand | ClearDocumentCommand


class StrokeHistory:
    """Per-document immutable stroke store with bounded command Undo/Redo."""

    def __init__(self, *, max_history_depth: int = DEFAULT_MAX_HISTORY_DEPTH) -> None:
        if max_history_depth < 1:
            raise ValueError("max_history_depth must be >= 1.")
        self.max_history_depth = int(max_history_depth)
        self._docs: dict[str, tuple[Stroke, ...]] = {}
        self._undo: dict[str, list[HistoryCommand]] = {}
        self._redo: dict[str, list[HistoryCommand]] = {}

    def strokes(self, document_id: str) -> tuple[Stroke, ...]:
        return self._docs.get(document_id, ())

    def can_undo(self, document_id: str) -> bool:
        return bool(self._undo.get(document_id))

    def can_redo(self, document_id: str) -> bool:
        return bool(self._redo.get(document_id))

    def undo_depth(self, document_id: str) -> int:
        return len(self._undo.get(document_id, ()))

    def redo_depth(self, document_id: str) -> int:
        return len(self._redo.get(document_id, ()))

    def _record_command(self, document_id: str, cmd: HistoryCommand) -> None:
        stack = self._undo.setdefault(document_id, [])
        stack.append(cmd)
        if len(stack) > self.max_history_depth:
            del stack[0]
        # Any fresh edit invalidates Redo history for this document.
        self._redo.setdefault(document_id, []).clear()

    def add_stroke(self, document_id: str, stroke: Stroke) -> tuple[Stroke, ...]:
        current = self._docs.get(document_id, ())
        updated = (*current, stroke)
        self._docs[document_id] = updated
        self._record_command(document_id, AddStrokeCommand(stroke=stroke))
        return updated

    def erase_at(
        self,
        document_id: str,
        x: float,
        y: float,
        *,
        tolerance: float = DEFAULT_ERASER_TOLERANCE,
    ) -> Stroke | None:
        current = self._docs.get(document_id, ())
        hit = hit_test_stroke(x, y, current, tolerance=tolerance)
        if hit is None:
            return None
        idx = current.index(hit)
        self._docs[document_id] = current[:idx] + current[idx + 1 :]
        self._record_command(document_id, RemoveStrokeCommand(stroke=hit, index=idx))
        return hit

    def clear(self, document_id: str) -> bool:
        """Clear all strokes in ``document_id`` (caller must obtain user confirmation)."""
        current = self._docs.get(document_id, ())
        if not current:
            return False
        self._docs[document_id] = ()
        self._record_command(document_id, ClearDocumentCommand(previous_strokes=current))
        return True

    def undo(self, document_id: str) -> bool:
        stack = self._undo.get(document_id)
        if not stack:
            return False
        cmd = stack.pop()
        current = self._docs.get(document_id, ())

        if isinstance(cmd, AddStrokeCommand):
            self._docs[document_id] = tuple(s for s in current if s.stroke_id != cmd.stroke.stroke_id)
        elif isinstance(cmd, RemoveStrokeCommand):
            idx = max(0, min(len(current), cmd.index))
            self._docs[document_id] = current[:idx] + (cmd.stroke,) + current[idx:]
        elif isinstance(cmd, ClearDocumentCommand):
            self._docs[document_id] = cmd.previous_strokes

        self._redo.setdefault(document_id, []).append(cmd)
        return True

    def redo(self, document_id: str) -> bool:
        stack = self._redo.get(document_id)
        if not stack:
            return False
        cmd = stack.pop()
        current = self._docs.get(document_id, ())

        if isinstance(cmd, AddStrokeCommand):
            self._docs[document_id] = (*current, cmd.stroke)
        elif isinstance(cmd, RemoveStrokeCommand):
            self._docs[document_id] = tuple(s for s in current if s.stroke_id != cmd.stroke.stroke_id)
        elif isinstance(cmd, ClearDocumentCommand):
            self._docs[document_id] = ()

        self._undo.setdefault(document_id, []).append(cmd)
        return True
