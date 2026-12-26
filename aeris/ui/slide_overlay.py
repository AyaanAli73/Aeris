"""Transparent normalized annotation & laser-dot overlay (Phase 10 Part 10.3).

Renders completed slide strokes, active in-progress ink polyline, and the
``Point``-mode laser dot using normalized ``[0..1]`` coordinates so resizing
always preserves alignment with the underlying slide.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from aeris.control.strokes import (
    DEFAULT_STROKE_COLOR,
    DEFAULT_STROKE_WIDTH_PX,
    Stroke,
    StrokePoint,
)


class SlideOverlay(QWidget):
    """Mouse-transparent overlay rendering normalized strokes & Point dot."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAccessibleName("Slide pointer and drawing overlay")

        self._strokes: tuple[Stroke, ...] = ()
        self._active_points: tuple[StrokePoint, ...] = ()
        self._active_color: str = DEFAULT_STROKE_COLOR
        self._active_width_px: float = DEFAULT_STROKE_WIDTH_PX
        self._pointer_pos: tuple[float, float] | None = None

    def set_state(
        self,
        *,
        strokes: tuple[Stroke, ...] = (),
        active_points: tuple[StrokePoint, ...] = (),
        pointer_pos: tuple[float, float] | None = None,
        active_color: str = DEFAULT_STROKE_COLOR,
        active_width_px: float = DEFAULT_STROKE_WIDTH_PX,
    ) -> None:
        self._strokes = tuple(strokes)
        self._active_points = tuple(active_points)
        self._pointer_pos = pointer_pos
        self._active_color = str(active_color)
        self._active_width_px = float(active_width_px)
        self.update()

    def _to_qpoint(self, x: float, y: float) -> QPointF:
        return QPointF(x * max(1, self.width() - 1), y * max(1, self.height() - 1))

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        if not self._strokes and not self._active_points and self._pointer_pos is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Draw completed strokes.
        for stroke in self._strokes:
            self._draw_polyline(painter, stroke.points, stroke.color, stroke.width_px)

        # Draw active in-progress stroke.
        if self._active_points:
            self._draw_polyline(
                painter,
                self._active_points,
                self._active_color,
                self._active_width_px,
            )

        # Draw Point-mode laser dot (separate from ink).
        if self._pointer_pos is not None:
            center = self._to_qpoint(self._pointer_pos[0], self._pointer_pos[1])
            painter.setPen(QPen(QColor("#EF4444"), 2.5))
            painter.setBrush(QColor(239, 68, 68, 90))
            painter.drawEllipse(center, 11.0, 11.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#FFFFFF"))
            painter.drawEllipse(center, 4.0, 4.0)

        painter.end()

    def _draw_polyline(
        self,
        painter: QPainter,
        points: tuple[StrokePoint, ...],
        color: str,
        width_px: float,
    ) -> None:
        if not points:
            return
        pen = QPen(
            QColor(color),
            width_px,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
        painter.setPen(pen)
        if len(points) == 1:
            pt = self._to_qpoint(points[0].x, points[0].y)
            painter.drawPoint(pt)
            return
        poly = QPolygonF([self._to_qpoint(p.x, p.y) for p in points])
        painter.drawPolyline(poly)
