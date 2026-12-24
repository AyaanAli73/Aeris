"""Preview rendering with unmirrored analysis preservation and landmark overlays.

Converts a copied BGR frame to a PySide6 QImage with exact RGB888 channel
ordering and row stride. Mirroring applies strictly to the display copy so
the original analysis frame is never modified. Landmark overlays run in a
separate pass strictly against matching (epoch, sequence) observations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPaintEvent, QPen, QResizeEvent
from PySide6.QtWidgets import QSizePolicy, QWidget

from aeris.vision.coordinates import (
    CoordinateTransform,
    NormalizedPoint,
    compute_content_rect,
)
from aeris.vision.landmarks import (
    HAND_CONNECTIONS,
    KEY_LANDMARK_LABELS,
    observations_match_frame,
)
from aeris.vision.types import FrameLandmarks, HandObservation


@dataclass(frozen=True)
class LetterboxRect:
    """Aspect-fitted image rectangle and offsets inside a viewport."""

    offset_x: int
    offset_y: int
    draw_width: int
    draw_height: int
    viewport_width: int
    viewport_height: int


@dataclass(frozen=True)
class OverlayStyle:
    """Visual styling distinguishing preview hands from a future locked hand."""

    line_color: str
    point_color: str
    label_color: str
    dashed: bool = True
    line_width: float = 2.0
    point_radius: float = 4.0


PREVIEW_HAND_STYLES: tuple[OverlayStyle, ...] = (
    OverlayStyle(
        line_color="#2DD4BF",
        point_color="#99F6E4",
        label_color="#F1F5F9",
        dashed=True,
        line_width=2.0,
        point_radius=4.0,
    ),
    OverlayStyle(
        line_color="#F59E0B",
        point_color="#FDE68A",
        label_color="#F1F5F9",
        dashed=True,
        line_width=2.0,
        point_radius=4.0,
    ),
)

LOCKED_HAND_STYLE = OverlayStyle(
    line_color="#10B981",
    point_color="#D1FAE5",
    label_color="#FFFFFF",
    dashed=False,
    line_width=3.0,
    point_radius=5.0,
)


def compute_letterbox_rect(
    frame_width: int,
    frame_height: int,
    viewport_width: int,
    viewport_height: int,
) -> LetterboxRect:
    """Compute an aspect-preserving letterbox rectangle inside a viewport."""
    if frame_width <= 0 or frame_height <= 0 or viewport_width <= 0 or viewport_height <= 0:
        return LetterboxRect(0, 0, 0, 0, max(0, viewport_width), max(0, viewport_height))

    rect = compute_content_rect(frame_width, frame_height, viewport_width, viewport_height)
    draw_w = max(1, min(viewport_width, int(round(rect.width))))
    draw_h = max(1, min(viewport_height, int(round(rect.height))))
    return LetterboxRect(
        offset_x=(viewport_width - draw_w) // 2,
        offset_y=(viewport_height - draw_h) // 2,
        draw_width=draw_w,
        draw_height=draw_h,
        viewport_width=viewport_width,
        viewport_height=viewport_height,
    )


def map_analysis_to_display(
    norm_x: float,
    norm_y: float,
    rect: LetterboxRect,
    mirrored: bool = False,
) -> tuple[float, float]:
    """Map normalized unmirrored analysis coords (0..1) to viewport pixels.

    Uses ``aeris.vision.coordinates.CoordinateTransform`` so there is one
    single source of truth and no double-mirroring.
    """
    if rect.draw_width <= 0 or rect.draw_height <= 0:
        return float(rect.offset_x), float(rect.offset_y)
    transform = CoordinateTransform.from_dimensions(
        frame_width=float(rect.draw_width),
        frame_height=float(rect.draw_height),
        viewport_width=float(rect.draw_width),
        viewport_height=float(rect.draw_height),
        mirrored=mirrored,
    )
    pt = transform.normalized_to_display(NormalizedPoint(norm_x, norm_y))
    return float(rect.offset_x) + pt.x, float(rect.offset_y) + pt.y


def clip_display_point(x: float, y: float, rect: LetterboxRect) -> tuple[float, float]:
    """Clip a finite display coordinate inside ``rect`` without mutating sources."""
    min_x = float(rect.offset_x)
    max_x = float(rect.offset_x + rect.draw_width)
    min_y = float(rect.offset_y)
    max_y = float(rect.offset_y + rect.draw_height)
    return max(min_x, min(max_x, x)), max(min_y, min(max_y, y))


def render_hand_overlay(
    painter: QPainter,
    observation: HandObservation,
    rect: LetterboxRect,
    mirrored: bool,
    style: OverlayStyle,
    show_labels: bool = True,
) -> dict[int, tuple[float, float]]:
    """Draw one hand's 21-point skeleton and key labels (0, 4, 8, 12).

    Returns a dict of ``{landmark_index: (display_x, display_y)}`` for the
    labeled key points actually rendered. Never mutates ``observation``.
    """
    if rect.draw_width <= 0 or rect.draw_height <= 0:
        return {}

    pts: dict[int, tuple[float, float]] = {}
    for idx, lm in enumerate(observation.landmarks):
        if not (math.isfinite(lm.x) and math.isfinite(lm.y)):
            continue
        raw_x, raw_y = map_analysis_to_display(lm.x, lm.y, rect, mirrored=mirrored)
        pts[idx] = clip_display_point(raw_x, raw_y, rect)

    pen_style = Qt.PenStyle.DashLine if style.dashed else Qt.PenStyle.SolidLine
    painter.setPen(QPen(QColor(style.line_color), style.line_width, pen_style))
    for start_idx, end_idx in HAND_CONNECTIONS:
        if start_idx in pts and end_idx in pts:
            sx, sy = pts[start_idx]
            ex, ey = pts[end_idx]
            painter.drawLine(QPointF(sx, sy), QPointF(ex, ey))

    painter.setBrush(QColor(style.point_color))
    painter.setPen(QPen(QColor("#0A0E12"), 1.0))
    r = style.point_radius
    for px, py in pts.values():
        painter.drawEllipse(QPointF(px, py), r, r)

    rendered_labels: dict[int, tuple[float, float]] = {}
    if show_labels:
        font = QFont()
        font.setBold(True)
        font.setPointSize(9)
        painter.setFont(font)
        painter.setPen(QColor(style.label_color))
        for lm_idx, label_text in KEY_LANDMARK_LABELS.items():
            if lm_idx in pts:
                lx, ly = pts[lm_idx]
                painter.drawText(QPointF(lx + 6.0, ly - 6.0), label_text)
                rendered_labels[lm_idx] = (lx, ly)

    return rendered_labels


def bgr_to_display_qimage(bgr: np.ndarray, mirror: bool = False) -> QImage:
    """Convert a BGR/BGRA NumPy array to an owning RGB888 QImage.

    Never mutates ``bgr``. Applies horizontal mirroring only to the display
    copy when ``mirror`` is True.
    """
    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] not in (3, 4):
        raise ValueError("Expected a 3D BGR/BGRA NumPy array.")
    height, width, channels = bgr.shape
    if height <= 0 or width <= 0:
        raise ValueError("Frame dimensions must be positive.")

    rgb_view = bgr[:, :, 2::-1] if channels >= 3 else bgr
    if mirror:
        rgb_view = rgb_view[:, ::-1, :]

    contiguous = np.ascontiguousarray(rgb_view, dtype=np.uint8)
    bytes_per_line = int(contiguous.strides[0])
    image = QImage(
        contiguous.data,
        width,
        height,
        bytes_per_line,
        QImage.Format.Format_RGB888,
    )
    return image.copy()


class PreviewWidget(QWidget):
    """Aspect-fitted camera preview canvas with optional mirroring and skeleton overlay."""

    def __init__(
        self,
        mirror: bool = True,
        show_skeleton: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._mirror = mirror
        self._show_skeleton = show_skeleton
        self._analysis_frame: np.ndarray | None = None
        self._frame_epoch: int | None = None
        self._frame_sequence: int | None = None
        self._observations: FrameLandmarks | None = None
        self._locked_hand_index: int | None = None
        self._tracking_status: str = ""
        self._last_rendered_labels: tuple[dict[int, tuple[float, float]], ...] = ()
        self._display_image: QImage | None = None

        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(160, 120)
        self.setAccessibleName("Live camera preview canvas")

    @property
    def mirrored(self) -> bool:
        return self._mirror

    @property
    def show_skeleton(self) -> bool:
        return self._show_skeleton

    @property
    def tracking_status(self) -> str:
        return self._tracking_status

    def set_tracking_status(self, status: str) -> None:
        self._tracking_status = status
        self.update()

    def clear_overlay(self, status: str = "") -> None:
        """Immediately remove any rendered skeleton/dots without altering frame."""
        self._observations = None
        self._locked_hand_index = None
        self._last_rendered_labels = ()
        self._tracking_status = status
        self.update()

    def set_mirror(self, mirrored: bool) -> None:
        self._mirror = bool(mirrored)
        if self._analysis_frame is not None:
            self._display_image = bgr_to_display_qimage(self._analysis_frame, mirror=self._mirror)
        self.update()

    def set_show_skeleton(self, visible: bool) -> None:
        self._show_skeleton = bool(visible)
        if not self._show_skeleton:
            self._last_rendered_labels = ()
        self.update()

    def set_frame(self, bgr: np.ndarray) -> None:
        """Store an unmirrored copy for display re-rendering without mutating input."""
        self._analysis_frame = bgr.copy()
        self._frame_epoch = None
        self._frame_sequence = None
        self._observations = None
        self._locked_hand_index = None
        self._last_rendered_labels = ()
        self._display_image = bgr_to_display_qimage(self._analysis_frame, mirror=self._mirror)
        self.update()

    def set_frame_with_landmarks(
        self,
        bgr: np.ndarray,
        epoch: int,
        sequence: int,
        observations: FrameLandmarks | None,
        locked_hand_index: int | None = None,
    ) -> bool:
        """Attach landmarks only if they match ``(epoch, sequence)``."""
        self._analysis_frame = bgr.copy()
        self._frame_epoch = epoch
        self._frame_sequence = sequence
        self._display_image = bgr_to_display_qimage(self._analysis_frame, mirror=self._mirror)

        matched = observations_match_frame(observations, epoch, sequence)
        self._observations = observations if matched else None
        self._locked_hand_index = locked_hand_index if matched else None
        self._last_rendered_labels = ()
        self.update()
        return matched

    def clear(self) -> None:
        self._analysis_frame = None
        self._frame_epoch = None
        self._frame_sequence = None
        self._observations = None
        self._locked_hand_index = None
        self._last_rendered_labels = ()
        self._display_image = None
        self.update()

    def current_qimage(self) -> QImage | None:
        return self._display_image

    def last_rendered_labels(self) -> tuple[dict[int, tuple[float, float]], ...]:
        return self._last_rendered_labels

    def current_transform(self) -> CoordinateTransform | None:
        if self._display_image is None or self.width() <= 0 or self.height() <= 0:
            return None
        return CoordinateTransform.from_dimensions(
            frame_width=float(self._display_image.width()),
            frame_height=float(self._display_image.height()),
            viewport_width=float(self.width()),
            viewport_height=float(self.height()),
            mirrored=self._mirror,
        )

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.update()

    def current_letterbox(self) -> LetterboxRect:
        if self._display_image is None:
            return LetterboxRect(0, 0, 0, 0, self.width(), self.height())
        return compute_letterbox_rect(
            self._display_image.width(),
            self._display_image.height(),
            self.width(),
            self.height(),
        )

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0A0E12"))

        if self._display_image is None:
            painter.setPen(QColor("#A3B3C2"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Preview idle")
            self._last_rendered_labels = ()
            painter.end()
            return

        lb = self.current_letterbox()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawImage(
            lb.offset_x,
            lb.offset_y,
            self._display_image.scaled(
                lb.draw_width,
                lb.draw_height,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ),
        )

        # Separate overlay pass (observation-only unless a future locked index is supplied).
        rendered: list[dict[int, tuple[float, float]]] = []
        if self._show_skeleton and self._observations is not None:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            for idx, hand in enumerate(self._observations.hands):
                if self._locked_hand_index is not None and idx == self._locked_hand_index:
                    style = LOCKED_HAND_STYLE
                else:
                    style = PREVIEW_HAND_STYLES[idx % len(PREVIEW_HAND_STYLES)]
                labels = render_hand_overlay(
                    painter=painter,
                    observation=hand,
                    rect=lb,
                    mirrored=self._mirror,
                    style=style,
                    show_labels=True,
                )
                rendered.append(labels)

        self._last_rendered_labels = tuple(rendered)
        if not rendered and self._tracking_status:
            painter.setPen(QColor("#F59E0B"))
            painter.drawText(
                self.rect().adjusted(10, 10, -10, -10),
                Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
                self._tracking_status,
            )
        painter.end()
