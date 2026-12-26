"""Offline PNG rendering & safe export for Air Canvas and slides (Part 10.5).

Design rules:
- Renders normalized ``[0..1]`` strokes (and optional immutable ``SlideContent``)
  to a PNG at user-chosen dimensions with consistent background and aspect ratio.
- Never writes into source slide files (``aeris/assets/slides/``).
- Requires explicit confirmation before replacing an existing file.
- Handles unwritable paths / permission errors gracefully without losing strokes.
- Reopens the saved PNG to verify format and dimensions.
- External PowerPoint integration stays explicitly OFF until a verified
  focus/monitor test exists.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF

from aeris.control.strokes import Stroke
from aeris.ui.slides import SlideContent, resolve_slides_dir
from aeris.ui.theme import (
    COLOR_BG_CAMERA,
    COLOR_BG_CARD,
    COLOR_BORDER,
    COLOR_TEXT_PRIMARY,
)

DEFAULT_EXPORT_WIDTH = 1280
DEFAULT_EXPORT_HEIGHT = 720
EXTERNAL_POWERPOINT_ENABLED = False


@dataclass(frozen=True)
class ExportResult:
    """Explicit outcome of one PNG export attempt."""

    ok: bool
    output_path: Path | None
    width: int
    height: int
    byte_size: int
    cancelled: bool
    reason: str


def is_inside_source_slides_dir(
    destination: Path,
    slides_dir: Path | None = None,
) -> bool:
    """Return True if ``destination`` resolves inside the source slides directory."""
    dest_resolved = Path(destination).resolve()
    src_resolved = resolve_slides_dir(slides_dir)
    try:
        dest_resolved.relative_to(src_resolved)
        return True
    except ValueError:
        return False


def render_strokes_to_qimage(
    strokes: Sequence[Stroke],
    *,
    width: int = DEFAULT_EXPORT_WIDTH,
    height: int = DEFAULT_EXPORT_HEIGHT,
    background_color: str = COLOR_BG_CAMERA,
    slide: SlideContent | None = None,
) -> QImage:
    """Render strokes (and optional immutable slide) into an ARGB32 QImage."""
    if width <= 0 or height <= 0:
        raise ValueError("Export dimensions must be positive.")

    image = QImage(int(width), int(height), QImage.Format.Format_ARGB32)
    image.fill(QColor(background_color))

    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    if slide is not None:
        pad = max(12.0, min(width, height) * 0.03)
        avail_w = max(100.0, width - 2 * pad)
        avail_h = max(80.0, height - 2 * pad)
        if avail_w / avail_h > 16.0 / 9.0:
            card_h = avail_h
            card_w = card_h * (16.0 / 9.0)
        else:
            card_w = avail_w
            card_h = card_w * (9.0 / 16.0)
        left = (width - card_w) / 2.0
        top = (height - card_h) / 2.0
        card = QRectF(left, top, card_w, card_h)

        painter.setBrush(QColor(COLOR_BG_CARD))
        painter.setPen(QPen(QColor(COLOR_BORDER), 2.0))
        painter.drawRoundedRect(card, 12.0, 12.0)

        accent = QColor(slide.accent)
        painter.setBrush(accent)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(QRectF(left, top, card_w, 10.0), 4.0, 4.0)

        scale = card_h / 450.0
        inner_left = left + 36.0 * scale
        inner_w = card_w - 72.0 * scale

        title_font = QFont()
        title_font.setBold(True)
        title_font.setPixelSize(max(14, int(round(28 * scale))))
        painter.setFont(title_font)
        painter.setPen(QColor(COLOR_TEXT_PRIMARY))
        painter.drawText(
            QRectF(inner_left, top + 34.0 * scale, inner_w, 56.0 * scale),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap,
            slide.title,
        )

        sub_font = QFont()
        sub_font.setPixelSize(max(11, int(round(16 * scale))))
        painter.setFont(sub_font)
        painter.setPen(accent)
        painter.drawText(
            QRectF(inner_left, top + 96.0 * scale, inner_w, 34.0 * scale),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            slide.subtitle,
        )

        body_font = QFont()
        body_font.setPixelSize(max(10, int(round(17 * scale))))
        painter.setFont(body_font)
        painter.setPen(QColor(COLOR_TEXT_PRIMARY))
        y = top + 150.0 * scale
        row_h = max(22.0, 52.0 * scale)
        for bullet in slide.bullets:
            painter.drawText(
                QRectF(inner_left + 12.0 * scale, y, inner_w - 12.0 * scale, row_h),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap,
                f"•  {bullet}",
            )
            y += row_h

    # Render normalized strokes scaled uniformly to canvas size.
    for stroke in strokes:
        pts = stroke.points
        if not pts:
            continue
        pen = QPen(
            QColor(stroke.color),
            float(stroke.width_px),
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
        painter.setPen(pen)
        if len(pts) == 1:
            painter.drawPoint(QPointF(pts[0].x * max(1, width - 1), pts[0].y * max(1, height - 1)))
        else:
            poly = QPolygonF(
                [QPointF(p.x * max(1, width - 1), p.y * max(1, height - 1)) for p in pts]
            )
            painter.drawPolyline(poly)

    painter.end()
    return image


def export_drawing_to_png(
    destination: str | Path,
    strokes: Sequence[Stroke],
    *,
    width: int = DEFAULT_EXPORT_WIDTH,
    height: int = DEFAULT_EXPORT_HEIGHT,
    background_color: str = COLOR_BG_CAMERA,
    slide: SlideContent | None = None,
    slides_dir: Path | None = None,
    confirm_overwrite: Callable[[Path], bool] | None = None,
    allow_overwrite: bool = False,
) -> ExportResult:
    """Safely export drawing/slide to PNG, refusing source dirs & verifying reopen."""
    if width <= 0 or height <= 0:
        return ExportResult(False, None, 0, 0, 0, False, "invalid_dimensions")

    dest = Path(destination)
    if dest.exists() and dest.is_dir():
        return ExportResult(False, None, 0, 0, 0, False, "destination_is_directory")

    if is_inside_source_slides_dir(dest, slides_dir=slides_dir):
        return ExportResult(False, None, 0, 0, 0, False, "refused_source_slides_dir")

    if dest.exists():
        if confirm_overwrite is not None:
            if not confirm_overwrite(dest):
                return ExportResult(False, None, 0, 0, 0, True, "overwrite_cancelled")
        elif not allow_overwrite:
            return ExportResult(False, None, 0, 0, 0, True, "overwrite_confirmation_required")

    image = render_strokes_to_qimage(
        strokes,
        width=width,
        height=height,
        background_color=background_color,
        slide=slide,
    )

    tmp_path: Path | None = None
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, raw_tmp = tempfile.mkstemp(prefix=".aeris_export_", suffix=".png", dir=str(dest.parent))
        os.close(fd)
        tmp_path = Path(raw_tmp)
        if not image.save(str(tmp_path), "PNG"):
            return ExportResult(False, None, 0, 0, 0, False, "png_encode_failed")
        os.replace(str(tmp_path), str(dest))
        tmp_path = None
    except OSError as exc:
        return ExportResult(False, None, 0, 0, 0, False, f"write_failed:{type(exc).__name__}")
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    # Reopen saved PNG to verify format and exact dimensions.
    reopened = QImage(str(dest))
    if reopened.isNull() or reopened.width() != int(width) or reopened.height() != int(height):
        return ExportResult(False, dest, 0, 0, 0, False, "reopen_verification_failed")

    try:
        byte_size = dest.stat().st_size
    except OSError:
        byte_size = 0

    return ExportResult(True, dest, reopened.width(), reopened.height(), byte_size, False, "ok")
