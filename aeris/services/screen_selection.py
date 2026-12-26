"""Explicit rectangular screen-crop selection & consent guard (Part 11.3).

Design rules:
- Begins with an original offline sample bar chart (no auto-capture of the desktop).
- Clips crops strictly to valid positive regions within source bounds (handles
  negative coordinates, reversed drags, and DPI scaling; rejects zero-size).
- Explicitly records ``includes_full_desktop=False``, ``includes_webcam=False``,
  and ``includes_audio=False``.
- Binds approval consent via SHA-256 digest to **one exact crop + question**;
  editing the text or changing monitor/window immediately invalidates consent.
- Cancel discards crop bytes and state with zero network requests.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace

from PySide6.QtCore import QBuffer, QIODevice, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen


@dataclass(frozen=True)
class CropBounds:
    """Validated integer crop bounds in source pixel coordinates."""

    left: int
    top: int
    width: int
    height: int


@dataclass(frozen=True)
class SelectionMetadata:
    """Provenance and privacy flags attached to one approved crop."""

    selection_id: str
    source_id: str
    monitor_id: str
    dpi_scale: float
    bounds: CropBounds
    includes_full_desktop: bool = False
    includes_webcam: bool = False
    includes_audio: bool = False


@dataclass(frozen=True)
class CropPayload:
    """Single-use crop + reviewed question package (zero auto-upload)."""

    selection: SelectionMetadata
    crop_png_bytes: bytes
    crop_width: int
    crop_height: int
    crop_sha256: str
    question: str
    approved_digest: str | None = None


def clip_and_normalize_rect(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    source_width: int,
    source_height: int,
    dpi_scale: float = 1.0,
) -> tuple[CropBounds | None, str]:
    """Scale, order, and clip a drag rectangle strictly inside source bounds."""
    if source_width <= 0 or source_height <= 0:
        return None, "invalid_source_dimensions"
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2, dpi_scale)) or dpi_scale <= 0.0:
        return None, "invalid_coordinates"

    lx = min(x1, x2) * dpi_scale
    rx = max(x1, x2) * dpi_scale
    ty = min(y1, y2) * dpi_scale
    by = max(y1, y2) * dpi_scale

    left = max(0, min(int(source_width), int(round(lx))))
    right = max(0, min(int(source_width), int(round(rx))))
    top = max(0, min(int(source_height), int(round(ty))))
    bottom = max(0, min(int(source_height), int(round(by))))

    w = right - left
    h = bottom - top
    if w <= 0 or h <= 0:
        return None, "zero_size_region"
    return CropBounds(left=left, top=top, width=w, height=h), "ok"


def render_sample_chart(width: int = 640, height: int = 360) -> QImage:
    """Render an original offline sample visits chart (no desktop capture)."""
    image = QImage(int(width), int(height), QImage.Format.Format_ARGB32)
    image.fill(QColor("#0F1419"))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    title_font = QFont()
    title_font.setBold(True)
    title_font.setPixelSize(18)
    painter.setFont(title_font)
    painter.setPen(QColor("#F1F5F9"))
    painter.drawText(QRectF(24, 16, width - 48, 30), Qt.AlignmentFlag.AlignLeft, "Weekly Practice Visits (Sample Chart)")

    bars = (
        ("Mon", 32, "#14B8A6"),
        ("Tue", 45, "#14B8A6"),
        ("Wed", 38, "#14B8A6"),
        ("Thu", 82, "#F59E0B"),  # peak day
        ("Fri", 54, "#14B8A6"),
        ("Sat", 41, "#14B8A6"),
        ("Sun", 29, "#14B8A6"),
    )
    chart_left = 48.0
    chart_bottom = height - 48.0
    usable_w = width - 96.0
    usable_h = height - 118.0
    slot = usable_w / len(bars)

    painter.setPen(QPen(QColor("#2B3744"), 1.5))
    painter.drawLine(int(chart_left), int(chart_bottom), int(width - 48), int(chart_bottom))

    label_font = QFont()
    label_font.setPixelSize(13)
    painter.setFont(label_font)

    for i, (day, val, hex_col) in enumerate(bars):
        bw = slot * 0.58
        bx = chart_left + i * slot + (slot - bw) / 2.0
        bh = (val / 100.0) * usable_h
        by = chart_bottom - bh
        painter.setBrush(QColor(hex_col))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(QRectF(bx, by, bw, bh), 4.0, 4.0)
        painter.setPen(QColor("#F1F5F9"))
        painter.drawText(QRectF(bx - 6, chart_bottom + 8, bw + 12, 22), Qt.AlignmentFlag.AlignCenter, day)
        painter.drawText(QRectF(bx - 6, by - 22, bw + 12, 20), Qt.AlignmentFlag.AlignCenter, str(val))

    painter.end()
    return image


def crop_qimage_to_png(source: QImage, bounds: CropBounds) -> tuple[bytes, int, int, str]:
    """Extract ONLY ``bounds`` pixels from ``source`` and encode as PNG bytes."""
    rect = QRect(bounds.left, bounds.top, bounds.width, bounds.height)
    cropped = source.copy(rect)
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    cropped.save(buf, "PNG")
    data = bytes(buf.data())
    buf.close()
    digest = hashlib.sha256(data).hexdigest().upper()
    return data, cropped.width(), cropped.height(), digest


def compute_payload_digest(selection_id: str, crop_sha256: str, question: str) -> str:
    """Bind consent strictly to this exact selection ID, crop image, and question."""
    raw = f"{selection_id}|{crop_sha256}|{question}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest().upper()


class CropReviewSession:
    """Tracks one ephemeral Ask-mode crop, single-payload consent, and Cancel."""

    def __init__(self) -> None:
        self.payload: CropPayload | None = None
        self.approved = False
        self._last_source_id: str | None = None
        self._last_monitor_id: str | None = None

    def prepare_crop(
        self,
        source_image: QImage,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        selection_id: str,
        source_id: str = "sample_chart",
        monitor_id: str = "primary",
        dpi_scale: float = 1.0,
        question: str = "",
    ) -> tuple[CropPayload | None, str]:
        bounds, reason = clip_and_normalize_rect(
            x1,
            y1,
            x2,
            y2,
            source_width=source_image.width(),
            source_height=source_image.height(),
            dpi_scale=dpi_scale,
        )
        if bounds is None:
            self.cancel()
            return None, reason

        png_bytes, cw, ch, sha = crop_qimage_to_png(source_image, bounds)
        meta = SelectionMetadata(
            selection_id=selection_id,
            source_id=source_id,
            monitor_id=monitor_id,
            dpi_scale=float(dpi_scale),
            bounds=bounds,
            includes_full_desktop=False,
            includes_webcam=False,
            includes_audio=False,
        )
        self.payload = CropPayload(
            selection=meta,
            crop_png_bytes=png_bytes,
            crop_width=cw,
            crop_height=ch,
            crop_sha256=sha,
            question=question,
            approved_digest=None,
        )
        self.approved = False
        self._last_source_id = source_id
        self._last_monitor_id = monitor_id
        return self.payload, "ok"

    def update_question(self, new_question: str) -> None:
        """Any edit to the question immediately invalidates prior approval."""
        if self.payload is None:
            return
        if new_question != self.payload.question:
            self.payload = replace(self.payload, question=new_question, approved_digest=None)
            self.approved = False

    def notify_context_changed(self, source_id: str, monitor_id: str) -> bool:
        """Discard crop and revoke consent if source window or monitor changed."""
        if self.payload is None:
            return False
        if source_id != self._last_source_id or monitor_id != self._last_monitor_id:
            self.cancel()
            return True
        return False

    def approve(self) -> bool:
        """Record explicit user consent strictly for the current crop + question."""
        if self.payload is None or not self.payload.question.strip():
            self.approved = False
            return False
        digest = compute_payload_digest(
            self.payload.selection.selection_id,
            self.payload.crop_sha256,
            self.payload.question,
        )
        self.payload = replace(self.payload, approved_digest=digest)
        self.approved = True
        return True

    def can_send_once(self) -> tuple[bool, str]:
        if self.payload is None:
            return False, "no_crop_selected"
        sel = self.payload.selection
        if sel.includes_full_desktop or sel.includes_webcam or sel.includes_audio:
            return False, "disallowed_media_included"
        if not self.payload.question.strip():
            return False, "empty_question"
        if not self.approved or not self.payload.approved_digest:
            return False, "consent_required"
        expected = compute_payload_digest(
            sel.selection_id,
            self.payload.crop_sha256,
            self.payload.question,
        )
        if expected != self.payload.approved_digest:
            self.approved = False
            return False, "payload_modified_after_approval"
        return True, "approved"

    def consume_send_once(self) -> tuple[bool, CropPayload | None, str]:
        """Consume consent exactly once and clear local payload immediately."""
        ok, reason = self.can_send_once()
        if not ok:
            return False, None, reason
        payload = self.payload
        self.cancel()
        return True, payload, "ok"

    def cancel(self) -> None:
        """Discard crop bytes, metadata, question, and approval (zero requests)."""
        self.payload = None
        self.approved = False
        self._last_source_id = None
        self._last_monitor_id = None
