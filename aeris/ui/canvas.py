"""Shared blank Air Canvas & annotation toolbar panel (Phase 10 Part 10.4).

Reuses ``SlideOverlay``, ``PointerPenController``, and ``StrokeHistory`` so
blank-canvas drawing and per-slide annotations share the exact same stroke
data and command engine. Provides pen colour, thickness, stroke-hit-test
eraser, Undo, Redo, and confirmed Clear. Zero OS input injection.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from aeris.control.strokes import (
    DEFAULT_STROKE_COLOR,
    DEFAULT_STROKE_WIDTH_PX,
    PointerPenController,
    Stroke,
    StrokePoint,
)
from aeris.services.stroke_history import DEFAULT_ERASER_TOLERANCE, StrokeHistory
from aeris.ui.slide_overlay import SlideOverlay
from aeris.ui.theme import COLOR_BG_CAMERA, COLOR_BORDER, build_stylesheet

PEN_COLORS: tuple[tuple[str, str], ...] = (
    ("Teal", "#2DD4BF"),
    ("Amber", "#F59E0B"),
    ("White", "#F1F5F9"),
    ("Rose", "#F43F5E"),
)

PEN_WIDTHS: tuple[float, ...] = (2.0, 3.5, 6.0, 10.0)


class CanvasTool(str, Enum):
    """Exclusive Air Canvas editing tool."""

    PEN = "pen"
    ERASER = "eraser"


class _InteractiveCanvasSurface(QFrame):
    """Local dark drawing surface embedding a SlideOverlay."""

    def __init__(
        self,
        overlay: SlideOverlay,
        on_press: Callable[[float, float], None],
        on_move: Callable[[float, float], None],
        on_release: Callable[[float, float], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.overlay = overlay
        self.overlay.setParent(self)
        self._on_press = on_press
        self._on_move = on_move
        self._on_release = on_release
        self._drawing = False
        self.setMinimumSize(420, 260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(f"background-color: {COLOR_BG_CAMERA}; border: 1px solid {COLOR_BORDER}; border-radius: 8px;")
        self.setAccessibleName("Air Canvas drawing surface")

    def _norm_pos(self, event: QMouseEvent) -> tuple[float, float]:
        pos = event.position()
        nx = max(0.0, min(1.0, pos.x() / max(1.0, float(self.width() - 1))))
        ny = max(0.0, min(1.0, pos.y() / max(1.0, float(self.height() - 1))))
        return nx, ny

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.overlay.setGeometry(self.rect())

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drawing = True
            nx, ny = self._norm_pos(event)
            self._on_press(nx, ny)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drawing and event.buttons() & Qt.MouseButton.LeftButton:
            nx, ny = self._norm_pos(event)
            self._on_move(nx, ny)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drawing:
            self._drawing = False
            nx, ny = self._norm_pos(event)
            self._on_release(nx, ny)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class AirCanvasPanel(QFrame):
    """Blank Air Canvas reusing StrokeHistory and SlideOverlay (local only)."""

    document_changed = Signal(str)

    def __init__(
        self,
        *,
        document_id: str = "blank_canvas",
        history: StrokeHistory | None = None,
        confirm_clear_fn: Callable[[], bool] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.document_id = str(document_id)
        self.history = history if history is not None else StrokeHistory()
        self.pen = PointerPenController(
            stroke_color=DEFAULT_STROKE_COLOR,
            stroke_width_px=DEFAULT_STROKE_WIDTH_PX,
        )
        self._confirm_clear_fn = confirm_clear_fn
        self.active_tool = CanvasTool.PEN
        self._mouse_seq = 0
        self._epoch = 1
        self.eraser_tolerance = DEFAULT_ERASER_TOLERANCE

        self.setObjectName("PageCard")
        self.setAccessibleName("AERIS Air Canvas Panel")
        self.setStyleSheet(build_stylesheet())
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.color_buttons: dict[str, QPushButton] = {}
        self._build_ui()
        self._sync_overlay()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(10)

        bar = QHBoxLayout()
        bar.setSpacing(8)

        self.pen_btn = QPushButton("Pen", self)
        self.pen_btn.setCheckable(True)
        self.pen_btn.setChecked(True)
        self.pen_btn.setProperty("class", "nav-button")
        self.pen_btn.setAccessibleName("Select pen drawing tool")
        self.pen_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.pen_btn.clicked.connect(lambda: self.set_tool(CanvasTool.PEN))
        bar.addWidget(self.pen_btn)

        self.eraser_btn = QPushButton("Eraser", self)
        self.eraser_btn.setCheckable(True)
        self.eraser_btn.setProperty("class", "nav-button")
        self.eraser_btn.setAccessibleName("Select stroke eraser tool")
        self.eraser_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.eraser_btn.clicked.connect(lambda: self.set_tool(CanvasTool.ERASER))
        bar.addWidget(self.eraser_btn)

        for name, hex_color in PEN_COLORS:
            btn = QPushButton(name, self)
            btn.setAccessibleName(f"Set pen colour {name}")
            btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            btn.setProperty("class", "nav-button")
            btn.setStyleSheet(f"border-bottom: 3px solid {hex_color}; padding: 6px 10px;")
            btn.clicked.connect(lambda _checked=False, c=hex_color, n=name: self.set_pen_color(c, n))
            bar.addWidget(btn)
            self.color_buttons[hex_color] = btn

        self.width_combo = QComboBox(self)
        self.width_combo.setObjectName("CameraCombo")
        self.width_combo.setAccessibleName("Select pen thickness")
        for w in PEN_WIDTHS:
            self.width_combo.addItem(f"{w:g} px", w)
        self.width_combo.setCurrentIndex(1)  # 3.5 px default
        self.width_combo.currentIndexChanged.connect(self._on_width_changed)
        bar.addWidget(self.width_combo)

        bar.addStretch(1)

        self.undo_btn = QPushButton("Undo", self)
        self.undo_btn.setObjectName("SecondaryButton")
        self.undo_btn.setAccessibleName("Undo last canvas edit")
        self.undo_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.undo_btn.clicked.connect(self.undo)
        bar.addWidget(self.undo_btn)

        self.redo_btn = QPushButton("Redo", self)
        self.redo_btn.setObjectName("SecondaryButton")
        self.redo_btn.setAccessibleName("Redo last undone canvas edit")
        self.redo_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.redo_btn.clicked.connect(self.redo)
        bar.addWidget(self.redo_btn)

        self.clear_btn = QPushButton("Clear", self)
        self.clear_btn.setObjectName("StopButton")
        self.clear_btn.setAccessibleName("Clear all strokes with confirmation")
        self.clear_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.clear_btn.clicked.connect(self.request_clear)
        bar.addWidget(self.clear_btn)

        outer.addLayout(bar)

        self.overlay = SlideOverlay()
        self.surface = _InteractiveCanvasSurface(
            overlay=self.overlay,
            on_press=self._handle_press,
            on_move=self._handle_move,
            on_release=self._handle_release,
            parent=self,
        )
        outer.addWidget(self.surface, 1)

        self.status_label = QLabel(f"Document: {self.document_id} | Tool: Pen | Strokes: 0", self)
        self.status_label.setObjectName("StatusKey")
        self.status_label.setAccessibleName("Canvas status feedback")
        outer.addWidget(self.status_label)

    def _on_width_changed(self) -> None:
        val = self.width_combo.currentData()
        if isinstance(val, (int, float)):
            self.set_pen_width(float(val))

    def set_tool(self, tool: CanvasTool) -> None:
        self.cancel_active_input("mode_switch")
        self.active_tool = tool
        self.pen_btn.setChecked(tool is CanvasTool.PEN)
        self.eraser_btn.setChecked(tool is CanvasTool.ERASER)
        self._update_status(f"Switched tool to {tool.value.title()}.")

    def set_pen_color(self, hex_color: str, name: str = "") -> None:
        self.pen.stroke_color = hex_color
        self._update_status(f"Pen colour: {name or hex_color}.")

    def set_pen_width(self, width_px: float) -> None:
        self.pen.stroke_width_px = max(1.0, float(width_px))
        self._update_status(f"Pen width: {self.pen.stroke_width_px:g} px.")

    def set_document_id(self, document_id: str) -> None:
        self.cancel_active_input("document_changed")
        self.document_id = str(document_id)
        self._sync_overlay()
        self._update_status(f"Opened document: {self.document_id}.")

    def strokes(self) -> tuple[Stroke, ...]:
        return self.history.strokes(self.document_id)

    def add_stroke(self, stroke: Stroke) -> None:
        self.history.add_stroke(self.document_id, stroke)
        self._sync_overlay()
        self._update_status(f"Added stroke {stroke.stroke_id}.")
        self.document_changed.emit(self.document_id)

    def erase_at(self, x: float, y: float) -> Stroke | None:
        removed = self.history.erase_at(self.document_id, x, y, tolerance=self.eraser_tolerance)
        self._sync_overlay()
        if removed is not None:
            self._update_status(f"Erased stroke {removed.stroke_id}.")
            self.document_changed.emit(self.document_id)
        else:
            self._update_status("Eraser missed — no stroke within tolerance.")
        return removed

    def undo(self) -> bool:
        self.cancel_active_input("undo")
        ok = self.history.undo(self.document_id)
        self._sync_overlay()
        self._update_status("Undo applied." if ok else "Nothing to undo.")
        if ok:
            self.document_changed.emit(self.document_id)
        return ok

    def redo(self) -> bool:
        self.cancel_active_input("redo")
        ok = self.history.redo(self.document_id)
        self._sync_overlay()
        self._update_status("Redo applied." if ok else "Nothing to redo.")
        if ok:
            self.document_changed.emit(self.document_id)
        return ok

    def _default_confirm_clear(self) -> bool:
        choice = QMessageBox.question(
            self,
            "Clear Canvas",
            f"Clear all strokes from '{self.document_id}'? (You can still Undo afterwards.)",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return choice == QMessageBox.StandardButton.Yes

    def request_clear(self) -> bool:
        """Ask for explicit confirmation before clearing all strokes."""
        self.cancel_active_input("clear_requested")
        if not self.strokes():
            self._update_status("Canvas already empty.")
            return False
        confirm = self._confirm_clear_fn if self._confirm_clear_fn is not None else self._default_confirm_clear
        if not confirm():
            self._update_status("Clear cancelled — strokes kept.")
            return False
        cleared = self.history.clear(self.document_id)
        self._sync_overlay()
        self._update_status("Cleared all strokes (Undo available)." if cleared else "Canvas already empty.")
        if cleared:
            self.document_changed.emit(self.document_id)
        return cleared

    def cancel_active_input(self, reason: str = "cancelled") -> None:
        done = self.pen.finish_active_stroke(reason=reason, require_open=False)
        if done is not None and len(done.points) >= 1:
            self.history.add_stroke(self.document_id, done)
        self._sync_overlay()

    def _handle_press(self, nx: float, ny: float) -> None:
        if self.active_tool is CanvasTool.ERASER:
            self.erase_at(nx, ny)
            return
        self._mouse_seq += 1
        self.pen.update(
            tool="draw",
            slide_id=self.document_id,
            pointer_xy=(nx, ny),
            pinch_active=True,
            epoch=self._epoch,
            sequence=self._mouse_seq,
        )
        self._sync_overlay()

    def _handle_move(self, nx: float, ny: float) -> None:
        if self.active_tool is CanvasTool.ERASER:
            self.erase_at(nx, ny)
            return
        self._mouse_seq += 1
        self.pen.update(
            tool="draw",
            slide_id=self.document_id,
            pointer_xy=(nx, ny),
            pinch_active=True,
            epoch=self._epoch,
            sequence=self._mouse_seq,
        )
        self._sync_overlay()

    def _handle_release(self, nx: float, ny: float) -> None:
        if self.active_tool is CanvasTool.ERASER:
            return
        self._mouse_seq += 1
        res = self.pen.update(
            tool="draw",
            slide_id=self.document_id,
            pointer_xy=(nx, ny),
            pinch_active=False,
            epoch=self._epoch,
            sequence=self._mouse_seq,
        )
        if res.completed_stroke is not None:
            self.history.add_stroke(self.document_id, res.completed_stroke)
            self.document_changed.emit(self.document_id)
        self._sync_overlay()
        self._update_status("Stroke added.")

    def _sync_overlay(self) -> None:
        self.overlay.set_state(
            strokes=self.history.strokes(self.document_id),
            active_points=self.pen.active_stroke_points(),
            active_color=self.pen.stroke_color,
            active_width_px=self.pen.stroke_width_px,
        )
        self.undo_btn.setEnabled(self.history.can_undo(self.document_id))
        self.redo_btn.setEnabled(self.history.can_redo(self.document_id))

    def _update_status(self, msg: str) -> None:
        count = len(self.history.strokes(self.document_id))
        self.status_label.setText(
            f"Document: {self.document_id} | Tool: {self.active_tool.value.title()} | Strokes: {count} | {msg}"
        )
