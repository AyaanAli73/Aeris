"""Offline local slide viewer with exclusive Slides/Point/Draw modes (Part 10.1).

Design rules:
- Zero PowerPoint dependency; loads original local JSON slides from
  ``aeris/assets/slides/`` (supports frozen ``_MEIPASS`` bundles too).
- Starts **Paused**; original slides remain immutable/unchanged.
- Exclusive gesture ownership across ``Slides``, ``Point``, and ``Draw``:
  every tool switch clears any pending gesture and increments ``mode_generation``
  so no in-flight gesture can ever cross a mode boundary.
- Supports both physical toolbar clicks and internal dwell switching (reusing
  ``DwellSelector``) so users can switch modes without a physical mouse.
- Zero OS input injection and zero network calls.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from aeris.control.dwell import DEFAULT_DWELL_INTERVAL_S, DwellResult, DwellSelector, SelectionMethod
from aeris.control.session import SessionMode
from aeris.control.swipe import SwipeDetector, SwipeDirection, SwipeResult
from aeris.services.stroke_history import StrokeHistory
from aeris.ui.theme import (
    COLOR_ACCENT_TEAL,
    COLOR_BG_CAMERA,
    COLOR_BG_CARD,
    COLOR_BORDER,
    COLOR_STATE_ON,
    COLOR_STATE_PAUSED,
    COLOR_STOP_BG,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    build_stylesheet,
)


class SlideTool(str, Enum):
    """Exclusive slide-viewer interaction modes."""

    SLIDES = "slides"
    POINT = "point"
    DRAW = "draw"


@dataclass(frozen=True)
class SlideContent:
    """Immutable original local slide payload."""

    slide_id: str
    title: str
    subtitle: str
    bullets: tuple[str, ...]
    accent: str = COLOR_ACCENT_TEAL


def resolve_slides_dir(base_dir: Path | None = None) -> Path:
    """Resolve ``aeris/assets/slides`` independently of the working directory."""
    if base_dir is not None:
        return Path(base_dir).resolve()
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass is not None:
            return (Path(meipass) / "aeris" / "assets" / "slides").resolve()
    package_root = Path(__file__).resolve().parents[1]
    return (package_root / "assets" / "slides").resolve()


def load_local_slides(slides_dir: Path | None = None) -> tuple[SlideContent, ...]:
    """Load and validate local JSON slides in deterministic filename order."""
    directory = resolve_slides_dir(slides_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Slides directory not found: {directory}")

    paths = sorted(directory.glob("slide_*.json"))
    if not paths:
        raise FileNotFoundError(f"No local slide_*.json files found in: {directory}")

    loaded: list[SlideContent] = []
    for path in paths:
        raw = json.loads(path.read_text(encoding="utf-8"))
        bullets = tuple(str(b) for b in raw.get("bullets", ()))
        loaded.append(
            SlideContent(
                slide_id=str(raw["slide_id"]),
                title=str(raw["title"]),
                subtitle=str(raw.get("subtitle", "")),
                bullets=bullets,
                accent=str(raw.get("accent", COLOR_ACCENT_TEAL)),
            )
        )
    return tuple(loaded)


class SlideViewerModel:
    """Pure state model managing slides, exclusive tool ownership & generations."""

    def __init__(self, slides: tuple[SlideContent, ...]) -> None:
        if not slides:
            raise ValueError("SlideViewerModel requires at least one slide.")
        self.slides = slides
        self.current_index = 0
        self.active_tool = SlideTool.SLIDES
        self.mode_generation = 0
        self.paused = True
        self.stopped = False
        self.pending_gesture_id: str | None = None
        self.pending_gesture_tool: SlideTool | None = None
        self.pending_gesture_generation: int | None = None

    @property
    def current_slide(self) -> SlideContent:
        return self.slides[self.current_index]

    @property
    def slide_count(self) -> int:
        return len(self.slides)

    def slide_number_text(self) -> str:
        return f"Slide {self.current_index + 1} / {len(self.slides)}"

    def clear_pending_gesture(self) -> None:
        self.pending_gesture_id = None
        self.pending_gesture_tool = None
        self.pending_gesture_generation = None

    def set_tool(self, tool: SlideTool) -> int:
        """Switch active tool, clear any pending gesture, and bump generation."""
        if not isinstance(tool, SlideTool):
            raise ValueError(f"Unsupported slide tool: {tool!r}")
        self.clear_pending_gesture()
        self.active_tool = tool
        self.mode_generation += 1
        return self.mode_generation

    def begin_gesture(self, gesture_id: str, tool: SlideTool) -> int | None:
        """Start a gesture only if ``tool`` owns input and viewer is active."""
        if self.paused or self.stopped:
            return None
        if tool is not self.active_tool:
            return None
        self.pending_gesture_id = gesture_id
        self.pending_gesture_tool = tool
        self.pending_gesture_generation = self.mode_generation
        return self.mode_generation

    def can_complete_gesture(self, gesture_id: str, generation: int, tool: SlideTool) -> bool:
        """True only if the gesture still belongs to the unchanged active mode."""
        if self.paused or self.stopped:
            return False
        return (
            self.pending_gesture_id == gesture_id
            and self.pending_gesture_tool is tool
            and self.active_tool is tool
            and self.pending_gesture_generation == generation
            and self.mode_generation == generation
        )

    def pause(self) -> None:
        self.paused = True
        self.clear_pending_gesture()
        self.mode_generation += 1

    def resume(self) -> None:
        self.stopped = False
        self.paused = False

    def stop(self) -> None:
        self.stopped = True
        self.paused = True
        self.clear_pending_gesture()
        self.mode_generation += 1

    def next_slide(self) -> int:
        if self.current_index < len(self.slides) - 1:
            self.current_index += 1
        return self.current_index

    def prev_slide(self) -> int:
        if self.current_index > 0:
            self.current_index -= 1
        return self.current_index

    def go_to_slide(self, index: int) -> int:
        self.current_index = max(0, min(len(self.slides) - 1, int(index)))
        return self.current_index


class SlideCanvas(QWidget):
    """Responsive PySide6 renderer displaying an immutable local SlideContent."""

    def __init__(self, slide: SlideContent, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._slide = slide
        self.setMinimumSize(480, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAccessibleName("Offline slide canvas")

    def set_slide(self, slide: SlideContent) -> None:
        self._slide = slide
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(COLOR_BG_CAMERA))

        # Draw centered 16:9 slide card inside the viewport.
        pad = 24.0
        avail_w = max(200.0, self.width() - 2 * pad)
        avail_h = max(140.0, self.height() - 2 * pad)
        if avail_w / avail_h > 16.0 / 9.0:
            card_h = avail_h
            card_w = card_h * (16.0 / 9.0)
        else:
            card_w = avail_w
            card_h = card_w * (9.0 / 16.0)
        left = (self.width() - card_w) / 2.0
        top = (self.height() - card_h) / 2.0
        card = QRectF(left, top, card_w, card_h)

        painter.setBrush(QColor(COLOR_BG_CARD))
        painter.setPen(QPen(QColor(COLOR_BORDER), 2.0))
        painter.drawRoundedRect(card, 12.0, 12.0)

        # Accent header bar.
        accent = QColor(self._slide.accent)
        painter.setBrush(accent)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(QRectF(left, top, card_w, 10.0), 4.0, 4.0)

        scale = card_h / 450.0
        title_font = QFont()
        title_font.setBold(True)
        title_font.setPixelSize(max(16, int(round(28 * scale))))
        painter.setFont(title_font)
        painter.setPen(QColor(COLOR_TEXT_PRIMARY))
        inner_left = left + 36.0 * scale
        inner_w = card_w - 72.0 * scale
        painter.drawText(
            QRectF(inner_left, top + 34.0 * scale, inner_w, 56.0 * scale),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap,
            self._slide.title,
        )

        sub_font = QFont()
        sub_font.setPixelSize(max(12, int(round(16 * scale))))
        painter.setFont(sub_font)
        painter.setPen(accent)
        painter.drawText(
            QRectF(inner_left, top + 96.0 * scale, inner_w, 34.0 * scale),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            self._slide.subtitle,
        )

        body_font = QFont()
        body_font.setPixelSize(max(11, int(round(17 * scale))))
        painter.setFont(body_font)
        painter.setPen(QColor(COLOR_TEXT_PRIMARY))
        y = top + 150.0 * scale
        row_h = max(24.0, 52.0 * scale)
        for bullet in self._slide.bullets:
            painter.drawText(
                QRectF(inner_left + 12.0 * scale, y, inner_w - 12.0 * scale, row_h),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap,
                f"•  {bullet}",
            )
            y += row_h

        painter.end()


class SlideViewerPanel(QFrame):
    """Offline PySide6 slide viewer with toolbar dwell switching and Pause/Stop/Exit."""

    exit_requested = Signal()
    tool_changed = Signal(str, int)  # (tool_value, mode_generation)
    slide_changed = Signal(int)  # 0-based index

    def __init__(
        self,
        slides: tuple[SlideContent, ...] | None = None,
        *,
        dwell_interval_s: float = DEFAULT_DWELL_INTERVAL_S,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.model = SlideViewerModel(slides if slides is not None else load_local_slides())
        self.toolbar_dwell = DwellSelector(interval_s=dwell_interval_s, enabled=True)
        self.swipe_detector = SwipeDetector(calibrated_width=1.0, mirrored=True)
        self.stroke_history = StrokeHistory()

        self.setObjectName("PageCard")
        self.setAccessibleName("AERIS Offline Slide Viewer")
        self.setStyleSheet(build_stylesheet())
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.tool_buttons: dict[SlideTool, QPushButton] = {}
        self._build_ui()
        self._refresh_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(10)

        # Toolbar: exclusive Slides / Point / Draw + Pause/Stop/Exit.
        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)

        for tool, label in (
            (SlideTool.SLIDES, "Slides"),
            (SlideTool.POINT, "Point"),
            (SlideTool.DRAW, "Draw"),
        ):
            btn = QPushButton(label, self)
            btn.setCheckable(True)
            btn.setProperty("class", "nav-button")
            btn.setAccessibleName(f"Switch to {label} mode")
            btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            btn.setMinimumHeight(44)
            btn.clicked.connect(lambda _checked=False, t=tool: self.select_tool(t))
            toolbar.addWidget(btn)
            self.tool_buttons[tool] = btn

        self.dwell_bar = QProgressBar(self)
        self.dwell_bar.setObjectName("ToolbarDwellBar")
        self.dwell_bar.setAccessibleName("Toolbar tool dwell progress")
        self.dwell_bar.setRange(0, 100)
        self.dwell_bar.setValue(0)
        self.dwell_bar.setFixedWidth(120)
        self.dwell_bar.setFormat("%p% tool")
        toolbar.addWidget(self.dwell_bar)

        toolbar.addStretch(1)

        self.state_label = QLabel("Paused", self)
        self.state_label.setObjectName("CameraBadge")
        self.state_label.setAccessibleName("Slide viewer state")
        toolbar.addWidget(self.state_label)

        self.pause_btn = QPushButton("Resume", self)
        self.pause_btn.setObjectName("SecondaryButton")
        self.pause_btn.setAccessibleName("Pause or Resume slide viewer")
        self.pause_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.pause_btn.clicked.connect(self._toggle_pause)
        toolbar.addWidget(self.pause_btn)

        self.stop_btn = QPushButton("Stop", self)
        self.stop_btn.setObjectName("StopButton")
        self.stop_btn.setAccessibleName("Stop slide viewer")
        self.stop_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.stop_btn.clicked.connect(self.stop_viewer)
        toolbar.addWidget(self.stop_btn)

        self.exit_btn = QPushButton("Exit", self)
        self.exit_btn.setObjectName("SecondaryButton")
        self.exit_btn.setAccessibleName("Return to dashboard")
        self.exit_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.exit_btn.clicked.connect(self.exit_viewer)
        toolbar.addWidget(self.exit_btn)

        outer.addLayout(toolbar)

        # Slide canvas.
        self.canvas = SlideCanvas(self.model.current_slide, self)
        outer.addWidget(self.canvas, 1)

        # Bottom navigation bar with prominent slide number.
        nav = QHBoxLayout()
        nav.setSpacing(12)

        self.prev_btn = QPushButton("← Previous", self)
        self.prev_btn.setObjectName("SecondaryButton")
        self.prev_btn.setAccessibleName("Previous slide")
        self.prev_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.prev_btn.setMinimumHeight(42)
        self.prev_btn.clicked.connect(self.prev_slide)
        nav.addWidget(self.prev_btn)

        nav.addStretch(1)

        self.slide_number_label = QLabel(self.model.slide_number_text(), self)
        self.slide_number_label.setObjectName("PreviewTitle")
        self.slide_number_label.setAccessibleName("Current slide number")
        nav.addWidget(self.slide_number_label)

        self.gen_label = QLabel("Tool: Slides (gen 0)", self)
        self.gen_label.setObjectName("StatusKey")
        nav.addWidget(self.gen_label)

        nav.addStretch(1)

        self.next_btn = QPushButton("Next →", self)
        self.next_btn.setObjectName("PrimaryButton")
        self.next_btn.setAccessibleName("Next slide")
        self.next_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.next_btn.setMinimumHeight(42)
        self.next_btn.clicked.connect(self.next_slide)
        nav.addWidget(self.next_btn)

        self.export_btn = QPushButton("Export PNG", self)
        self.export_btn.setObjectName("SecondaryButton")
        self.export_btn.setAccessibleName("Export slide drawing to PNG")
        self.export_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.export_btn.setMinimumHeight(42)
        self.export_btn.clicked.connect(lambda: self.export_current_slide_png())
        nav.addWidget(self.export_btn)

        outer.addLayout(nav)

        self.export_status_label = QLabel("Export: ready (original slides stay unchanged).", self)
        self.export_status_label.setObjectName("MutedNote")
        outer.addWidget(self.export_status_label)

    def _refresh_ui(self) -> None:
        for tool, btn in self.tool_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(tool is self.model.active_tool)
            btn.blockSignals(False)

        self.canvas.set_slide(self.model.current_slide)
        self.slide_number_label.setText(self.model.slide_number_text())
        self.gen_label.setText(f"Tool: {self.model.active_tool.value.title()} (gen {self.model.mode_generation})")
        self.prev_btn.setEnabled(self.model.current_index > 0)
        self.next_btn.setEnabled(self.model.current_index < self.model.slide_count - 1)

        if self.model.stopped:
            self.state_label.setText("Stopped")
            self.state_label.setStyleSheet(f"color: {COLOR_STOP_BG}; font-weight: 700;")
            self.pause_btn.setText("Resume")
        elif self.model.paused:
            self.state_label.setText("Paused")
            self.state_label.setStyleSheet(f"color: {COLOR_STATE_PAUSED}; font-weight: 700;")
            self.pause_btn.setText("Resume")
        else:
            self.state_label.setText("Active")
            self.state_label.setStyleSheet(f"color: {COLOR_STATE_ON}; font-weight: 700;")
            self.pause_btn.setText("Pause")

    def select_tool(self, tool: SlideTool) -> int:
        gen = self.model.set_tool(tool)
        self.swipe_detector.reset(mode_generation=gen)
        self.dwell_bar.setValue(0)
        self._refresh_ui()
        self.tool_changed.emit(tool.value, gen)
        return gen

    def handle_swipe_frame(
        self,
        hand_x: float | None,
        hand_y: float | None,
        *,
        timestamp_s: float,
        epoch: int,
        sequence: int,
        open_hand: bool = True,
        lock_valid: bool = True,
        calibrated_width: float | None = None,
    ) -> SwipeResult:
        """Route horizontal swipes strictly in active Slides mode (clamped)."""
        if self.model.paused or self.model.stopped:
            self.swipe_detector.reset(epoch=epoch, mode_generation=self.model.mode_generation)
            return SwipeResult(SwipeDirection.NONE, False, 0.0, 0.0, "blocked", "viewer_paused_or_stopped")

        res = self.swipe_detector.update(
            hand_x=hand_x,
            hand_y=hand_y,
            timestamp_s=timestamp_s,
            epoch=epoch,
            sequence=sequence,
            mode_generation=self.model.mode_generation,
            active_tool=self.model.active_tool.value,
            open_hand=open_hand,
            lock_valid=lock_valid,
            calibrated_width=calibrated_width,
        )
        if res.triggered and self.model.active_tool is SlideTool.SLIDES:
            if res.direction is SwipeDirection.LEFT:
                self.next_slide()
            elif res.direction is SwipeDirection.RIGHT:
                self.prev_slide()
        return res

    def update_toolbar_dwell(
        self,
        hovered_tool: SlideTool | None,
        *,
        timestamp_s: float,
        epoch: int,
        sequence: int,
        lock_valid: bool = True,
    ) -> DwellResult:
        """Allow touchless toolbar switching without a physical mouse."""
        res = self.toolbar_dwell.update(
            hovered_key_id=hovered_tool.value if hovered_tool is not None else None,
            timestamp_s=timestamp_s,
            epoch=epoch,
            sequence=sequence,
            layout_version=self.model.mode_generation,
            mode=SessionMode.KEYBOARD,  # internal dwell selector gate
            selection_method=SelectionMethod.DWELL,
            lock_valid=lock_valid,
        )
        self.dwell_bar.setValue(int(round(res.progress * 100)))
        if res.committed_key_id is not None:
            self.select_tool(SlideTool(res.committed_key_id))
        return res

    def next_slide(self) -> int:
        idx = self.model.next_slide()
        self._refresh_ui()
        self.slide_changed.emit(idx)
        return idx

    def prev_slide(self) -> int:
        idx = self.model.prev_slide()
        self._refresh_ui()
        self.slide_changed.emit(idx)
        return idx

    def _toggle_pause(self) -> None:
        if self.model.paused or self.model.stopped:
            self.model.resume()
        else:
            self.model.pause()
        self.swipe_detector.reset(mode_generation=self.model.mode_generation)
        self.toolbar_dwell.cancel("paused_or_resumed")
        self.dwell_bar.setValue(0)
        self._refresh_ui()

    def stop_viewer(self) -> None:
        self.model.stop()
        self.swipe_detector.reset(mode_generation=self.model.mode_generation)
        self.toolbar_dwell.cancel("stopped")
        self.dwell_bar.setValue(0)
        self._refresh_ui()

    def exit_viewer(self) -> None:
        self.stop_viewer()
        self.exit_requested.emit()

    def export_current_slide_png(
        self,
        *,
        pick_path_fn: Callable[[], str | Path | None] | None = None,
        confirm_overwrite_fn: Callable[[Path], bool] | None = None,
        width: int = 1280,
        height: int = 720,
    ):
        """Export current slide + its annotations to a separate PNG file."""
        from aeris.services.canvas_export import export_drawing_to_png

        slide = self.model.current_slide
        if pick_path_fn is not None:
            chosen = pick_path_fn()
        else:
            raw, _filter = QFileDialog.getSaveFileName(
                self,
                "Export Slide Drawing as PNG",
                f"{slide.slide_id}_annotated.png",
                "PNG Images (*.png)",
            )
            chosen = raw or None

        if not chosen:
            self.export_status_label.setText("Export cancelled — strokes kept.")
            return None

        def _default_confirm(path: Path) -> bool:
            btn = QMessageBox.question(
                self,
                "Replace Existing File?",
                f"'{path.name}' already exists. Replace it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            return btn == QMessageBox.StandardButton.Yes

        res = export_drawing_to_png(
            chosen,
            self.stroke_history.strokes(slide.slide_id),
            width=width,
            height=height,
            slide=slide,
            confirm_overwrite=confirm_overwrite_fn or _default_confirm,
        )
        if res.ok:
            self.export_status_label.setText(f"Exported PNG ({res.width}×{res.height}) to {res.output_path.name}.")  # type: ignore[union-attr]
        else:
            self.export_status_label.setText(f"Export blocked ({res.reason}) — strokes kept.")
        return res
