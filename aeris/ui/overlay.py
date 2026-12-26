"""Compact movable status and internal Resume overlay (Phase 7 Part 7.5).

Displays:
- Current session mode and control state (colour always paired with text)
- Guidance text (shows ``"Face the band towards the camera."`` on ``Lost`` and
  ``"Manual restart required."`` on ``Stopped``)
- Large dedicated internal **Resume** target with visible ``0-100%`` dwell
  progress bar (never interpreted as a desktop click)
- Current session epoch for transparent diagnostics
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from aeris.control.resume import (
    LOST_GUIDANCE_MESSAGE,
    PAUSED_GUIDANCE_MESSAGE,
    READY_RESUME_MESSAGE,
    SEARCHING_GUIDANCE_MESSAGE,
    STOPPED_GUIDANCE_MESSAGE,
    ACTIVE_CONTROL_MESSAGE,
    ResumeSnapshot,
)
from aeris.control.session import SessionMode, SessionState
from aeris.ui.theme import (
    COLOR_ACCENT_TEAL,
    COLOR_BG_CARD,
    COLOR_BORDER,
    COLOR_STATE_OFF,
    COLOR_STATE_ON,
    COLOR_STATE_PAUSED,
    COLOR_STOP_BG,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    FONT_FAMILY,
    build_stylesheet,
)

_STATE_COLORS: dict[SessionState, str] = {
    SessionState.PAUSED: COLOR_STATE_PAUSED,
    SessionState.SEARCHING: COLOR_STATE_OFF,
    SessionState.READY: COLOR_ACCENT_TEAL,
    SessionState.ACTIVE: COLOR_STATE_ON,
    SessionState.LOST: COLOR_STATE_PAUSED,
    SessionState.STOPPED: COLOR_STOP_BG,
}

_STATE_GUIDANCE: dict[SessionState, str] = {
    SessionState.PAUSED: PAUSED_GUIDANCE_MESSAGE,
    SessionState.SEARCHING: SEARCHING_GUIDANCE_MESSAGE,
    SessionState.READY: READY_RESUME_MESSAGE,
    SessionState.ACTIVE: ACTIVE_CONTROL_MESSAGE,
    SessionState.LOST: LOST_GUIDANCE_MESSAGE,
    SessionState.STOPPED: STOPPED_GUIDANCE_MESSAGE,
}


class PauseProgressRing(QWidget):
    """Circular progress ring displayed during open-palm pause dwell (0..1)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PauseProgressRing")
        self.setFixedSize(44, 44)
        self._progress = 0.0
        self.setAccessibleName("Open-palm pause progress ring")

    def progress(self) -> float:
        return self._progress

    def set_progress(self, progress: float) -> None:
        clamped = max(0.0, min(1.0, float(progress)))
        if clamped != self._progress:
            self._progress = clamped
            self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(5.0, 5.0, self.width() - 10.0, self.height() - 10.0)

        # Track ring.
        painter.setPen(QPen(QColor(COLOR_BORDER), 4.0))
        painter.drawEllipse(rect)

        # Progress arc (1/16th degree units, starting at 12 o'clock clockwise).
        if self._progress > 0.0:
            span_angle = int(round(-self._progress * 360.0 * 16.0))
            painter.setPen(QPen(QColor(COLOR_STATE_PAUSED), 4.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawArc(rect, 90 * 16, span_angle)

        pct = int(round(self._progress * 100))
        painter.setPen(QColor(COLOR_TEXT_PRIMARY))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, f"{pct}%")
        painter.end()


class ResumeOverlay(QFrame):
    """Movable high-contrast status strip with dedicated internal Resume target."""

    resume_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ResumeOverlay")
        self.setMinimumWidth(280)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self._drag_offset: QPoint | None = None

        self.setStyleSheet(
            f"""
            QFrame#ResumeOverlay {{
                background-color: {COLOR_BG_CARD};
                border: 1px solid {COLOR_BORDER};
                border-radius: 10px;
                color: {COLOR_TEXT_PRIMARY};
                font-family: {FONT_FAMILY};
            }}
            QPushButton#ResumeTarget {{
                background-color: {COLOR_ACCENT_TEAL};
                color: #042F2E;
                border: 2px solid transparent;
                border-radius: 8px;
                font-size: 15px;
                font-weight: 700;
                min-height: 56px;
                padding: 8px 16px;
            }}
            QPushButton#ResumeTarget:disabled {{
                background-color: #24303C;
                color: {COLOR_TEXT_SECONDARY};
                border: 1px solid {COLOR_BORDER};
            }}
            QPushButton#ResumeTarget:focus {{
                border: 2px solid {COLOR_TEXT_PRIMARY};
            }}
            QProgressBar#ResumeDwellBar {{
                background-color: #0F1419;
                border: 1px solid {COLOR_BORDER};
                border-radius: 5px;
                height: 12px;
                text-align: center;
                color: {COLOR_TEXT_PRIMARY};
                font-size: 10px;
            }}
            QProgressBar#ResumeDwellBar::chunk {{
                background-color: {COLOR_ACCENT_TEAL};
                border-radius: 4px;
            }}
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(8)
        self.mode_label = QLabel("Mode: Practice", self)
        self.mode_label.setObjectName("OverlayModeLabel")
        self.mode_label.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-weight: 600;")
        header.addWidget(self.mode_label)
        header.addStretch(1)
        self.epoch_label = QLabel("Epoch: 0", self)
        self.epoch_label.setObjectName("OverlayEpochLabel")
        self.epoch_label.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-size: 11px;")
        header.addWidget(self.epoch_label)
        root.addLayout(header)

        self.state_label = QLabel("State: Paused", self)
        self.state_label.setObjectName("OverlayStateLabel")
        self.state_label.setStyleSheet(
            f"color: {_STATE_COLORS[SessionState.PAUSED]}; font-size: 16px; font-weight: 700;"
        )
        root.addWidget(self.state_label)

        self.guidance_label = QLabel(PAUSED_GUIDANCE_MESSAGE, self)
        self.guidance_label.setObjectName("OverlayGuidanceLabel")
        self.guidance_label.setWordWrap(True)
        self.guidance_label.setStyleSheet(f"color: {COLOR_TEXT_PRIMARY}; font-size: 12px;")
        root.addWidget(self.guidance_label)

        self.desktop_warning_label = QLabel("", self)
        self.desktop_warning_label.setObjectName("OverlayDesktopWarningLabel")
        self.desktop_warning_label.setWordWrap(True)
        self.desktop_warning_label.setStyleSheet(
            f"color: {COLOR_STATE_PAUSED}; font-size: 11px; font-weight: 600;"
        )
        self.desktop_warning_label.hide()
        root.addWidget(self.desktop_warning_label)

        self.resume_target = QPushButton("Resume Control (Internal)", self)
        self.resume_target.setObjectName("ResumeTarget")
        self.resume_target.setAccessibleName("Resume control target")
        self.resume_target.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.resume_target.setEnabled(False)
        self.resume_target.clicked.connect(self.resume_requested.emit)
        root.addWidget(self.resume_target)

        self.dwell_progress_bar = QProgressBar(self)
        self.dwell_progress_bar.setObjectName("ResumeDwellBar")
        self.dwell_progress_bar.setRange(0, 100)
        self.dwell_progress_bar.setValue(0)
        self.dwell_progress_bar.setFormat("%p% dwell")
        root.addWidget(self.dwell_progress_bar)

        pause_row = QHBoxLayout()
        pause_row.setSpacing(8)
        self.pause_ring = PauseProgressRing(self)
        pause_row.addWidget(self.pause_ring)
        self.pause_status_label = QLabel("Open-palm pause: idle", self)
        self.pause_status_label.setObjectName("OverlayPauseStatusLabel")
        self.pause_status_label.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-size: 11px;")
        pause_row.addWidget(self.pause_status_label, 1)
        root.addLayout(pause_row)

        self.note_label = QLabel("Resume dwell never sends a desktop click.", self)
        self.note_label.setObjectName("OverlayNoteLabel")
        self.note_label.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-size: 11px;")
        root.addWidget(self.note_label)

    def _set_state_text_and_color(self, state: SessionState) -> None:
        color = _STATE_COLORS.get(state, COLOR_TEXT_PRIMARY)
        self.state_label.setText(f"State: {state.value}")
        self.state_label.setStyleSheet(f"color: {color}; font-size: 16px; font-weight: 700;")

    def apply_session_state(
        self,
        state: SessionState,
        *,
        mode: SessionMode = SessionMode.PRACTICE,
        epoch: int = 0,
    ) -> None:
        """Update labels directly from session state (zero dwell in progress)."""
        self.mode_label.setText(f"Mode: {mode.value.title()}")
        self.epoch_label.setText(f"Epoch: {epoch}")
        self._set_state_text_and_color(state)
        self.guidance_label.setText(_STATE_GUIDANCE.get(state, PAUSED_GUIDANCE_MESSAGE))
        self.dwell_progress_bar.setValue(0)
        self.resume_target.setEnabled(state is SessionState.READY)

    def apply_snapshot(
        self,
        snapshot: ResumeSnapshot,
        *,
        mode: SessionMode = SessionMode.PRACTICE,
    ) -> None:
        """Update overlay state, guidance, dwell progress, and button enablement."""
        self.mode_label.setText(f"Mode: {mode.value.title()}")
        self.epoch_label.setText(f"Epoch: {snapshot.epoch}")
        self._set_state_text_and_color(snapshot.session_state)
        self.guidance_label.setText(snapshot.guidance)
        pct = int(round(max(0.0, min(1.0, snapshot.dwell_progress)) * 100))
        self.dwell_progress_bar.setValue(pct)
        self.resume_target.setEnabled(
            snapshot.session_state is SessionState.READY and snapshot.can_resume
        )

    def set_desktop_warning(self, reason: str | None) -> None:
        """Show or hide warning when desktop output stays disabled."""
        if not reason:
            self.desktop_warning_label.setText("")
            self.desktop_warning_label.hide()
            return
        self.desktop_warning_label.setText(f"Desktop output disabled: {reason}")
        self.desktop_warning_label.show()

    def set_pause_progress(self, progress: float, *, paused: bool = False) -> None:
        """Update open-palm pause progress ring and non-colour status text."""
        self.pause_ring.set_progress(progress)
        if paused:
            self.pause_status_label.setText("Open-palm pause: PAUSED")
        elif progress > 0.0:
            pct = int(round(max(0.0, min(1.0, progress)) * 100))
            self.pause_status_label.setText(f"Hold open palm to pause… {pct}%")
        else:
            self.pause_status_label.setText("Open-palm pause: idle")

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_offset = None
        super().mouseReleaseEvent(event)


def sanitize_action_label(raw: str | None, *, max_len: int = 44) -> str:
    """Keep last-action strip text concise and free of private draft/path content."""
    if not raw:
        return "None"
    cleaned = "".join(ch for ch in str(raw) if ch.isprintable()).strip()
    if not cleaned:
        return "None"
    lower = cleaned.lower()
    if any(tok in lower for tok in ("draft:", "key=", "sk-", "aiza", "c:\\", "users\\", "token")):
        return "Action hidden (privacy)"
    if len(cleaned) > max_len:
        return cleaned[: max_len - 1] + "…"
    return cleaned


def clamp_strip_position(
    pos: QPoint,
    strip_size: tuple[int, int],
    bounds: QRect,
) -> QPoint:
    """Clamp top-left strip coordinates strictly inside ``bounds``."""
    w, h = max(1, int(strip_size[0])), max(1, int(strip_size[1]))
    max_x = max(bounds.left(), bounds.right() - w + 1)
    max_y = max(bounds.top(), bounds.bottom() - h + 1)
    x = max(bounds.left(), min(max_x, pos.x()))
    y = max(bounds.top(), min(max_y, pos.y()))
    return QPoint(x, y)


_STATE_TEXT_BADGES: dict[SessionState, str] = {
    SessionState.PAUSED: "[PAUSED] Paused",
    SessionState.SEARCHING: "[SEARCH] Searching",
    SessionState.READY: "[READY] Ready",
    SessionState.ACTIVE: "[ACTIVE] Active",
    SessionState.LOST: "[LOST] Lost",
    SessionState.STOPPED: "[STOPPED] Stopped",
}


class StatusStripOverlay(QFrame):
    """Compact movable top-level status strip visible when main window is minimised."""

    stop_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("StatusStripOverlay")
        self.setAccessibleName("AERIS movable status strip")
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setMinimumWidth(360)
        self.setMaximumHeight(92)
        self.setStyleSheet(build_stylesheet())
        self._drag_offset: QPoint | None = None
        self._current_state = SessionState.PAUSED
        self._is_stale = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.setSpacing(4)

        top = QHBoxLayout()
        top.setSpacing(8)

        self.mode_label = QLabel("Mode: Practice", self)
        self.mode_label.setObjectName("OverlayModeLabel")
        self.mode_label.setAccessibleName("Current control mode")
        top.addWidget(self.mode_label)

        self.state_label = QLabel(_STATE_TEXT_BADGES[SessionState.PAUSED], self)
        self.state_label.setObjectName("StripStateBadge")
        self.state_label.setAccessibleName("Current control state badge")
        top.addWidget(self.state_label)

        self.last_action_label = QLabel("Last: None", self)
        self.last_action_label.setObjectName("StripLastActionLabel")
        self.last_action_label.setAccessibleName("Last accepted action")
        self.last_action_label.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-size: 12px;")
        top.addWidget(self.last_action_label, 1)

        self.stop_btn = QPushButton("Stop", self)
        self.stop_btn.setObjectName("StripStopButton")
        self.stop_btn.setAccessibleName("Stop AERIS control immediately")
        self.stop_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.stop_btn.clicked.connect(self.stop_requested.emit)
        top.addWidget(self.stop_btn)
        outer.addLayout(top)

        self.guidance_label = QLabel(PAUSED_GUIDANCE_MESSAGE, self)
        self.guidance_label.setObjectName("StripGuidanceLabel")
        self.guidance_label.setAccessibleName("Control recovery guidance")
        self.guidance_label.setStyleSheet(f"color: {COLOR_TEXT_PRIMARY}; font-size: 11px;")
        self.guidance_label.setWordWrap(True)
        outer.addWidget(self.guidance_label)

        self.update_status(
            SessionState.PAUSED,
            mode=SessionMode.PRACTICE,
            last_action=None,
        )

    @property
    def shows_active_green(self) -> bool:
        """True ONLY when control is genuinely ACTIVE and NOT stale."""
        return (
            self._current_state is SessionState.ACTIVE
            and not self._is_stale
            and "[ACTIVE]" in self.state_label.text()
        )

    def update_status(
        self,
        state: SessionState,
        *,
        mode: SessionMode = SessionMode.PRACTICE,
        last_action: str | None = None,
        reason: str | None = None,
        stale: bool = False,
    ) -> None:
        """Update strip pairing semantic colour with explicit text badge."""
        self._current_state = state
        self._is_stale = bool(stale)
        self.mode_label.setText(f"Mode: {mode.value.replace('_', ' ').title()}")
        self.last_action_label.setText(f"Last: {sanitize_action_label(last_action)}")

        if stale and state in (SessionState.ACTIVE, SessionState.READY, SessionState.SEARCHING):
            color = COLOR_STATE_PAUSED
            badge_text = "[STALE] Stale"
            guidance = "Camera stream stalled — wait for recovery or press Stop."
        else:
            color = _STATE_COLORS.get(state, COLOR_STATE_OFF)
            badge_text = _STATE_TEXT_BADGES.get(state, f"[{state.value.upper()}] {state.value}")
            if state is SessionState.LOST:
                guidance = LOST_GUIDANCE_MESSAGE
                if reason:
                    guidance = f"{LOST_GUIDANCE_MESSAGE} ({sanitize_action_label(reason, max_len=28)})"
            else:
                guidance = _STATE_GUIDANCE.get(state, PAUSED_GUIDANCE_MESSAGE)

        self.state_label.setText(badge_text)
        fg = "#042F2E" if color in (COLOR_ACCENT_TEAL, COLOR_STATE_ON, COLOR_STATE_PAUSED) else "#FFFFFF"
        self.state_label.setStyleSheet(
            f"background-color: {color}; color: {fg}; border-radius: 6px; padding: 3px 8px; font-weight: 700;"
        )
        self.guidance_label.setText(guidance)

    def move_clamped(self, pos: QPoint, bounds: QRect | None = None) -> QPoint:
        target_bounds = bounds
        if target_bounds is None:
            screen = self.screen() or QGuiApplication.primaryScreen()
            if screen is not None:
                target_bounds = screen.availableGeometry()
        if target_bounds is not None:
            pos = clamp_strip_position(pos, (max(self.width(), self.minimumWidth()), max(self.height(), 64)), target_bounds)
        self.move(pos)
        return pos

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move_clamped(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_offset = None
        super().mouseReleaseEvent(event)
