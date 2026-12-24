"""Internal practice targets, pure hit-testing, and local click counter.

Strictly confined to the AERIS practice widget: never sends Windows mouse,
keyboard, or OS input events.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


@dataclass(frozen=True)
class PracticeTarget:
    """Stable-ID target placed using normalized canvas coordinates (0..1)."""

    target_id: str
    label: str
    norm_x: float
    norm_y: float


DEFAULT_PRACTICE_TARGETS: tuple[PracticeTarget, ...] = (
    PracticeTarget(target_id="top_left", label="TL", norm_x=0.14, norm_y=0.18),
    PracticeTarget(target_id="top_right", label="TR", norm_x=0.86, norm_y=0.18),
    PracticeTarget(target_id="center", label="C", norm_x=0.50, norm_y=0.50),
    PracticeTarget(target_id="bottom_left", label="BL", norm_x=0.14, norm_y=0.82),
    PracticeTarget(target_id="bottom_right", label="BR", norm_x=0.86, norm_y=0.82),
)


@dataclass(frozen=True)
class PracticeClickResult:
    """Outcome of a single practice click."""

    hit: bool
    target_id: str | None
    hit_count: int
    miss_count: int
    feedback: str


def compute_target_rects(
    width: float,
    height: float,
    targets: tuple[PracticeTarget, ...] = DEFAULT_PRACTICE_TARGETS,
) -> dict[str, tuple[float, float, float, float]]:
    """Compute ``{target_id: (left, top, right, bottom)}`` inside a canvas."""
    if width <= 0 or height <= 0:
        return {}
    diameter = max(36.0, min(width, height) * 0.18)
    half = diameter / 2.0
    margin = max(8.0, min(width, height) * 0.04)
    rects: dict[str, tuple[float, float, float, float]] = {}
    for t in targets:
        cx = max(half + margin, min(width - half - margin, t.norm_x * width))
        cy = max(half + margin, min(height - half - margin, t.norm_y * height))
        rects[t.target_id] = (cx - half, cy - half, cx + half, cy + half)
    return rects


def hit_test_target(
    x: float,
    y: float,
    rects: dict[str, tuple[float, float, float, float]],
) -> str | None:
    """Pure hit-test returning the first matching target_id, or None on miss."""
    for target_id, (left, top, right, bottom) in rects.items():
        if left <= x <= right and top <= y <= bottom:
            return target_id
    return None


class PracticeModel:
    """Stateful hit/miss counter isolated from UI and OS input APIs."""

    def __init__(self) -> None:
        self.hit_count = 0
        self.miss_count = 0
        self.last_hit_target_id: str | None = None
        self.last_state: str = "READY"
        self.last_feedback: str = "Click any target (TL, TR, C, BL, BR)."

    def register_click(
        self,
        x: float,
        y: float,
        rects: dict[str, tuple[float, float, float, float]],
    ) -> PracticeClickResult:
        target_id = hit_test_target(x, y, rects)
        if target_id is not None:
            self.hit_count += 1
            self.last_hit_target_id = target_id
            self.last_state = "HIT"
            self.last_feedback = f"HIT [OK]: {target_id} (total hits: {self.hit_count})"
            return PracticeClickResult(
                hit=True,
                target_id=target_id,
                hit_count=self.hit_count,
                miss_count=self.miss_count,
                feedback=self.last_feedback,
            )

        self.miss_count += 1
        self.last_hit_target_id = None
        self.last_state = "MISS"
        self.last_feedback = f"MISS [X]: Outside target (misses: {self.miss_count})"
        return PracticeClickResult(
            hit=False,
            target_id=None,
            hit_count=self.hit_count,
            miss_count=self.miss_count,
            feedback=self.last_feedback,
        )

    def reset(self) -> None:
        self.hit_count = 0
        self.miss_count = 0
        self.last_hit_target_id = None
        self.last_state = "READY"
        self.last_feedback = "Reset — click any target (TL, TR, C, BL, BR)."


class PracticeCanvas(QWidget):
    """Interactive canvas drawing five stable-ID practice targets."""

    def __init__(
        self,
        model: PracticeModel,
        on_click_result,
        targets: tuple[PracticeTarget, ...] = DEFAULT_PRACTICE_TARGETS,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._model = model
        self._on_click_result = on_click_result
        self._targets = targets
        self._pointer_pos: tuple[int, int] | None = None
        self.setMinimumSize(280, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Practice targets canvas")

    def set_pointer_pos(self, pos: tuple[int, int] | None) -> None:
        """Display an internal practice pointer reticle (no OS cursor events)."""
        self._pointer_pos = pos
        self.update()

    def target_rects(self) -> dict[str, tuple[float, float, float, float]]:
        return compute_target_rects(float(self.width()), float(self.height()), self._targets)

    def target_center(self, target_id: str) -> QPointF:
        rects = self.target_rects()
        left, top, right, bottom = rects[target_id]
        return QPointF((left + right) / 2.0, (top + bottom) / 2.0)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            result = self._model.register_click(pos.x(), pos.y(), self.target_rects())
            self._on_click_result(result)
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#0A0E12"))

        rects = self.target_rects()
        font = QFont()
        font.setBold(True)
        font.setPointSize(11)
        painter.setFont(font)

        for target in self._targets:
            bounds = rects.get(target.target_id)
            if bounds is None:
                continue
            left, top, right, bottom = bounds
            qrect = QRectF(left, top, right - left, bottom - top)
            is_last_hit = self._model.last_hit_target_id == target.target_id

            if is_last_hit:
                painter.setBrush(QColor("#134E4A"))
                painter.setPen(QPen(QColor("#2DD4BF"), 3.0, Qt.PenStyle.SolidLine))
                label_text = f"{target.label} *"
            else:
                painter.setBrush(QColor("#1A232C"))
                painter.setPen(QPen(QColor("#14B8A6"), 2.0, Qt.PenStyle.DashLine))
                label_text = target.label

            painter.drawRoundedRect(qrect, 10.0, 10.0)
            painter.setPen(QColor("#F1F5F9"))
            painter.drawText(qrect, Qt.AlignmentFlag.AlignCenter, label_text)

        if self._pointer_pos is not None:
            px, py = self._pointer_pos
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#F1F5F9"), 2.0))
            painter.drawEllipse(QPointF(float(px), float(py)), 8.0, 8.0)

        painter.end()


class PracticeWindow(QFrame):
    """Self-contained local practice widget with 5 targets, hit counter, and Reset."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = PracticeModel()
        self.setObjectName("PageCard")
        self.setAccessibleName("Practice targets window")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        # Header row with counters, non-colour status cue, and Reset.
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(12)

        self.hit_label = QLabel("Hits: 0", self)
        self.hit_label.setObjectName("StatusValue")
        self.hit_label.setAccessibleName("Practice hit count")
        header.addWidget(self.hit_label)

        self.miss_label = QLabel("Misses: 0", self)
        self.miss_label.setObjectName("StatusKey")
        self.miss_label.setAccessibleName("Practice miss count")
        header.addWidget(self.miss_label)

        self.cue_label = QLabel("[READY]", self)
        self.cue_label.setObjectName("CameraBadge")
        self.cue_label.setAccessibleName("Practice hit or miss cue")
        header.addWidget(self.cue_label)

        header.addStretch(1)

        self.reset_button = QPushButton("Reset", self)
        self.reset_button.setObjectName("SecondaryButton")
        self.reset_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.reset_button.setAccessibleName("Reset practice counters")
        self.reset_button.clicked.connect(self.reset_practice)
        header.addWidget(self.reset_button)

        layout.addLayout(header)

        self.canvas = PracticeCanvas(
            model=self.model,
            on_click_result=self._handle_click_result,
            parent=self,
        )
        layout.addWidget(self.canvas, 1)

        self.feedback_label = QLabel(self.model.last_feedback, self)
        self.feedback_label.setObjectName("PreviewDetail")
        self.feedback_label.setAccessibleName("Practice click feedback")
        self.feedback_label.setWordWrap(True)
        layout.addWidget(self.feedback_label)

    def _handle_click_result(self, result: PracticeClickResult) -> None:
        self.hit_label.setText(f"Hits: {result.hit_count}")
        self.miss_label.setText(f"Misses: {result.miss_count}")
        self.cue_label.setText("[HIT ✓]" if result.hit else "[MISS ✕]")
        self.feedback_label.setText(result.feedback)

    def reset_practice(self) -> None:
        self.model.reset()
        self.hit_label.setText("Hits: 0")
        self.miss_label.setText("Misses: 0")
        self.cue_label.setText("[READY]")
        self.feedback_label.setText(self.model.last_feedback)
        self.canvas.update()


@dataclass(frozen=True)
class PracticeEvent:
    """Image-free record of a practice event (never sent to Windows OS)."""

    epoch: int
    sequence: int
    action: str
    reason: str
    marker_id: int | None


class InertPracticeEventSink:
    """Fail-closed in-memory practice sink used for Phase 5 selection trials.

    Emits an event only when the association is valid and the temporal lock
    holds an unambiguous selected hand in the matching epoch. Stores counts
    and metadata only — never raw video frames or images.
    """

    def __init__(self) -> None:
        self._events: list[PracticeEvent] = []

    def maybe_emit(
        self,
        *,
        epoch: int,
        sequence: int,
        allow_action: bool,
        lock_state_value: str,
        has_selected_hand: bool,
        lock_epoch: int,
        reason: str,
        marker_id: int | None,
        action: str = "practice_click",
    ) -> bool:
        if (
            not allow_action
            or not has_selected_hand
            or lock_epoch != epoch
            or lock_state_value != "Ready"
        ):
            return False
        self._events.append(
            PracticeEvent(
                epoch=epoch,
                sequence=sequence,
                action=action,
                reason=reason,
                marker_id=marker_id,
            )
        )
        return True

    def events(self) -> tuple[PracticeEvent, ...]:
        return tuple(self._events)

    def event_count(self) -> int:
        return len(self._events)

    def clear(self) -> None:
        self._events.clear()
