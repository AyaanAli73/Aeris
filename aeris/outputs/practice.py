"""Internal practice targets, pure hit-testing, and local click counter.

Strictly confined to the AERIS practice widget: never sends Windows mouse,
keyboard, or OS input events.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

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


@dataclass(frozen=True)
class DispatchedPracticeClick:
    """Recorded practice-only left/right click event (never sent to Windows OS)."""

    event_id: str
    button: str
    target_id: str | None
    epoch: int
    mode: str
    is_double_click_second: bool
    target_x: float
    target_y: float


class PracticeClickDispatcher:
    """Single practice dispatcher verifying mode, session, epoch, target & dedup.

    Re-checks mode, active session state, epoch equality, and target identity
    at dispatch time so mode switches, stale releases, or duplicate event IDs
    cannot produce unintended clicks.
    """

    def __init__(self) -> None:
        self._events: list[DispatchedPracticeClick] = []
        self._seen_event_ids: set[str] = set()
        self.left_count = 0
        self.right_count = 0
        self.double_click_count = 0
        self.rejected_count = 0

    def dispatch(
        self,
        proposal: object,
        *,
        session_state_value: str,
        session_epoch: int,
        session_mode_value: str,
        target_id: str | None,
        target_verified: bool = True,
    ) -> tuple[bool, str]:
        if session_state_value != "Active":
            self.rejected_count += 1
            return False, f"state_not_active:{session_state_value}"
        if session_mode_value != "practice":
            self.rejected_count += 1
            return False, f"mode_not_practice:{session_mode_value}"
        origin_epoch = getattr(proposal, "origin_epoch")
        release_epoch = getattr(proposal, "release_epoch")
        if origin_epoch != session_epoch or release_epoch != session_epoch:
            self.rejected_count += 1
            return False, "stale_epoch"
        if not target_verified or not target_id:
            self.rejected_count += 1
            return False, "target_not_verified"
        event_id = str(getattr(proposal, "event_id"))
        if event_id in self._seen_event_ids:
            self.rejected_count += 1
            return False, "duplicate_event_id"

        raw_btn = getattr(proposal, "button")
        button_value = raw_btn.value if hasattr(raw_btn, "value") else str(raw_btn)
        if button_value not in ("left", "right"):
            self.rejected_count += 1
            return False, "invalid_button"

        is_double = bool(getattr(proposal, "is_double_click_second", False))
        self._seen_event_ids.add(event_id)
        if button_value == "left":
            self.left_count += 1
            if is_double:
                self.double_click_count += 1
        else:
            self.right_count += 1

        self._events.append(
            DispatchedPracticeClick(
                event_id=event_id,
                button=button_value,
                target_id=target_id,
                epoch=session_epoch,
                mode=session_mode_value,
                is_double_click_second=is_double,
                target_x=float(getattr(proposal, "target_x")),
                target_y=float(getattr(proposal, "target_y")),
            )
        )
        return True, "dispatched"

    def events(self) -> tuple[DispatchedPracticeClick, ...]:
        return tuple(self._events)

    def reset(self) -> None:
        self._events.clear()
        self._seen_event_ids.clear()
        self.left_count = 0
        self.right_count = 0
        self.double_click_count = 0
        self.rejected_count = 0


# --- Phase 15 Part 15.3: Paired A/B Practice Trial Protocol Helpers ---

class TrialCondition(str, Enum):
    """Paired practice-only comparison conditions (A is NEVER desktop-eligible)."""

    A_CAMERA_ONLY = "A_camera_only"
    B_MARKER_SLEEVES = "B_marker_sleeves"


TRIAL_CSV_HEADERS: tuple[str, ...] = (
    "participant_code",
    "consent_recorded",
    "condition",
    "order_group",
    "trial_index",
    "hardware_id",
    "lighting_label",
    "target_size_px",
    "warmup_s",
    "settings_profile",
    "targets_total",
    "targets_hit",
    "targets_missed",
    "distractor_moves",
    "unwanted_distractor_actions",
    "phrase_final_errors",
    "phrase_corrections",
    "recovery_time_s",
    "effort_1_to_5",
    "missing_data_reason",
    "deviations",
    "status",
)


@dataclass(frozen=True)
class TrialConditionsMeta:
    """Controlled setup conditions that MUST match across A and B for a pair."""

    participant_code: str
    hardware_id: str
    lighting_label: str
    target_size_px: int
    warmup_s: float
    settings_profile: str
    condition: TrialCondition
    order_group: str  # "A_first" | "B_first"


def allow_condition_for_desktop_release(condition: TrialCondition) -> bool:
    """Version A (camera-only continuity) is strictly practice-only."""
    return condition is TrialCondition.B_MARKER_SLEEVES


def validate_paired_conditions(
    first: TrialConditionsMeta,
    second: TrialConditionsMeta,
) -> tuple[bool, str]:
    """Verify matched hardware, lighting, target size, warm-up, and alternating order."""
    if first.participant_code != second.participant_code:
        return False, "participant_mismatch"
    if first.condition is second.condition:
        return False, "duplicate_condition"
    if first.hardware_id != second.hardware_id:
        return False, "hardware_mismatch"
    if first.lighting_label != second.lighting_label:
        return False, "lighting_mismatch"
    if first.target_size_px != second.target_size_px:
        return False, "target_size_mismatch"
    if first.warmup_s != second.warmup_s:
        return False, "warmup_mismatch"
    if first.settings_profile != second.settings_profile:
        return False, "settings_mismatch"
    if first.order_group != second.order_group:
        return False, "order_group_mismatch"
    return True, "matched"


def assigned_order_for_participant(participant_number: int) -> tuple[TrialCondition, TrialCondition]:
    """Alternate starting condition strictly across sequential participant codes."""
    if participant_number % 2 == 1:
        return (TrialCondition.A_CAMERA_ONLY, TrialCondition.B_MARKER_SLEEVES)
    return (TrialCondition.B_MARKER_SLEEVES, TrialCondition.A_CAMERA_ONLY)
