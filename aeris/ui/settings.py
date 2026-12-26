"""Profile-scoped comfort & accessibility settings panel (Phase 14 Part 14.3).

Design rules:
- Pure PySide6 + validation helpers (zero ``cv2``, zero OS-input imports).
- Exposes reach range, exponential smoothing, pinch close/release thresholds,
  dwell time, large keys, hand preference, reduced animation, and mirror.
- Validates ranges strictly; draft changes apply **only after clicking Save**.
  ``Cancel`` and local ``Esc`` discard unsaved edits cleanly.
- Explicit logical ``Tab`` / ``Shift+Tab`` focus order, ``StrongFocus``, and
  accessible names on every control.
- Clearly explains what ``Esc`` does in each local context while keeping the
  physical ``Stop`` / ``Ctrl+Alt+F10`` emergency stop independent.
- Does NOT claim clinical accessibility certification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from aeris.config import ALLOWED_PREFERRED_HANDS
from aeris.control.calibration import (
    DEFAULT_PINCH_CLOSE_THRESHOLD,
    DEFAULT_PINCH_RELEASE_THRESHOLD,
)
from aeris.control.dwell import DEFAULT_DWELL_INTERVAL_S
from aeris.control.filters import DEFAULT_SMOOTHING_ALPHA, smooth_axis
from aeris.ui.theme import COLOR_STATE_PAUSED, build_stylesheet

ESC_CONTEXT_HELP: dict[str, str] = {
    "settings": "Esc: Cancel unsaved settings edits and keep accepted profile values.",
    "keyboard": "Esc: Clear pending key selection locally (Stop remains independent).",
    "slides": "Esc: Leave Draw/Point tool and return to safe Slides view.",
    "viewer_3d": "Esc: Freeze 3D gesture control at current displayed view.",
    "global": "Stop button / Ctrl+Alt+F10: Emergency stop independent of Esc.",
}


@dataclass(frozen=True)
class ComfortPreferences:
    """Validated per-profile comfort settings (starting trial defaults)."""

    preferred_hand: str = "auto"
    smoothing_alpha: float = DEFAULT_SMOOTHING_ALPHA
    dwell_ms: int = int(round(DEFAULT_DWELL_INTERVAL_S * 1000))
    pinch_close: float = DEFAULT_PINCH_CLOSE_THRESHOLD
    pinch_release: float = DEFAULT_PINCH_RELEASE_THRESHOLD
    reach_scale: float = 0.70
    large_keys: bool = False
    reduced_animation: bool = False
    mirror_preview: bool = True


DEFAULT_COMFORT_PREFERENCES = ComfortPreferences()


def validate_comfort_preferences(prefs: ComfortPreferences) -> tuple[bool, str]:
    """Validate all adjustable ranges strictly before accepting."""
    if prefs.preferred_hand not in ALLOWED_PREFERRED_HANDS:
        return False, f"Invalid preferred_hand: {prefs.preferred_hand!r}."
    if isinstance(prefs.smoothing_alpha, bool) or not math.isfinite(prefs.smoothing_alpha) or not (0.10 <= prefs.smoothing_alpha <= 1.00):
        return False, "Smoothing alpha must be between 0.10 and 1.00."
    if isinstance(prefs.dwell_ms, bool) or not (250 <= prefs.dwell_ms <= 3000):
        return False, "Dwell time must be between 250 ms and 3000 ms."
    if not (math.isfinite(prefs.pinch_close) and math.isfinite(prefs.pinch_release)):
        return False, "Pinch thresholds must be finite."
    if not (0.05 <= prefs.pinch_close <= 0.80) or not (0.10 <= prefs.pinch_release <= 0.95):
        return False, "Pinch thresholds out of valid range."
    if prefs.pinch_close >= prefs.pinch_release:
        return False, "Pinch close threshold must be strictly less than release threshold."
    if not math.isfinite(prefs.reach_scale) or not (0.40 <= prefs.reach_scale <= 1.00):
        return False, "Reach scale must be between 0.40 and 1.00."
    return True, "ok"


class ComfortSettingsPanel(QFrame):
    """Keyboard-accessible comfort & shortcut settings panel."""

    preferences_saved = Signal(object)  # emits ComfortPreferences
    cancelled = Signal()

    def __init__(
        self,
        initial: ComfortPreferences | None = None,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._accepted = initial if initial is not None else DEFAULT_COMFORT_PREFERENCES
        self.setObjectName("PageCard")
        self.setAccessibleName("AERIS Comfort and Accessibility Settings")
        self.setStyleSheet(build_stylesheet())
        self._build_ui()
        self._load_into_widgets(self._accepted)
        self._configure_tab_order()

    @property
    def accepted_preferences(self) -> ComfortPreferences:
        return self._accepted

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(10)

        title = QLabel("Comfort, Shortcuts & Accessibility Settings", self)
        title.setObjectName("PreviewTitle")
        outer.addWidget(title)

        form = QFormLayout()
        form.setSpacing(8)

        self.hand_combo = QComboBox(self)
        self.hand_combo.setObjectName("CameraCombo")
        self.hand_combo.setAccessibleName("Preferred hand")
        for val, lbl in (("auto", "Auto"), ("right", "Right hand"), ("left", "Left hand")):
            self.hand_combo.addItem(lbl, val)
        form.addRow("Preferred Hand:", self.hand_combo)

        self.smoothing_spin = QDoubleSpinBox(self)
        self.smoothing_spin.setRange(0.10, 1.00)
        self.smoothing_spin.setSingleStep(0.05)
        self.smoothing_spin.setDecimals(2)
        self.smoothing_spin.setAccessibleName("Pointer smoothing alpha")
        self.smoothing_spin.valueChanged.connect(self._update_smoothing_preview)
        form.addRow("Smoothing Alpha (0.10–1.00):", self.smoothing_spin)

        self.smoothing_preview_label = QLabel("", self)
        self.smoothing_preview_label.setObjectName("MutedNote")
        self.smoothing_preview_label.setAccessibleName("Smoothing step preview")
        form.addRow("", self.smoothing_preview_label)

        self.dwell_spin = QSpinBox(self)
        self.dwell_spin.setRange(250, 3000)
        self.dwell_spin.setSingleStep(50)
        self.dwell_spin.setSuffix(" ms")
        self.dwell_spin.setAccessibleName("Dwell selection interval in milliseconds")
        form.addRow("Dwell Interval:", self.dwell_spin)

        self.pinch_close_spin = QDoubleSpinBox(self)
        self.pinch_close_spin.setRange(0.05, 0.80)
        self.pinch_close_spin.setSingleStep(0.02)
        self.pinch_close_spin.setDecimals(2)
        self.pinch_close_spin.setAccessibleName("Pinch close threshold")
        form.addRow("Pinch Close Ratio:", self.pinch_close_spin)

        self.pinch_release_spin = QDoubleSpinBox(self)
        self.pinch_release_spin.setRange(0.10, 0.95)
        self.pinch_release_spin.setSingleStep(0.02)
        self.pinch_release_spin.setDecimals(2)
        self.pinch_release_spin.setAccessibleName("Pinch release threshold")
        form.addRow("Pinch Release Ratio:", self.pinch_release_spin)

        self.reach_spin = QDoubleSpinBox(self)
        self.reach_spin.setRange(0.40, 1.00)
        self.reach_spin.setSingleStep(0.05)
        self.reach_spin.setDecimals(2)
        self.reach_spin.setAccessibleName("Seated reach scale")
        form.addRow("Seated Reach Scale:", self.reach_spin)

        self.large_keys_cb = QCheckBox("Large Keys & Larger Labels", self)
        self.large_keys_cb.setAccessibleName("Enable large keys and labels")
        form.addRow("", self.large_keys_cb)

        self.reduced_anim_cb = QCheckBox("Reduced Animation", self)
        self.reduced_anim_cb.setAccessibleName("Enable reduced animation")
        form.addRow("", self.reduced_anim_cb)

        self.mirror_cb = QCheckBox("Mirror Preview (display only; analysis stays unmirrored)", self)
        self.mirror_cb.setAccessibleName("Mirror camera preview display")
        form.addRow("", self.mirror_cb)

        outer.addLayout(form)

        # Clear Esc-context guide.
        esc_lines = "\n".join(ESC_CONTEXT_HELP.values())
        self.esc_help_label = QLabel(esc_lines, self)
        self.esc_help_label.setObjectName("MutedNote")
        self.esc_help_label.setAccessibleName("Escape key behavior in each context")
        self.esc_help_label.setWordWrap(True)
        outer.addWidget(self.esc_help_label)

        self.status_label = QLabel(
            "Changes apply only after clicking Save. Comfort tuning is not clinical accessibility certification.",
            self,
        )
        self.status_label.setObjectName("StatusKey")
        self.status_label.setStyleSheet(f"color: {COLOR_STATE_PAUSED}; font-weight: 600;")
        self.status_label.setWordWrap(True)
        outer.addWidget(self.status_label)

        btns = QHBoxLayout()
        btns.setSpacing(8)
        self.revert_btn = QPushButton("Revert Defaults", self)
        self.revert_btn.setObjectName("SecondaryButton")
        self.revert_btn.setAccessibleName("Revert comfort settings to defaults")
        self.revert_btn.clicked.connect(self.revert_defaults)
        btns.addWidget(self.revert_btn)

        btns.addStretch(1)

        self.cancel_btn = QPushButton("Cancel", self)
        self.cancel_btn.setObjectName("SecondaryButton")
        self.cancel_btn.setAccessibleName("Cancel unsaved comfort changes")
        self.cancel_btn.clicked.connect(self.cancel_edits)
        btns.addWidget(self.cancel_btn)

        self.save_btn = QPushButton("Save", self)
        self.save_btn.setObjectName("PrimaryButton")
        self.save_btn.setAccessibleName("Save validated comfort settings")
        self.save_btn.clicked.connect(self.save_edits)
        btns.addWidget(self.save_btn)
        outer.addLayout(btns)

        for w in self.tab_sequence():
            w.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def tab_sequence(self) -> list[QWidget]:
        return [
            self.hand_combo,
            self.smoothing_spin,
            self.dwell_spin,
            self.pinch_close_spin,
            self.pinch_release_spin,
            self.reach_spin,
            self.large_keys_cb,
            self.reduced_anim_cb,
            self.mirror_cb,
            self.revert_btn,
            self.cancel_btn,
            self.save_btn,
        ]

    def _configure_tab_order(self) -> None:
        seq = self.tab_sequence()
        for a, b in zip(seq, seq[1:]):
            self.setTabOrder(a, b)

    def _load_into_widgets(self, prefs: ComfortPreferences) -> None:
        idx = self.hand_combo.findData(prefs.preferred_hand)
        self.hand_combo.setCurrentIndex(max(0, idx))
        self.smoothing_spin.setValue(prefs.smoothing_alpha)
        self.dwell_spin.setValue(prefs.dwell_ms)
        self.pinch_close_spin.setValue(prefs.pinch_close)
        self.pinch_release_spin.setValue(prefs.pinch_release)
        self.reach_spin.setValue(prefs.reach_scale)
        self.large_keys_cb.setChecked(prefs.large_keys)
        self.reduced_anim_cb.setChecked(prefs.reduced_animation)
        self.mirror_cb.setChecked(prefs.mirror_preview)
        self._update_smoothing_preview()

    def _update_smoothing_preview(self) -> None:
        alpha = float(self.smoothing_spin.value())
        step_out = smooth_axis(500.0, 540.0, alpha)
        keep_pct = int(round((1.0 - alpha) * 100))
        new_pct = int(round(alpha * 100))
        self.smoothing_preview_label.setText(
            f"Preview (500 → 540): {step_out:.1f} px ({keep_pct}% prev / {new_pct}% new)"
        )

    def draft_preferences(self) -> ComfortPreferences:
        return ComfortPreferences(
            preferred_hand=str(self.hand_combo.currentData() or "auto"),
            smoothing_alpha=float(self.smoothing_spin.value()),
            dwell_ms=int(self.dwell_spin.value()),
            pinch_close=float(self.pinch_close_spin.value()),
            pinch_release=float(self.pinch_release_spin.value()),
            reach_scale=float(self.reach_spin.value()),
            large_keys=bool(self.large_keys_cb.isChecked()),
            reduced_animation=bool(self.reduced_anim_cb.isChecked()),
            mirror_preview=bool(self.mirror_cb.isChecked()),
        )

    def save_edits(self) -> bool:
        draft = self.draft_preferences()
        ok, reason = validate_comfort_preferences(draft)
        if not ok:
            self.status_label.setText(f"Cannot save invalid preference: {reason}")
            return False
        self._accepted = draft
        self.status_label.setText("Saved validated comfort preferences.")
        self.preferences_saved.emit(draft)
        return True

    def cancel_edits(self) -> None:
        self._load_into_widgets(self._accepted)
        self.status_label.setText("Cancelled — restored accepted preferences.")
        self.cancelled.emit()

    def revert_defaults(self) -> None:
        self._load_into_widgets(DEFAULT_COMFORT_PREFERENCES)
        self.status_label.setText("Defaults loaded into preview — click Save to accept.")

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self.cancel_edits()
            event.accept()
            return
        super().keyPressEvent(event)
