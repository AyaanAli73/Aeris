"""Wearable finger-sleeve setup panel (Phase 4 Part 4.2).

Illustrates expected fingertip landmarks (Index = 8 matte lime-green,
Thumb = 4 matte blue), lets the user opt in/out of sleeve checks, and offers
resampling when colours are missing or unsuitable.

Design rules:
- Colour sleeves are supporting evidence only and NEVER substitute for ID 07.
- Landmark labels (8 / 4) never swap when preview mirroring is toggled.
- Never stores camera frames for fitting.
- Keeps practice control disabled during setup.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

SLEEVE_LANDMARK_MAP: dict[str, tuple[int, str]] = {
    "index": (8, "Matte lime-green patch"),
    "thumb": (4, "Matte blue patch"),
}


class SleeveCheckStatus(str, Enum):
    """Status of optional finger-sleeve evidence during setup."""

    DISABLED = "disabled"
    NO_DETECTION = "no_detection"
    PARTIAL = "partial"
    READY = "ready"


@dataclass(frozen=True)
class SleeveObservation:
    """Boolean fixture/detector summary for wearable setup feedback."""

    wrist_tag_present: bool
    index_green_detected: bool
    thumb_blue_detected: bool
    duplicate_marker: bool = False


def describe_reposition_hint(reason: str) -> str:
    """Return actionable repositioning advice for common marker/sleeve issues."""
    hints = {
        "no_marker": "Hold the flat ID 07 card facing the webcam at arm's length with even lighting.",
        "duplicate_id": "Remove spare or reflected ID 07 cards from the camera frame.",
        "low_evidence": "Angle fingertips toward the camera, reduce glare, or resample sleeve colours.",
        "unreadable": "Check the 40 mm card size, flatten curls, and verify unmirrored detection input.",
    }
    return hints.get(reason, hints["no_marker"])


def evaluate_sleeve_status(
    obs: SleeveObservation | None,
    sleeves_enabled: bool,
) -> tuple[SleeveCheckStatus, str, bool]:
    """Evaluate sleeve check state and return ``(status, message, allow_practice)``.

    Practice control stays disabled (``False``) during fitting in Phase 4, and
    colour alone can NEVER activate the hand lock.
    """
    if not sleeves_enabled:
        return (
            SleeveCheckStatus.DISABLED,
            "Sleeve checks disabled by user. Wrist marker ID 07 remains required; practice control stays disabled.",
            False,
        )

    if obs is None or (
        not obs.wrist_tag_present
        and not obs.index_green_detected
        and not obs.thumb_blue_detected
        and not obs.duplicate_marker
    ):
        return (
            SleeveCheckStatus.NO_DETECTION,
            f"No wrist marker or finger sleeves detected. {describe_reposition_hint('no_marker')} Click Resample Colours after adjusting. Practice control stays disabled.",
            False,
        )

    if obs.duplicate_marker:
        return (
            SleeveCheckStatus.PARTIAL,
            f"Duplicate wrist marker ID detected (ambiguous). {describe_reposition_hint('duplicate_id')} Practice control stays disabled.",
            False,
        )

    if not obs.wrist_tag_present:
        return (
            SleeveCheckStatus.PARTIAL,
            "Wrist marker ID 07 is missing. Colour sleeves cannot substitute for the wrist tag — keep ID 07 visible. Practice control stays disabled.",
            False,
        )

    if obs.index_green_detected and obs.thumb_blue_detected:
        return (
            SleeveCheckStatus.READY,
            "ID 07 wrist marker plus index green (8) and thumb blue (4) sleeves detected. Practice control remains disabled during setup.",
            False,
        )

    missing = []
    if not obs.index_green_detected:
        missing.append("index green (landmark 8)")
    if not obs.thumb_blue_detected:
        missing.append("thumb blue (landmark 4)")
    return (
        SleeveCheckStatus.PARTIAL,
        f"Missing sleeve evidence: {', '.join(missing)}. {describe_reposition_hint('low_evidence')} Click Resample Colours. Practice control stays disabled.",
        False,
    )


class WearableSetupPanel(QFrame):
    """Setup UI for matte lime-green index (8) and blue thumb (4) sleeves."""

    resample_requested = Signal()
    sleeves_enabled_changed = Signal(bool)

    def __init__(
        self,
        sleeves_enabled: bool = True,
        mirrored: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._sleeves_enabled = bool(sleeves_enabled)
        self._mirrored = bool(mirrored)
        self._last_observation: SleeveObservation | None = None
        self._status: SleeveCheckStatus = SleeveCheckStatus.NO_DETECTION
        self._practice_control_enabled = False

        self.setObjectName("PageCard")
        self.setAccessibleName("Finger sleeves wearable setup panel")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)

        title = QLabel("Finger Sleeve Setup (Supporting Evidence)", self)
        title.setObjectName("PreviewTitle")
        layout.addWidget(title)

        self.policy_label = QLabel(
            "Sleeves support fingertip verification only and cannot replace the "
            "printed ID 07 wrist marker. No camera frames are stored during fitting.",
            self,
        )
        self.policy_label.setObjectName("PreviewDetail")
        self.policy_label.setWordWrap(True)
        layout.addWidget(self.policy_label)

        # Stable landmark labels (never swapped by preview mirroring).
        self.index_mapping_label = QLabel(
            f"Index finger — Landmark {SLEEVE_LANDMARK_MAP['index'][0]}: {SLEEVE_LANDMARK_MAP['index'][1]}",
            self,
        )
        self.index_mapping_label.setObjectName("StatusValue")
        self.index_mapping_label.setAccessibleName("Index sleeve landmark mapping")
        layout.addWidget(self.index_mapping_label)

        self.thumb_mapping_label = QLabel(
            f"Thumb — Landmark {SLEEVE_LANDMARK_MAP['thumb'][0]}: {SLEEVE_LANDMARK_MAP['thumb'][1]}",
            self,
        )
        self.thumb_mapping_label.setObjectName("StatusValue")
        self.thumb_mapping_label.setAccessibleName("Thumb sleeve landmark mapping")
        layout.addWidget(self.thumb_mapping_label)

        self.mirror_note_label = QLabel(self._mirror_note_text(), self)
        self.mirror_note_label.setObjectName("MutedNote")
        self.mirror_note_label.setWordWrap(True)
        layout.addWidget(self.mirror_note_label)

        tips = QLabel(
            "Fit & lighting tips: Leave joints and skin outline visible for MediaPipe; "
            "trim patches smaller if a joint is hidden. Test both open hand and pinch "
            "poses under matte, glare-free lighting.",
            self,
        )
        tips.setObjectName("PreviewDetail")
        tips.setWordWrap(True)
        layout.addWidget(tips)

        # User opt-in / opt-out toggle + Resample action.
        controls = QHBoxLayout()
        controls.setContentsMargins(0, 4, 0, 0)
        controls.setSpacing(10)

        self.sleeves_checkbox = QCheckBox("Enable colour sleeve checks", self)
        self.sleeves_checkbox.setChecked(self._sleeves_enabled)
        self.sleeves_checkbox.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.sleeves_checkbox.setAccessibleName("Enable optional colour sleeve checks")
        self.sleeves_checkbox.toggled.connect(self._on_toggle_sleeves)
        controls.addWidget(self.sleeves_checkbox, 1)

        self.resample_button = QPushButton("Resample Colours", self)
        self.resample_button.setObjectName("SecondaryButton")
        self.resample_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.resample_button.setAccessibleName("Resample sleeve colours")
        self.resample_button.clicked.connect(self.resample_requested.emit)
        controls.addWidget(self.resample_button, 0)

        layout.addLayout(controls)

        self.status_label = QLabel("", self)
        self.status_label.setObjectName("PreviewDetail")
        self.status_label.setAccessibleName("Wearable setup status message")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        layout.addStretch(1)
        self.apply_observation(None)

    @property
    def status(self) -> SleeveCheckStatus:
        return self._status

    @property
    def practice_control_enabled(self) -> bool:
        return self._practice_control_enabled

    @property
    def mirrored(self) -> bool:
        return self._mirrored

    def _mirror_note_text(self) -> str:
        mode = "mirrored" if self._mirrored else "unmirrored"
        return (
            f"Display mode: {mode}. Landmark labels stay locked to index (8) "
            "and thumb (4) regardless of mirroring."
        )

    def set_mirrored(self, mirrored: bool) -> None:
        self._mirrored = bool(mirrored)
        self.mirror_note_label.setText(self._mirror_note_text())

    def _on_toggle_sleeves(self, enabled: bool) -> None:
        self._sleeves_enabled = bool(enabled)
        self.sleeves_enabled_changed.emit(self._sleeves_enabled)
        self.apply_observation(self._last_observation)

    def apply_observation(self, obs: SleeveObservation | None) -> None:
        self._last_observation = obs
        status, message, allow_practice = evaluate_sleeve_status(obs, self._sleeves_enabled)
        self._status = status
        self._practice_control_enabled = allow_practice
        self.status_label.setText(message)
        self.resample_button.setVisible(
            status in (SleeveCheckStatus.NO_DETECTION, SleeveCheckStatus.PARTIAL)
        )
