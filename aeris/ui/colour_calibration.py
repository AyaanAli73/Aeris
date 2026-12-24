"""UI panel for numeric HSV sleeve colour calibration (Phase 4 Part 4.4).

Displays numeric ranges and sample counts only (never stores photos), flags
insufficient confidence, and offers Resample / Disable controls.
"""

from __future__ import annotations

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

from aeris.vision.sleeves import HSVRange, SleeveProfile


def _format_range(label: str, hsv_range: HSVRange | None) -> str:
    if hsv_range is None:
        return f"{label}: Not calibrated (insufficient confidence)"
    wrap_tag = " [wrap]" if hsv_range.wraps_hue else ""
    return (
        f"{label}: H[{hsv_range.h_low:.0f}..{hsv_range.h_high:.0f}]{wrap_tag} "
        f"S[{hsv_range.s_low:.0f}..{hsv_range.s_high:.0f}] "
        f"V[{hsv_range.v_low:.0f}..{hsv_range.v_high:.0f}] "
        f"(n={hsv_range.sample_count})"
    )


class ColourCalibrationPanel(QFrame):
    """Numeric HSV calibration status and controls for finger sleeves."""

    resample_requested = Signal()
    disabled_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._profile = SleeveProfile()
        self.setObjectName("PageCard")
        self.setAccessibleName("Sleeve colour calibration panel")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        title = QLabel("Sleeve Colour Calibration (HSV Numeric Ranges)", self)
        title.setObjectName("PreviewTitle")
        layout.addWidget(title)

        note = QLabel(
            "Stores numeric HSV bounds and sample counts only — no camera photos "
            "are saved. Colours are scored strictly near fingertips 8 and 4.",
            self,
        )
        note.setObjectName("PreviewDetail")
        note.setWordWrap(True)
        layout.addWidget(note)

        self.index_label = QLabel("", self)
        self.index_label.setObjectName("StatusValue")
        self.index_label.setAccessibleName("Index green HSV range")
        self.index_label.setWordWrap(True)
        layout.addWidget(self.index_label)

        self.thumb_label = QLabel("", self)
        self.thumb_label.setObjectName("StatusValue")
        self.thumb_label.setAccessibleName("Thumb blue HSV range")
        self.thumb_label.setWordWrap(True)
        layout.addWidget(self.thumb_label)

        self.confidence_label = QLabel("", self)
        self.confidence_label.setObjectName("PreviewDetail")
        self.confidence_label.setAccessibleName("Calibration confidence status")
        self.confidence_label.setWordWrap(True)
        layout.addWidget(self.confidence_label)

        row = QHBoxLayout()
        row.setSpacing(10)

        self.disable_checkbox = QCheckBox("Disable sleeve colour checks", self)
        self.disable_checkbox.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.disable_checkbox.setAccessibleName("Disable sleeve colour checks")
        self.disable_checkbox.toggled.connect(self._on_disabled_toggled)
        row.addWidget(self.disable_checkbox, 1)

        self.resample_button = QPushButton("Resample", self)
        self.resample_button.setObjectName("SecondaryButton")
        self.resample_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.resample_button.setAccessibleName("Resample sleeve HSV ranges")
        self.resample_button.clicked.connect(self.resample_requested.emit)
        row.addWidget(self.resample_button, 0)

        layout.addLayout(row)
        layout.addStretch(1)
        self.set_profile(self._profile)

    @property
    def profile(self) -> SleeveProfile:
        return self._profile

    def _on_disabled_toggled(self, disabled: bool) -> None:
        self._profile = SleeveProfile(
            index_green=self._profile.index_green,
            thumb_blue=self._profile.thumb_blue,
            enabled=not disabled,
        )
        self.disabled_changed.emit(bool(disabled))
        self._refresh()

    def set_profile(self, profile: SleeveProfile) -> None:
        self._profile = profile
        self.disable_checkbox.blockSignals(True)
        self.disable_checkbox.setChecked(not profile.enabled)
        self.disable_checkbox.blockSignals(False)
        self._refresh()

    def _refresh(self) -> None:
        self.index_label.setText(_format_range("Index (8, green)", self._profile.index_green))
        self.thumb_label.setText(_format_range("Thumb (4, blue)", self._profile.thumb_blue))
        if not self._profile.enabled:
            self.confidence_label.setText("Sleeve checks disabled — wrist marker ID 07 only.")
        elif self._profile.index_green is None or self._profile.thumb_blue is None:
            self.confidence_label.setText(
                "Insufficient confidence — sample both sleeves or disable sleeve checks."
            )
        else:
            self.confidence_label.setText("Calibration ready (supporting evidence only).")
