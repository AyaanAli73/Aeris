"""Profile selection and calibration wizard start panel (Phase 6 Part 6.1).

Shows the active profile's hand, camera, mirror orientation, marker ID, and
calibration freshness. Prompts the user to sit comfortably before starting.
Never persists or restores a live active session.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from aeris.control.calibration import (
    CALIBRATION_POINTS,
    CalibrationOutcome,
    ReachCalibrationSession,
    ReachRange,
)
from aeris.services.profiles import UserProfile


class CalibrationStartPanel(QFrame):
    """Profile selector and calibration start step (keeps session Paused)."""

    profile_selected = Signal(str)
    start_calibration_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._profiles: list[UserProfile] = []
        self.setObjectName("PageCard")
        self.setAccessibleName("Profile and calibration start panel")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)

        title = QLabel("Calibration Setup & Profile", self)
        title.setObjectName("PreviewTitle")
        layout.addWidget(title)

        posture_note = QLabel(
            "Sit in your usual position with your elbow resting comfortably "
            "before starting calibration. Control starts Paused inside the "
            "practice window.",
            self,
        )
        posture_note.setObjectName("PreviewDetail")
        posture_note.setWordWrap(True)
        layout.addWidget(posture_note)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.profile_combo = QComboBox(self)
        self.profile_combo.setObjectName("CameraCombo")
        self.profile_combo.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.profile_combo.setAccessibleName("Select user profile")
        self.profile_combo.currentIndexChanged.connect(self._on_profile_changed)
        row.addWidget(self.profile_combo, 1)

        self.start_button = QPushButton("Start Calibration", self)
        self.start_button.setObjectName("PrimaryButton")
        self.start_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.start_button.setAccessibleName("Start calibration wizard")
        self.start_button.clicked.connect(self._on_start_clicked)
        row.addWidget(self.start_button, 0)
        layout.addLayout(row)

        self.hand_label = QLabel("Preferred hand: —", self)
        self.hand_label.setObjectName("StatusValue")
        layout.addWidget(self.hand_label)

        self.camera_label = QLabel("Camera: —", self)
        self.camera_label.setObjectName("StatusValue")
        layout.addWidget(self.camera_label)

        self.mirror_label = QLabel("Preview orientation: —", self)
        self.mirror_label.setObjectName("StatusValue")
        layout.addWidget(self.mirror_label)

        self.marker_label = QLabel("Marker ID: —", self)
        self.marker_label.setObjectName("StatusValue")
        layout.addWidget(self.marker_label)

        self.calibration_status_label = QLabel("Calibration: Not selected", self)
        self.calibration_status_label.setObjectName("PreviewDetail")
        self.calibration_status_label.setWordWrap(True)
        layout.addWidget(self.calibration_status_label)

        layout.addStretch(1)
        self.set_profiles([])

    def set_profiles(self, profiles: list[UserProfile] | tuple[UserProfile, ...]) -> None:
        self._profiles = list(profiles)
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        if not self._profiles:
            self.profile_combo.addItem("No profiles saved", userData=None)
            self.profile_combo.setEnabled(False)
            self.start_button.setEnabled(False)
            self.profile_combo.blockSignals(False)
            self._clear_details()
            return

        for p in self._profiles:
            self.profile_combo.addItem(f"{p.name} ({p.preferred_hand})", userData=p.profile_id)
        self.profile_combo.setEnabled(True)
        self.start_button.setEnabled(True)
        self.profile_combo.setCurrentIndex(0)
        self.profile_combo.blockSignals(False)
        self._show_profile(self._profiles[0])

    def current_profile(self) -> UserProfile | None:
        pid = self.profile_combo.currentData()
        for p in self._profiles:
            if p.profile_id == pid:
                return p
        return None

    def _clear_details(self) -> None:
        self.hand_label.setText("Preferred hand: —")
        self.camera_label.setText("Camera: —")
        self.mirror_label.setText("Preview orientation: —")
        self.marker_label.setText("Marker ID: —")
        self.calibration_status_label.setText("Calibration: Not selected")

    def _show_profile(self, profile: UserProfile) -> None:
        orient = "Mirrored" if profile.mirror_preview else "Unmirrored"
        self.hand_label.setText(f"Preferred hand: {profile.preferred_hand}")
        self.camera_label.setText(
            f"Camera: {profile.camera_id} ({profile.analysis_width}x{profile.analysis_height})"
        )
        self.mirror_label.setText(f"Preview orientation: {orient}")
        self.marker_label.setText(f"Marker ID: {profile.marker_id:02d}")
        if profile.calibration_stale or profile.calibration_version is None:
            self.calibration_status_label.setText(
                "Calibration: Stale or missing — recalibration required."
            )
        else:
            self.calibration_status_label.setText(
                f"Calibration: Version {profile.calibration_version} (ready)."
            )

    def _on_profile_changed(self, _index: int) -> None:
        profile = self.current_profile()
        if profile is not None:
            self._show_profile(profile)
            self.profile_selected.emit(profile.profile_id)

    def _on_start_clicked(self) -> None:
        profile = self.current_profile()
        if profile is not None:
            self.start_calibration_requested.emit(profile.profile_id)


_POINT_DISPLAY_NAMES = {
    "top_left": "Top-Left Corner",
    "top_right": "Top-Right Corner",
    "bottom_left": "Bottom-Left Corner",
    "bottom_right": "Bottom-Right Corner",
    "center": "Centre Target",
}


class ReachWizardPanel(QFrame):
    """5-point comfortable-range calibration panel with Retry, Back, and Cancel."""

    capture_requested = Signal(str)
    calibration_finished = Signal(object)

    def __init__(
        self,
        previous_valid: ReachRange | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.session = ReachCalibrationSession(previous_valid=previous_valid)
        self.setObjectName("PageCard")
        self.setAccessibleName("Comfortable reach calibration wizard")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)

        self.target_label = QLabel("", self)
        self.target_label.setObjectName("PreviewTitle")
        self.target_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.target_label)

        instruction = QLabel(
            "Keep your elbow resting comfortably and point at the highlighted target. "
            "Confirm each target using a physical click.",
            self,
        )
        instruction.setObjectName("PreviewDetail")
        instruction.setAlignment(Qt.AlignmentFlag.AlignCenter)
        instruction.setWordWrap(True)
        layout.addWidget(instruction)

        self.preview_label = QLabel("Captured: 0/5 points", self)
        self.preview_label.setObjectName("StatusValue")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.preview_label)

        self.status_label = QLabel("", self)
        self.status_label.setObjectName("PreviewDetail")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.back_button = QPushButton("Back", self)
        self.back_button.setObjectName("SecondaryButton")
        self.back_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.back_button.clicked.connect(self._on_back)
        row.addWidget(self.back_button)

        self.retry_button = QPushButton("Retry", self)
        self.retry_button.setObjectName("SecondaryButton")
        self.retry_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.retry_button.clicked.connect(self._on_retry)
        row.addWidget(self.retry_button)

        self.capture_button = QPushButton("Capture Target", self)
        self.capture_button.setObjectName("PrimaryButton")
        self.capture_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.capture_button.clicked.connect(
            lambda: self.capture_requested.emit(self.session.current_point)
        )
        row.addWidget(self.capture_button)

        self.cancel_button = QPushButton("Cancel", self)
        self.cancel_button.setObjectName("SecondaryButton")
        self.cancel_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.cancel_button.clicked.connect(self._on_cancel)
        row.addWidget(self.cancel_button)

        layout.addLayout(row)
        layout.addStretch(1)
        self._refresh()

    def _refresh(self) -> None:
        pt = self.session.current_point
        label = _POINT_DISPLAY_NAMES.get(pt, pt)
        self.target_label.setText(f"Point to: {label}")
        self.preview_label.setText(
            f"Captured: {len(self.session.captured_points)}/{len(CALIBRATION_POINTS)} points"
        )

    def _on_back(self) -> None:
        self.session.step_back()
        self.status_label.setText("Moved back to previous target.")
        self._refresh()

    def _on_retry(self) -> None:
        self.session.retry_current()
        self.status_label.setText("Cleared current target — try pointing again.")
        self._refresh()

    def _on_cancel(self) -> None:
        outcome: CalibrationOutcome = self.session.cancel()
        self.status_label.setText("Calibration cancelled — previous valid range preserved.")
        self.calibration_finished.emit(outcome)
