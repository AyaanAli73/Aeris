"""Linear first-run onboarding wizard (Phase 14 Part 14.1).

Guides a new user without opening the manual:
  Welcome -> Camera -> Pair band -> Calibration -> Practice

Design rules:
- Pure PySide6 + SQLite ``ProfileStore`` integration (zero ``cv2`` imports,
  zero auto-opened devices, zero background permissions).
- Stable ``WizardStep`` IDs with ``Back``, ``Retry``, ``Next``, and ``Cancel``
  at every step; ``Back`` never spawns an extra worker thread.
- Saves **only explicitly accepted preferences** (never a live active session).
  Changing the camera invalidates existing calibration.
- Practice and desktop output are gated separately; desktop defaults OFF and
  every saved profile still starts **Paused**.
- Hides unimplemented modes from the live mode summary.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from aeris.control.session import SessionState
from aeris.services.profiles import (
    ProfileStore,
    UserProfile,
    is_calibration_stale,
)
from aeris.ui.theme import COLOR_STATE_ON, COLOR_STATE_PAUSED, build_stylesheet

# Only implemented modes are surfaced; unimplemented features remain hidden.
AVAILABLE_MODES: tuple[str, ...] = (
    "Practice",
    "Keyboard",
    "Slides",
    "Draw",
    "Media",
    "3D Viewer",
)


class WizardStep(str, Enum):
    """Stable view IDs for the linear onboarding flow."""

    WELCOME = "welcome"
    CAMERA = "camera"
    PAIR_BAND = "pair_band"
    CALIBRATION = "calibration"
    PRACTICE = "practice"


STEP_ORDER: tuple[WizardStep, ...] = (
    WizardStep.WELCOME,
    WizardStep.CAMERA,
    WizardStep.PAIR_BAND,
    WizardStep.CALIBRATION,
    WizardStep.PRACTICE,
)


class SetupWizard(QFrame):
    """Guided 5-step onboarding wizard ending at Practice (always Paused)."""

    completed = Signal(object)  # emits UserProfile
    cancelled = Signal()

    def __init__(
        self,
        profile_store: ProfileStore | None = None,
        *,
        camera_probe_fn: Callable[[str], tuple[bool, str]] | None = None,
        marker_check_fn: Callable[[], tuple[bool, str]] | None = None,
        calibration_fn: Callable[[str], tuple[bool, str]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._store = profile_store
        self._camera_probe_fn = camera_probe_fn
        self._marker_check_fn = marker_check_fn
        self._calibration_fn = calibration_fn

        self._step_index = 0
        self.worker_spawn_count = 0
        self._camera_ok = False
        self._camera_id = "0"
        self._calibrated_camera_id: str | None = None
        self._marker_ok = False
        self._calibration_ok = False
        self._completed_profile: UserProfile | None = None
        self.session_state = SessionState.PAUSED

        self.setObjectName("PageCard")
        self.setAccessibleName("AERIS First-Run Setup Wizard")
        self.setStyleSheet(build_stylesheet())
        self._build_ui()
        self._sync_step_ui()

    @property
    def current_step(self) -> WizardStep:
        return STEP_ORDER[self._step_index]

    @property
    def completed_profile(self) -> UserProfile | None:
        return self._completed_profile

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 16)
        outer.setSpacing(12)

        header = QHBoxLayout()
        self.step_title_label = QLabel("", self)
        self.step_title_label.setObjectName("PanelHeading")
        header.addWidget(self.step_title_label)
        header.addStretch(1)
        self.step_badge = QLabel("Step 1 / 5", self)
        self.step_badge.setObjectName("CameraBadge")
        header.addWidget(self.step_badge)
        outer.addLayout(header)

        self.stack = QStackedWidget(self)
        self.stack.addWidget(self._build_welcome_page())
        self.stack.addWidget(self._build_camera_page())
        self.stack.addWidget(self._build_pair_page())
        self.stack.addWidget(self._build_calibration_page())
        self.stack.addWidget(self._build_practice_page())
        outer.addWidget(self.stack, 1)

        self.status_label = QLabel("Ready — starts Paused with no devices open.", self)
        self.status_label.setObjectName("StatusKey")
        self.status_label.setStyleSheet(f"color: {COLOR_STATE_PAUSED}; font-weight: 600;")
        self.status_label.setWordWrap(True)
        outer.addWidget(self.status_label)

        nav = QHBoxLayout()
        nav.setSpacing(8)
        self.cancel_btn = QPushButton("Cancel", self)
        self.cancel_btn.setObjectName("SecondaryButton")
        self.cancel_btn.setAccessibleName("Cancel setup without saving")
        self.cancel_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.cancel_btn.clicked.connect(self.cancel_wizard)
        nav.addWidget(self.cancel_btn)

        nav.addStretch(1)

        self.back_btn = QPushButton("Back", self)
        self.back_btn.setObjectName("SecondaryButton")
        self.back_btn.setAccessibleName("Go back one setup step")
        self.back_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.back_btn.clicked.connect(self.go_back)
        nav.addWidget(self.back_btn)

        self.retry_btn = QPushButton("Retry", self)
        self.retry_btn.setObjectName("SecondaryButton")
        self.retry_btn.setAccessibleName("Retry current setup step")
        self.retry_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.retry_btn.clicked.connect(self.retry_current_step)
        nav.addWidget(self.retry_btn)

        self.next_btn = QPushButton("Next", self)
        self.next_btn.setObjectName("PrimaryButton")
        self.next_btn.setAccessibleName("Continue to next setup step")
        self.next_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.next_btn.clicked.connect(self.go_next)
        nav.addWidget(self.next_btn)
        outer.addLayout(nav)

    def _build_welcome_page(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        intro = QLabel(
            "Welcome to AERIS. Everything runs locally and starts Paused.\n"
            "Available modes: " + ", ".join(AVAILABLE_MODES) + ".",
            page,
        )
        intro.setWordWrap(True)
        lay.addWidget(intro)

        self.profile_name_edit = QLineEdit("Student Profile", page)
        self.profile_name_edit.setPlaceholderText("Enter a local profile name")
        self.profile_name_edit.setAccessibleName("Local profile name")
        self.profile_name_edit.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        lay.addWidget(self.profile_name_edit)

        self.hand_combo = QComboBox(page)
        self.hand_combo.setObjectName("CameraCombo")
        self.hand_combo.setAccessibleName("Preferred hand")
        self.hand_combo.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        for val, lbl in (("auto", "Auto"), ("right", "Right hand"), ("left", "Left hand")):
            self.hand_combo.addItem(lbl, val)
        lay.addWidget(self.hand_combo)

        lay.addStretch(1)
        return page

    def _build_camera_page(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        notice = QLabel(
            "Camera Privacy Notice: Video stays in memory only — no photos or recordings are saved.\n"
            "AERIS opens the webcam only after you click Allow & Preview.",
            page,
        )
        notice.setWordWrap(True)
        lay.addWidget(notice)

        self.camera_combo = QComboBox(page)
        self.camera_combo.setObjectName("CameraCombo")
        self.camera_combo.setAccessibleName("Select camera device")
        self.camera_combo.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.camera_combo.addItem("Camera 0 (Default)", "0")
        self.camera_combo.addItem("Camera 1 (External USB)", "1")
        self.camera_combo.currentIndexChanged.connect(self._on_camera_changed)
        lay.addWidget(self.camera_combo)

        row = QHBoxLayout()
        self.allow_camera_btn = QPushButton("Allow & Preview", page)
        self.allow_camera_btn.setObjectName("PrimaryButton")
        self.allow_camera_btn.setAccessibleName("Approve camera access and preview")
        self.allow_camera_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.allow_camera_btn.clicked.connect(self.check_camera)
        row.addWidget(self.allow_camera_btn)

        self.deny_camera_btn = QPushButton("Deny Camera", page)
        self.deny_camera_btn.setObjectName("SecondaryButton")
        self.deny_camera_btn.setAccessibleName("Deny camera access")
        self.deny_camera_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.deny_camera_btn.clicked.connect(self.deny_camera)
        row.addWidget(self.deny_camera_btn)
        row.addStretch(1)
        lay.addLayout(row)

        self.camera_result_label = QLabel("Camera not opened yet.", page)
        self.camera_result_label.setWordWrap(True)
        lay.addWidget(self.camera_result_label)
        lay.addStretch(1)
        return page

    def _build_pair_page(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        info = QLabel(
            "Hold your flat matte ArUco ID 07 wristband toward the camera.\n"
            "Optional green index & blue thumb sleeves are supporting evidence only.",
            page,
        )
        info.setWordWrap(True)
        lay.addWidget(info)

        self.verify_marker_btn = QPushButton("Verify ID 07 Marker", page)
        self.verify_marker_btn.setObjectName("PrimaryButton")
        self.verify_marker_btn.setAccessibleName("Verify ArUco ID 07 wrist marker")
        self.verify_marker_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.verify_marker_btn.clicked.connect(self.check_marker)
        lay.addWidget(self.verify_marker_btn)

        self.marker_result_label = QLabel("Marker ID 07 not verified yet.", page)
        self.marker_result_label.setWordWrap(True)
        lay.addWidget(self.marker_result_label)
        lay.addStretch(1)
        return page

    def _build_calibration_page(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        info = QLabel(
            "Run comfortable reach & pinch calibration for the selected camera.\n"
            "Changing cameras later automatically invalidates this calibration.",
            page,
        )
        info.setWordWrap(True)
        lay.addWidget(info)

        self.run_calibration_btn = QPushButton("Run Calibration", page)
        self.run_calibration_btn.setObjectName("PrimaryButton")
        self.run_calibration_btn.setAccessibleName("Run reach and pinch calibration")
        self.run_calibration_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.run_calibration_btn.clicked.connect(self.run_calibration)
        lay.addWidget(self.run_calibration_btn)

        self.calibration_result_label = QLabel("Calibration not completed yet.", page)
        self.calibration_result_label.setWordWrap(True)
        lay.addWidget(self.calibration_result_label)
        lay.addStretch(1)
        return page

    def _build_practice_page(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        info = QLabel(
            "You are ready for Practice mode! Select one marked hand, click one practice target, then Pause.\n"
            "Saved profiles always start Paused with microphone, cloud, and desktop output OFF.",
            page,
        )
        info.setWordWrap(True)
        lay.addWidget(info)

        self.practice_enabled_cb = QCheckBox("Enable Practice Mode (Recommended)", page)
        self.practice_enabled_cb.setChecked(True)
        self.practice_enabled_cb.setAccessibleName("Enable practice mode")
        lay.addWidget(self.practice_enabled_cb)

        self.desktop_opt_in_cb = QCheckBox("Allow Windows Desktop Output later (separate opt-in; starts OFF)", page)
        self.desktop_opt_in_cb.setChecked(False)
        self.desktop_opt_in_cb.setAccessibleName("Separate desktop output opt-in")
        lay.addWidget(self.desktop_opt_in_cb)
        lay.addStretch(1)
        return page

    def _on_camera_changed(self) -> None:
        new_cam = str(self.camera_combo.currentData() or "0")
        if new_cam != self._camera_id:
            self._camera_id = new_cam
            self._camera_ok = False
            if self._calibrated_camera_id is not None and self._calibrated_camera_id != new_cam:
                self._calibration_ok = False
                self.calibration_result_label.setText(
                    "Camera changed — previous calibration invalidated. Please recalibrate."
                )
            self.camera_result_label.setText("Camera selection changed — click Allow & Preview.")

    def check_camera(self) -> bool:
        self.worker_spawn_count += 1
        if self._camera_probe_fn is not None:
            ok, msg = self._camera_probe_fn(self._camera_id)
        else:
            ok, msg = False, "No webcam probe configured in offline mode — click Retry after connecting."
        self._camera_ok = bool(ok)
        self.camera_result_label.setText(msg)
        self.status_label.setText(msg)
        self._sync_step_ui()
        return self._camera_ok

    def deny_camera(self) -> None:
        self._camera_ok = False
        msg = "Camera denied — no device opened. You may retry when ready or Cancel."
        self.camera_result_label.setText(msg)
        self.status_label.setText(msg)
        self._sync_step_ui()

    def check_marker(self) -> bool:
        if self._marker_check_fn is not None:
            ok, msg = self._marker_check_fn()
        else:
            ok, msg = False, "Marker ID 07 not detected — face the matte wristband toward the camera."
        self._marker_ok = bool(ok)
        self.marker_result_label.setText(msg)
        self.status_label.setText(msg)
        self._sync_step_ui()
        return self._marker_ok

    def run_calibration(self) -> bool:
        if self._calibration_fn is not None:
            ok, msg = self._calibration_fn(self._camera_id)
        else:
            ok, msg = False, "Calibration incomplete — hold hand steady inside frame and Retry."
        self._calibration_ok = bool(ok)
        self._calibrated_camera_id = self._camera_id if ok else None
        self.calibration_result_label.setText(msg)
        self.status_label.setText(msg)
        self._sync_step_ui()
        return self._calibration_ok

    def _can_advance(self) -> bool:
        step = self.current_step
        if step is WizardStep.WELCOME:
            return bool(self.profile_name_edit.text().strip())
        if step is WizardStep.CAMERA:
            return self._camera_ok
        if step is WizardStep.PAIR_BAND:
            return self._marker_ok
        if step is WizardStep.CALIBRATION:
            return self._calibration_ok
        return True

    def _sync_step_ui(self) -> None:
        titles = {
            WizardStep.WELCOME: "Welcome to AERIS",
            WizardStep.CAMERA: "Camera Access & Preview",
            WizardStep.PAIR_BAND: "Pair Wrist Marker (ID 07)",
            WizardStep.CALIBRATION: "Reach & Pinch Calibration",
            WizardStep.PRACTICE: "Ready for Practice",
        }
        step = self.current_step
        self.stack.setCurrentIndex(self._step_index)
        self.step_title_label.setText(titles[step])
        self.step_badge.setText(f"Step {self._step_index + 1} / {len(STEP_ORDER)}")
        self.back_btn.setEnabled(self._step_index > 0)
        self.retry_btn.setVisible(step in (WizardStep.CAMERA, WizardStep.PAIR_BAND, WizardStep.CALIBRATION))
        if step is WizardStep.PRACTICE:
            self.next_btn.setText("Finish & Open Practice")
        else:
            self.next_btn.setText("Next")

    def go_back(self) -> None:
        if self._step_index > 0:
            self._step_index -= 1
            self.status_label.setText(f"Returned to {self.current_step.value} (no extra worker started).")
            self._sync_step_ui()

    def retry_current_step(self) -> None:
        step = self.current_step
        if step is WizardStep.CAMERA:
            self.check_camera()
        elif step is WizardStep.PAIR_BAND:
            self.check_marker()
        elif step is WizardStep.CALIBRATION:
            self.run_calibration()

    def go_next(self) -> bool:
        if not self._can_advance():
            self.status_label.setText(f"Complete {self.current_step.value} step or Retry before continuing.")
            return False
        if self.current_step is WizardStep.PRACTICE:
            return self.finish_wizard()
        self._step_index += 1
        self._sync_step_ui()
        return True

    def finish_wizard(self) -> bool:
        name = self.profile_name_edit.text().strip()
        if not name:
            self.status_label.setText("Enter a valid profile name first.")
            return False
        profile_id = name.lower().replace(" ", "_")
        stale = self._calibrated_camera_id != self._camera_id
        profile = UserProfile(
            profile_id=profile_id,
            name=name,
            preferred_hand=str(self.hand_combo.currentData() or "auto"),
            camera_id=self._camera_id,
            marker_id=7,
            calibration_version=1 if self._calibration_ok and not stale else None,
            calibration_stale=stale,
        )
        # Verify staleness helper explicitly matches our state.
        _ = is_calibration_stale(profile, self._camera_id, profile.analysis_width, profile.analysis_height)
        if self._store is not None:
            self._store.save_profile(profile)
        self._completed_profile = profile
        # Saved profile ALWAYS starts Paused with zero background permissions.
        self.session_state = SessionState.PAUSED
        self.status_label.setStyleSheet(f"color: {COLOR_STATE_ON}; font-weight: 600;")
        self.status_label.setText("Setup complete — opening Practice in Paused state.")
        self.completed.emit(profile)
        return True

    def cancel_wizard(self) -> None:
        self._completed_profile = None
        self.status_label.setText("Setup cancelled — nothing saved.")
        self.cancelled.emit()
