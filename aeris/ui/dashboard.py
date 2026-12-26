"""AERIS Phase 2 dashboard window (PySide6).

Provides the responsive shell layout:
- Left navigation rail: Overview, Calibration, Gestures, Keyboard, Settings
- Centre area: dark idle camera preview placeholder and unavailable future pages
- Right high-contrast status panel: live session state, camera state, safety
  flags, and a permanently visible local Stop (pause) button.

Does NOT open cameras, load hand models, inject OS input events, or contact
external services.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import QAbstractNativeEventFilter, Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from aeris.capture.camera import CameraProvider
from aeris.control.session import ControlEvent, ControlStateMachine, Session, SessionState
from aeris.outputs.hotkeys import (
    DEFAULT_STOP_HOTKEY,
    WM_HOTKEY,
    EmergencyStopController,
    HotkeyBackend,
    HotkeyRegistrationResult,
    HotkeyStatus,
    Win32HotkeyBackend,
)
from aeris.startup import StartupReport, build_startup_report
from aeris.ui.camera_setup import CameraSetupPanel
from aeris.ui.theme import (
    DEFAULT_WINDOW_HEIGHT,
    DEFAULT_WINDOW_WIDTH,
    MIN_WINDOW_HEIGHT,
    MIN_WINDOW_WIDTH,
    NAV_RAIL_MAX_WIDTH,
    NAV_RAIL_MIN_WIDTH,
    STATUS_PANEL_MAX_WIDTH,
    STATUS_PANEL_MIN_WIDTH,
    build_stylesheet,
)

NAV_PAGES: tuple[tuple[str, str, str], ...] = (
    (
        "Overview",
        "Camera preview idle — no device opened",
        "Preview will appear here only after you explicitly select a webcam and start preview in a later Phase 2 part.",
    ),
    (
        "Calibration",
        "Calibration — Unavailable in Part 2.1",
        "Camera framing, ID 07 wrist marker verification, and practice-window calibration are planned for later phases.",
    ),
    (
        "Gestures",
        "Gestures — Unavailable in Part 2.1",
        "MediaPipe hand landmarks, green index / blue thumb confirmation, and pinch detection are planned for Phases 3-8.",
    ),
    (
        "Keyboard",
        "Virtual Keyboard — Unavailable in Part 2.1",
        "Touchless virtual keyboard controls are planned after the core practice-window demonstration.",
    ),
    (
        "Settings",
        "Settings — Read-only in Part 2.1",
        "Phase 2 keeps practice mode ON and camera, microphone, cloud, and desktop output OFF at startup.",
    ),
)


def _on_off(flag: bool) -> str:
    return "ON" if flag else "OFF"


class AerisDashboard(QMainWindow):
    """Main desktop window for AERIS starting paused with no device access."""

    def __init__(
        self,
        report: StartupReport | None = None,
        camera_provider: CameraProvider | None = None,
        hotkey_backend: HotkeyBackend | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._report = report if report is not None else build_startup_report()
        self._state_machine = ControlStateMachine(self._report.session)
        self._session: Session = self._state_machine.session
        self._camera_provider = camera_provider
        self._camera_status_text = "ON" if self._session.settings.camera_enabled else "OFF — Idle"
        self.preferred_camera_index: int | None = None
        self.emergency_stop: EmergencyStopController | None = (
            EmergencyStopController(hotkey_backend, self.emergency_stop_triggered)
            if hotkey_backend is not None
            else None
        )
        self._hotkey_status_text = "Not registered"

        self.setWindowTitle("AERIS — Touchless Computer Control")
        self.setMinimumSize(MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT)
        self.resize(DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT)
        self.setStyleSheet(build_stylesheet())

        self.nav_buttons: dict[str, QPushButton] = {}

        root = QWidget(self)
        root.setObjectName("RootWidget")
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        root_layout.addWidget(self._build_nav_rail(), 0)
        root_layout.addWidget(self._build_centre_stack(), 1)
        root_layout.addWidget(self._build_status_panel(), 0)

        self.setCentralWidget(root)
        self._select_page(0)
        self._refresh_status_labels()

    @property
    def session(self) -> Session:
        """Current immutable session snapshot displayed by the dashboard."""
        return self._session

    @property
    def report(self) -> StartupReport:
        """Startup report used to initialize the dashboard."""
        return self._report

    def _build_nav_rail(self) -> QFrame:
        rail = QFrame(self)
        rail.setObjectName("NavRail")
        rail.setMinimumWidth(NAV_RAIL_MIN_WIDTH)
        rail.setMaximumWidth(NAV_RAIL_MAX_WIDTH)
        rail.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)

        layout = QVBoxLayout(rail)
        layout.setContentsMargins(14, 18, 14, 16)
        layout.setSpacing(6)

        brand = QLabel("AERIS", rail)
        brand.setObjectName("BrandTitle")
        brand.setAccessibleName("AERIS brand title")
        layout.addWidget(brand)

        subtitle = QLabel("Practice Workspace", rail)
        subtitle.setObjectName("BrandSubtitle")
        layout.addWidget(subtitle)
        layout.addSpacing(14)

        for idx, (label, _title, _detail) in enumerate(NAV_PAGES):
            btn = QPushButton(label, rail)
            btn.setProperty("class", "nav-button")
            btn.setCheckable(True)
            btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            btn.setAccessibleName(f"{label} navigation page")
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn.clicked.connect(lambda _checked=False, page_idx=idx: self._select_page(page_idx))
            self.nav_buttons[label] = btn
            layout.addWidget(btn)

        layout.addStretch(1)

        self.setup_wizard_button = QPushButton("Setup Wizard", rail)
        self.setup_wizard_button.setObjectName("SecondaryButton")
        self.setup_wizard_button.setAccessibleName("Open guided first-run setup wizard")
        self.setup_wizard_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setup_wizard_button.clicked.connect(lambda: self.open_setup_wizard())
        layout.addWidget(self.setup_wizard_button)

        footer = QLabel("Local only • No devices active", rail)
        footer.setObjectName("MutedNote")
        footer.setWordWrap(True)
        layout.addWidget(footer)

        return rail

    def _build_centre_stack(self) -> QWidget:
        container = QWidget(self)
        container.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        outer = QVBoxLayout(container)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(10)

        # Persistent camera status bar above the centre stack.
        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(8)

        self.page_heading_label = QLabel("Overview", container)
        self.page_heading_label.setObjectName("PanelHeading")
        header_row.addWidget(self.page_heading_label, 1)

        self.camera_header_badge = QLabel("Camera: OFF — Idle", container)
        self.camera_header_badge.setObjectName("CameraBadge")
        self.camera_header_badge.setAccessibleName("Camera status indicator")
        header_row.addWidget(self.camera_header_badge, 0)

        outer.addLayout(header_row)

        self.page_stack = QStackedWidget(container)
        self.page_stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        for idx, (label, title_text, detail_text) in enumerate(NAV_PAGES):
            if idx == 0:
                self.camera_setup_panel = CameraSetupPanel(
                    provider=self._camera_provider,
                    parent=self,
                )
                self.camera_setup_panel.camera_status_changed.connect(
                    self._on_camera_status_changed
                )
                self.camera_setup_panel.device_preference_changed.connect(
                    self._on_device_preference_changed
                )
                page = self.camera_setup_panel
            else:
                page = self._build_unavailable_page(label, title_text, detail_text)
            self.page_stack.addWidget(page)

        outer.addWidget(self.page_stack, 1)
        return container

    def _build_preview_placeholder(self, title_text: str, detail_text: str) -> QFrame:
        panel = QFrame(self)
        panel.setObjectName("CameraPanel")
        panel.setAccessibleName("Idle camera preview placeholder")
        panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(10)
        layout.addStretch(1)

        title = QLabel(title_text, panel)
        title.setObjectName("PreviewTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setWordWrap(True)
        layout.addWidget(title)

        detail = QLabel(detail_text, panel)
        detail.setObjectName("PreviewDetail")
        detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        detail.setWordWrap(True)
        layout.addWidget(detail)

        layout.addStretch(1)
        return panel

    def _build_unavailable_page(
        self,
        label: str,
        title_text: str,
        detail_text: str,
    ) -> QFrame:
        card = QFrame(self)
        card.setObjectName("PageCard")
        card.setAccessibleName(f"{label} unavailable page")
        card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        layout = QVBoxLayout(card)
        layout.setContentsMargins(28, 28, 28, 28)
        layout.setSpacing(10)
        layout.addStretch(1)

        title = QLabel(title_text, card)
        title.setObjectName("PreviewTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setWordWrap(True)
        layout.addWidget(title)

        detail = QLabel(detail_text, card)
        detail.setObjectName("PreviewDetail")
        detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        detail.setWordWrap(True)
        layout.addWidget(detail)

        layout.addStretch(1)
        return card

    def _build_status_panel(self) -> QFrame:
        panel = QFrame(self)
        panel.setObjectName("StatusPanel")
        panel.setMinimumWidth(STATUS_PANEL_MIN_WIDTH)
        panel.setMaximumWidth(STATUS_PANEL_MAX_WIDTH)
        panel.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 18, 16, 16)
        layout.setSpacing(8)

        heading = QLabel("Status", panel)
        heading.setObjectName("PanelHeading")
        layout.addWidget(heading)
        layout.addSpacing(4)

        self.state_label = self._add_status_row(layout, "Session state", "SessionStateValue")
        self.camera_status_label = self._add_status_row(layout, "Camera")
        self.practice_label = self._add_status_row(layout, "Practice mode")
        self.hand_label = self._add_status_row(layout, "Control hand")
        self.held_inputs_label = self._add_status_row(layout, "Held inputs")
        self.mic_label = self._add_status_row(layout, "Microphone")
        self.cloud_label = self._add_status_row(layout, "Cloud")
        self.desktop_label = self._add_status_row(layout, "Desktop output")
        self.hotkey_status_label = self._add_status_row(layout, "Emergency shortcut")

        if self._report.fallback_used:
            self.fallback_note = QLabel("Config: Fallback to safe defaults", panel)
            self.fallback_note.setObjectName("MutedNote")
            self.fallback_note.setWordWrap(True)
            layout.addWidget(self.fallback_note)
        else:
            self.fallback_note = None

        layout.addStretch(1)

        self.stop_action_note = QLabel("Ready — control is paused.", panel)
        self.stop_action_note.setObjectName("MutedNote")
        self.stop_action_note.setWordWrap(True)
        layout.addWidget(self.stop_action_note)

        self.stop_button = QPushButton("Stop", panel)
        self.stop_button.setObjectName("StopButton")
        self.stop_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.stop_button.setAccessibleName("Stop and pause control")
        self.stop_button.setAccessibleDescription(
            "Immediately pauses the local session, clears selected hand, and releases held inputs."
        )
        self.stop_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.stop_button.clicked.connect(self.stop_control)
        layout.addWidget(self.stop_button)

        return panel

    def _add_status_row(
        self,
        parent_layout: QVBoxLayout,
        key_text: str,
        value_object_name: str = "StatusValue",
    ) -> QLabel:
        key_label = QLabel(key_text, self)
        key_label.setObjectName("StatusKey")
        val_label = QLabel("", self)
        val_label.setObjectName(value_object_name)
        val_label.setAccessibleName(f"{key_text} value")
        val_label.setWordWrap(True)
        parent_layout.addWidget(key_label)
        parent_layout.addWidget(val_label)
        parent_layout.addSpacing(2)
        return val_label

    def open_setup_wizard(self, profile_store: object | None = None):
        """Launch the linear first-run SetupWizard without opening devices."""
        from aeris.ui.setup_wizard import SetupWizard

        wiz = SetupWizard(profile_store=profile_store, parent=None)  # type: ignore[arg-type]
        wiz.resize(860, 560)
        wiz.show()
        self._active_wizard = wiz
        return wiz

    def _select_page(self, index: int) -> None:
        self.page_stack.setCurrentIndex(index)
        label = NAV_PAGES[index][0]
        for name, btn in self.nav_buttons.items():
            btn.setChecked(name == label)
        self.page_heading_label.setText(label)

    def _on_camera_status_changed(self, badge_text: str, _preview_active: bool) -> None:
        self._camera_status_text = badge_text
        self._refresh_status_labels()

    def _on_device_preference_changed(self, device_index: int) -> None:
        self.preferred_camera_index = device_index

    def _refresh_status_labels(self) -> None:
        settings = self._session.settings
        camera_text = self._camera_status_text
        hand_text = self._session.selected_hand or "None selected"
        held_text = ", ".join(self._session.held_inputs) if self._session.held_inputs else "None"

        self.state_label.setText(self._session.state.value)
        self.camera_status_label.setText(camera_text)
        self.camera_header_badge.setText(f"Camera: {camera_text}")
        self.practice_label.setText(_on_off(settings.practice_mode))
        self.hand_label.setText(hand_text)
        self.held_inputs_label.setText(held_text)
        self.mic_label.setText(_on_off(settings.microphone_enabled))
        self.cloud_label.setText(_on_off(settings.cloud_enabled))
        self.desktop_label.setText(_on_off(settings.desktop_output_enabled))
        if hasattr(self, "hotkey_status_label"):
            self.hotkey_status_label.setText(self._hotkey_status_text)

    def register_emergency_hotkey(
        self,
        shortcut: str = DEFAULT_STOP_HOTKEY,
    ) -> HotkeyRegistrationResult | None:
        """Attempt to register the global emergency stop shortcut."""
        if self.emergency_stop is None:
            self._hotkey_status_text = "Unavailable (no hotkey backend)"
            self._refresh_status_labels()
            return None
        result = self.emergency_stop.register(shortcut)
        if result.status is HotkeyStatus.REGISTERED:
            self._hotkey_status_text = f"{result.shortcut} (Registered)"
        elif result.status is HotkeyStatus.CONFLICT:
            self._hotkey_status_text = f"{result.shortcut} conflict — pick alternative"
        else:
            self._hotkey_status_text = f"{result.shortcut} ({result.status.value})"
        self._refresh_status_labels()
        return result

    def desktop_control_allowed(self) -> bool:
        """True only if emergency hotkey registered AND practice stop verified."""
        return (
            self.emergency_stop is not None
            and self.emergency_stop.can_enable_desktop_control()
        )

    def emergency_stop_triggered(self) -> None:
        """Emergency stop handler: forces Stopped, bumps epoch, releases camera."""
        if hasattr(self, "camera_setup_panel"):
            self.camera_setup_panel.release_camera(emit_idle=False)
        self._camera_status_text = "OFF — Idle"
        res = self._state_machine.transition(ControlEvent.STOP)
        self._session = res.session
        self._refresh_status_labels()
        self.stop_action_note.setText("Emergency stop triggered — restart manually.")

    def stop_control(self) -> None:
        """Local pause command: releases camera, sets Paused, clears hand and held inputs."""
        if hasattr(self, "camera_setup_panel"):
            self.camera_setup_panel.release_camera(emit_idle=False)
        self._camera_status_text = "OFF — Idle"
        self._session = Session(
            state=SessionState.PAUSED,
            selected_hand=None,
            held_inputs=(),
            settings=self._session.settings,
            epoch=self._session.epoch,
            mode=self._session.mode,
        )
        self._refresh_status_labels()
        self.stop_action_note.setText("Paused locally — hand cleared and inputs released.")

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if hasattr(self, "camera_setup_panel"):
            self.camera_setup_panel.release_camera(emit_idle=False)
        if self.emergency_stop is not None:
            self.emergency_stop.unregister()
        super().closeEvent(event)

    def set_session_for_testing(self, session: Session) -> None:
        """Update displayed session snapshot (used by automated tests)."""
        self._session = session
        self._refresh_status_labels()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aeris.ui",
        description="Launch the AERIS Phase 2 dashboard (starts paused, no webcam opened).",
    )
    parser.add_argument(
        "--config",
        dest="config_path",
        default=None,
        metavar="PATH",
        help="Optional path to an explicit UTF-8 JSON configuration file.",
    )
    return parser


class _Win32HotkeyEventFilter(QAbstractNativeEventFilter):
    """Routes Win32 WM_HOTKEY messages from the Qt event loop to EmergencyStopController."""

    def __init__(self, controller: EmergencyStopController) -> None:
        super().__init__()
        self._controller = controller

    def nativeEventFilter(self, event_type: object, message: object) -> tuple[bool, int]:  # noqa: N802
        if sys.platform.startswith("win") and event_type in (b"windows_generic_MSG", "windows_generic_MSG"):
            try:
                import ctypes
                from ctypes import wintypes

                msg = ctypes.cast(int(message), ctypes.POINTER(wintypes.MSG)).contents  # type: ignore[arg-type]
                if msg.message == WM_HOTKEY and self._controller.handle_hotkey_message(int(msg.wParam)):
                    return True, 0
            except Exception:  # noqa: BLE001
                return False, 0
        return False, 0


def run_dashboard(argv: Sequence[str] | None = None) -> int:
    """Deliberate GUI entry point for the AERIS dashboard."""
    args = _build_parser().parse_args(argv)
    report = build_startup_report(args.config_path)
    if report.warning:
        print(report.warning, file=sys.stderr)

    app = QApplication.instance()
    owns_app = app is None
    if owns_app:
        app = QApplication(sys.argv[:1])

    window = AerisDashboard(report=report, hotkey_backend=Win32HotkeyBackend())
    window.register_emergency_hotkey(DEFAULT_STOP_HOTKEY)
    event_filter = (
        _Win32HotkeyEventFilter(window.emergency_stop)
        if window.emergency_stop is not None
        else None
    )
    if event_filter is not None and app is not None:
        app.installNativeEventFilter(event_filter)
    window.show()
    if owns_app:
        return int(app.exec())
    return 0


if __name__ == "__main__":
    raise SystemExit(run_dashboard())
