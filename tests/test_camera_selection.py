"""Tests for AERIS Phase 2 Part 2.2: camera access explanation and selection.

Uses deterministic FakeCameraProvider and a mocked cv2 module — never opens a
physical webcam or requests OS permissions.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from aeris.capture.camera import (
    BACKEND_DETECTION_LIMITATIONS,
    CameraDevice,
    CameraStatus,
    FakeCameraProvider,
    OpenCVCameraProvider,
    describe_camera_status,
)
from aeris.control.session import SessionState
from aeris.startup import build_startup_report
from aeris.ui.dashboard import AerisDashboard
from aeris.ui.theme import MIN_WINDOW_HEIGHT, MIN_WINDOW_WIDTH


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_dashboard(provider: FakeCameraProvider) -> AerisDashboard:
    window = AerisDashboard(report=build_startup_report(), camera_provider=provider)
    window.show()
    QApplication.processEvents()
    return window


def test_status_messages_are_distinct() -> None:
    statuses = [
        CameraStatus.IDLE,
        CameraStatus.OK,
        CameraStatus.NO_DEVICE,
        CameraStatus.ACCESS_DENIED,
        CameraStatus.BUSY,
        CameraStatus.OPEN_FAILED,
    ]
    messages = [describe_camera_status(s, "USB Cam") for s in statuses]
    assert len(set(messages)) == len(statuses)
    assert "privacy" in describe_camera_status(CameraStatus.ACCESS_DENIED, "USB Cam").lower()
    assert "busy" in describe_camera_status(CameraStatus.BUSY, "USB Cam").lower()
    assert "no camera" in describe_camera_status(CameraStatus.NO_DEVICE).lower()
    assert "generic open failure" in describe_camera_status(CameraStatus.OPEN_FAILED, "USB Cam").lower()
    assert "isOpened" in BACKEND_DETECTION_LIMITATIONS


def test_opencv_provider_probes_bounded_and_releases_immediately() -> None:
    events: list[tuple[str, int]] = []

    class FakeCap:
        def __init__(self, index: int, backend: int) -> None:
            self.index = index
            self.backend = backend
            self._open = index == 1
            events.append(("open", index))

        def isOpened(self) -> bool:  # noqa: N802
            return self._open

        def read(self) -> tuple[bool, object]:
            return self._open, object()

        def release(self) -> None:
            self._open = False
            events.append(("release", self.index))

    fake_cv2 = SimpleNamespace(
        CAP_DSHOW=700,
        CAP_ANY=0,
        VideoCapture=lambda idx, backend: FakeCap(idx, backend),
    )
    provider = OpenCVCameraProvider(cv2_loader=lambda: fake_cv2, platform_name="win32")
    devices = provider.list_devices(max_devices=3)
    assert len(devices) == 1
    assert devices[0].index == 1
    assert devices[0].backend == "opencv-dshow"
    # Every probe capture must be released immediately.
    assert events == [
        ("open", 0),
        ("release", 0),
        ("open", 1),
        ("release", 1),
        ("open", 2),
        ("release", 2),
    ]


def test_no_camera_opens_at_dashboard_launch(qt_app: QApplication) -> None:
    del qt_app
    provider = FakeCameraProvider(
        devices=[CameraDevice(index=0, label="Built-in Cam")],
        open_outcomes=[CameraStatus.OK],
    )
    window = _make_dashboard(provider)
    try:
        assert provider.list_calls == 0
        assert provider.open_calls == 0
        assert window.session.state is SessionState.PAUSED
        assert "locally" in window.camera_setup_panel.reason_label.text().lower()
        assert "not required" in window.camera_setup_panel.reason_label.text().lower()
        assert "cv2" not in sys.modules
    finally:
        window.close()


def test_empty_device_list_shows_no_device_and_retry(qt_app: QApplication) -> None:
    del qt_app
    provider = FakeCameraProvider(devices=[])
    window = _make_dashboard(provider)
    try:
        window.camera_setup_panel.start_button.click()
        QApplication.processEvents()

        assert provider.list_calls == 1
        assert provider.open_calls == 0
        assert window.camera_setup_panel.last_status is CameraStatus.NO_DEVICE
        assert "no camera" in window.camera_setup_panel.status_message_label.text().lower()
        assert window.camera_setup_panel.retry_button.isVisible()
        assert window.session.state is SessionState.PAUSED
    finally:
        window.close()


def test_denied_access_allows_settings_and_stop(qt_app: QApplication) -> None:
    del qt_app
    provider = FakeCameraProvider(
        devices=[CameraDevice(index=0, label="USB Cam")],
        open_outcomes=[CameraStatus.ACCESS_DENIED],
    )
    window = _make_dashboard(provider)
    try:
        window.camera_setup_panel.start_button.click()
        QApplication.processEvents()

        assert window.camera_setup_panel.last_status is CameraStatus.ACCESS_DENIED
        assert "denied" in window.camera_setup_panel.status_message_label.text().lower()
        assert window.camera_setup_panel.retry_button.isVisible()
        assert "Access denied" in window.camera_header_badge.text()

        # Settings still opens after denied camera access.
        window.nav_buttons["Settings"].click()
        QApplication.processEvents()
        assert window.page_heading_label.text() == "Settings"
        assert window.nav_buttons["Settings"].isChecked()

        # Stop still works and resets camera state to idle & session Paused.
        window.stop_button.click()
        QApplication.processEvents()
        assert window.session.state is SessionState.PAUSED
        assert "OFF — Idle" in window.camera_header_badge.text()
    finally:
        window.close()


@pytest.mark.parametrize(
    ("status", "expected_word"),
    [
        (CameraStatus.BUSY, "busy"),
        (CameraStatus.OPEN_FAILED, "generic open failure"),
    ],
)
def test_busy_and_generic_failure_messages(
    qt_app: QApplication,
    status: CameraStatus,
    expected_word: str,
) -> None:
    del qt_app
    provider = FakeCameraProvider(
        devices=[CameraDevice(index=0, label="USB Cam")],
        open_outcomes=[status],
    )
    window = _make_dashboard(provider)
    try:
        window.camera_setup_panel.start_button.click()
        QApplication.processEvents()

        assert window.camera_setup_panel.last_status is status
        assert expected_word in window.camera_setup_panel.status_message_label.text().lower()
        assert window.camera_setup_panel.retry_button.isVisible()
        assert window.session.state is SessionState.PAUSED
    finally:
        window.close()


def test_retry_succeeds_keeps_paused_and_stop_releases_handle(qt_app: QApplication) -> None:
    del qt_app
    provider = FakeCameraProvider(
        devices=[
            CameraDevice(index=0, label="Built-in Cam"),
            CameraDevice(index=2, label="External Cam"),
        ],
        open_outcomes=[CameraStatus.BUSY, CameraStatus.OK],
    )
    window = _make_dashboard(provider)
    try:
        panel = window.camera_setup_panel
        panel.refresh_button.click()
        QApplication.processEvents()
        assert panel.device_combo.count() == 2

        # Select second camera (stores preference only).
        panel.device_combo.setCurrentIndex(1)
        QApplication.processEvents()
        assert window.preferred_camera_index == 2
        assert window.session.settings.camera_enabled is False

        # First open fails busy.
        panel.start_button.click()
        QApplication.processEvents()
        assert panel.last_status is CameraStatus.BUSY
        assert panel.retry_button.isVisible()

        # Retry succeeds, keeps session Paused.
        panel.retry_button.click()
        QApplication.processEvents()
        assert panel.last_status is CameraStatus.OK
        assert not panel.retry_button.isVisible()
        assert "Preview Ready" in window.camera_header_badge.text()
        assert window.session.state is SessionState.PAUSED
        assert len(provider.opened_handles) == 1
        assert provider.opened_handles[0].is_opened() is True

        # Stop immediately releases the handle.
        window.stop_button.click()
        QApplication.processEvents()
        assert provider.opened_handles[0].is_opened() is False
        assert provider.opened_handles[0].release_calls == 1
        assert "OFF — Idle" in window.camera_header_badge.text()
    finally:
        window.close()


def test_stop_visible_at_min_size_with_camera_setup(qt_app: QApplication) -> None:
    del qt_app
    provider = FakeCameraProvider(devices=[])
    window = _make_dashboard(provider)
    try:
        window.resize(MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT)
        QApplication.processEvents()
        assert window.stop_button.isVisible()
        bottom_right = window.stop_button.mapTo(window, window.stop_button.rect().bottomRight())
        assert bottom_right.x() <= window.width()
        assert bottom_right.y() <= window.height()
    finally:
        window.close()
