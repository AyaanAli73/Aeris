"""Offscreen Qt tests for the AERIS Phase 2 Part 2.1 dashboard layout.

Verifies construction, Paused labels, left navigation pages, responsive
resizing (1366x768 and minimum 960x600) with Stop always visible, real local
pause behavior on Stop, keyboard focus / accessible names, and confirms that
construction and navigation never import or invoke OpenCV VideoCapture.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from aeris.control.session import Session, SessionState
from aeris.startup import build_startup_report
from aeris.ui.dashboard import NAV_PAGES, AerisDashboard
from aeris.ui.theme import (
    DEFAULT_WINDOW_HEIGHT,
    DEFAULT_WINDOW_WIDTH,
    MIN_WINDOW_HEIGHT,
    MIN_WINDOW_WIDTH,
    build_stylesheet,
)


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_dashboard(qt_app: QApplication) -> AerisDashboard:
    del qt_app
    report = build_startup_report()
    window = AerisDashboard(report=report)
    window.show()
    QApplication.processEvents()
    return window


def test_theme_tokens_and_stylesheet() -> None:
    assert MIN_WINDOW_WIDTH >= 800
    assert MIN_WINDOW_HEIGHT >= 500
    assert DEFAULT_WINDOW_WIDTH == 1366
    assert DEFAULT_WINDOW_HEIGHT == 768
    qss = build_stylesheet()
    assert "#14B8A6" in qss
    assert "#StopButton" in qss
    assert "#CameraPanel" in qss


def test_dashboard_starts_paused_with_expected_labels(qt_app: QApplication) -> None:
    window = _make_dashboard(qt_app)
    try:
        assert window.session.state is SessionState.PAUSED
        assert window.state_label.text() == "Paused"
        assert "OFF" in window.camera_status_label.text()
        assert "OFF" in window.camera_header_badge.text()
        assert window.practice_label.text() == "ON"
        assert window.hand_label.text() == "None selected"
        assert window.held_inputs_label.text() == "None"
        assert window.mic_label.text() == "OFF"
        assert window.cloud_label.text() == "OFF"
        assert window.desktop_label.text() == "OFF"
        assert list(window.nav_buttons.keys()) == [
            "Overview",
            "Calibration",
            "Gestures",
            "Keyboard",
            "Settings",
        ]
        assert "cv2" not in sys.modules
    finally:
        window.close()


def test_navigation_pages_and_no_video_capture(qt_app: QApplication) -> None:
    window = _make_dashboard(qt_app)
    try:
        for idx, (label, _title, _detail) in enumerate(NAV_PAGES):
            btn = window.nav_buttons[label]
            btn.click()
            QApplication.processEvents()
            assert btn.isChecked()
            assert window.page_stack.currentIndex() == idx
            assert window.page_heading_label.text() == label
            assert window.stop_button.isVisible()
            assert window.camera_header_badge.isVisible()

        assert "cv2" not in sys.modules
    finally:
        window.close()


@pytest.mark.parametrize(
    ("width", "height"),
    [
        (DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT),
        (MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT),
    ],
)
def test_stop_remains_visible_on_resize(
    qt_app: QApplication,
    width: int,
    height: int,
) -> None:
    window = _make_dashboard(qt_app)
    try:
        window.resize(width, height)
        QApplication.processEvents()

        assert window.stop_button.isVisible()
        assert window.camera_header_badge.isVisible()
        top_left = window.stop_button.mapTo(window, window.stop_button.rect().topLeft())
        bottom_right = window.stop_button.mapTo(window, window.stop_button.rect().bottomRight())
        assert top_left.x() >= 0
        assert top_left.y() >= 0
        assert bottom_right.x() <= window.width()
        assert bottom_right.y() <= window.height()
    finally:
        window.close()


def test_stop_button_pauses_and_clears_session_state(qt_app: QApplication) -> None:
    window = _make_dashboard(qt_app)
    try:
        active_session = Session(
            state=SessionState.ACTIVE,
            selected_hand="ID 07",
            held_inputs=("primary_click",),
            settings=window.session.settings,
        )
        window.set_session_for_testing(active_session)
        assert window.state_label.text() == "Active"
        assert window.hand_label.text() == "ID 07"
        assert window.held_inputs_label.text() == "primary_click"

        window.stop_button.click()
        QApplication.processEvents()

        assert window.session.state is SessionState.PAUSED
        assert window.session.selected_hand is None
        assert window.session.held_inputs == ()
        assert window.state_label.text() == "Paused"
        assert window.hand_label.text() == "None selected"
        assert window.held_inputs_label.text() == "None"
    finally:
        window.close()


def test_accessibility_and_keyboard_focus(qt_app: QApplication) -> None:
    window = _make_dashboard(qt_app)
    try:
        assert window.stop_button.focusPolicy() == Qt.FocusPolicy.StrongFocus
        assert window.stop_button.accessibleName() != ""
        for label, btn in window.nav_buttons.items():
            assert btn.focusPolicy() == Qt.FocusPolicy.StrongFocus
            assert label.lower() in btn.accessibleName().lower()
    finally:
        window.close()
