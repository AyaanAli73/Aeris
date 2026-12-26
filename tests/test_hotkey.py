"""Deterministic tests for AERIS Phase 7 Part 7.2: emergency stop hotkey."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from aeris.control.session import SessionState
from aeris.outputs.hotkeys import (
    DEFAULT_STOP_HOTKEY,
    HOTKEY_ID_EMERGENCY_STOP,
    EmergencyStopController,
    FakeHotkeyBackend,
    HotkeyStatus,
    Win32HotkeyBackend,
    parse_hotkey,
)
from aeris.startup import build_startup_report
from aeris.ui.dashboard import AerisDashboard


def test_parse_hotkey_and_idempotent_register_unregister() -> None:
    mods, vk = parse_hotkey(DEFAULT_STOP_HOTKEY)
    assert mods != 0 and vk == 0x79

    fired: list[bool] = []
    backend = FakeHotkeyBackend([HotkeyStatus.REGISTERED])
    ctrl = EmergencyStopController(backend, lambda: fired.append(True))

    r1 = ctrl.register(DEFAULT_STOP_HOTKEY)
    assert r1.status is HotkeyStatus.REGISTERED
    assert r1.desktop_control_allowed is False  # practice stop not yet verified
    assert len(backend.register_calls) == 1

    # Repeated registration for same key is idempotent.
    r2 = ctrl.register(DEFAULT_STOP_HOTKEY)
    assert r2.status is HotkeyStatus.REGISTERED
    assert len(backend.register_calls) == 1

    # Wrong hotkey ID ignored.
    assert ctrl.handle_hotkey_message(9999) is False
    assert fired == []

    # Matching hotkey message fires callback and unlocks practice-verified check.
    assert ctrl.handle_hotkey_message(HOTKEY_ID_EMERGENCY_STOP) is True
    assert fired == [True]
    assert ctrl.can_enable_desktop_control() is True

    # Unregister cleans up and disables desktop permission again.
    ctrl.unregister()
    assert backend.unregister_calls == [HOTKEY_ID_EMERGENCY_STOP]
    assert ctrl.status is HotkeyStatus.UNREGISTERED
    assert ctrl.can_enable_desktop_control() is False


def test_collision_keeps_desktop_disabled_and_allows_alternative() -> None:
    backend = FakeHotkeyBackend([HotkeyStatus.CONFLICT, HotkeyStatus.REGISTERED])
    ctrl = EmergencyStopController(backend, lambda: None)

    conflict = ctrl.register("Ctrl+Alt+F10")
    assert conflict.status is HotkeyStatus.CONFLICT
    assert conflict.desktop_control_allowed is False
    assert "alternative" in conflict.message.lower()

    alt = ctrl.register("Ctrl+Alt+F9")
    assert alt.status is HotkeyStatus.REGISTERED
    assert alt.shortcut == "Ctrl+Alt+F9"
    assert ctrl.can_enable_desktop_control() is False  # needs practice press


def test_unsupported_backend_never_pretends_success(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.platform", "linux")
    backend = Win32HotkeyBackend()
    ctrl = EmergencyStopController(backend, lambda: None)
    res = ctrl.register("Ctrl+Alt+F10")
    assert res.status is HotkeyStatus.UNSUPPORTED
    assert res.desktop_control_allowed is False
    assert ctrl.can_enable_desktop_control() is False


def test_dashboard_hotkey_stop_invalidates_session_and_unregisters() -> None:
    app = QApplication.instance() or QApplication([])
    backend = FakeHotkeyBackend([HotkeyStatus.REGISTERED])
    window = AerisDashboard(report=build_startup_report(), hotkey_backend=backend)
    try:
        window.show()
        reg = window.register_emergency_hotkey("Ctrl+Alt+F10")
        assert reg is not None and reg.status is HotkeyStatus.REGISTERED
        assert window.desktop_control_allowed() is False
        assert "Registered" in window.hotkey_status_label.text()

        # Simulate fake WM_HOTKEY message firing emergency stop.
        old_epoch = window.session.epoch
        assert window.emergency_stop is not None
        assert window.emergency_stop.handle_hotkey_message(HOTKEY_ID_EMERGENCY_STOP) is True
        assert window.session.state is SessionState.STOPPED
        assert window.session.epoch == old_epoch + 1
        assert window.state_label.text() == "Stopped"
        assert window.desktop_control_allowed() is True
    finally:
        window.close()
        del app

    assert backend.unregister_calls == [HOTKEY_ID_EMERGENCY_STOP]


def test_dashboard_stop_button_works_when_hotkey_fails() -> None:
    app = QApplication.instance() or QApplication([])
    backend = FakeHotkeyBackend([HotkeyStatus.CONFLICT])
    window = AerisDashboard(report=build_startup_report(), hotkey_backend=backend)
    try:
        reg = window.register_emergency_hotkey("Ctrl+Alt+F10")
        assert reg is not None and reg.status is HotkeyStatus.CONFLICT
        assert window.desktop_control_allowed() is False
        assert "conflict" in window.hotkey_status_label.text().lower()

        # Stop button remains visible and functional.
        window.stop_button.click()
        assert window.session.state is SessionState.PAUSED
    finally:
        window.close()
        del app
