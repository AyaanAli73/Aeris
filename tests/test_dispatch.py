"""Deterministic safety tests for AERIS Phase 8 Part 8.5: dispatcher & SendInput."""

from __future__ import annotations

import ctypes
import sys

import pytest

from aeris.config import DEFAULT_SETTINGS
from aeris.control.actions import ActionCategory
from aeris.control.dispatcher import ControlDispatcher, DispatchRequest
from aeris.control.session import ControlEvent, ControlStateMachine, SessionMode, SessionState, create_session
from aeris.outputs.input_ledger import InputLedger
from aeris.outputs.windows_input import (
    ERROR_ACCESS_DENIED,
    MOUSEEVENTF_ABSOLUTE,
    MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_MOVE,
    MOUSEEVENTF_WHEEL,
    WHEEL_DELTA,
    FakeNativeInputBackend,
    WindowIdentity,
    WindowsInputAdapter,
    _INPUT,
    normalize_to_sendinput_abs,
)

TEST_EDITOR = WindowIdentity(
    hwnd=1001,
    title="AERIS Blank Test Editor - Notepad",
    class_name="Notepad",
    process_id=4242,
    is_elevated=False,
    is_secure_desktop=False,
)


def _active_desktop_setup(
    *,
    backend: FakeNativeInputBackend | None = None,
    enable_os: bool = False,
) -> tuple[ControlStateMachine, FakeNativeInputBackend, WindowsInputAdapter, InputLedger, ControlDispatcher]:
    sm = ControlStateMachine(create_session(DEFAULT_SETTINGS, epoch=1, mode=SessionMode.DESKTOP))
    sm.transition(ControlEvent.START)
    sm.transition(ControlEvent.LOCK_ACQUIRED, selected_hand="ID 07")
    sm.transition(ControlEvent.ENABLE_ACTIVE, neutral_pose=True, user_approved=True)

    fb = backend or FakeNativeInputBackend(target_window=TEST_EDITOR)
    adapter = WindowsInputAdapter(fb, enabled=False, allowed_titles=("Test Editor",))
    ledger = InputLedger(adapter)
    disp = ControlDispatcher(sm, ledger, windows_adapter=adapter, os_output_enabled=False)
    if enable_os:
        disp.set_os_output_enabled(True)
    return sm, fb, adapter, ledger, disp


def test_default_disabled_and_replay_produces_zero_second_click() -> None:
    _sm, fb, adapter, _ledger, disp = _active_desktop_setup(enable_os=False)

    # Disabled by default at startup (opt-in required).
    req = DispatchRequest("evt-1", ActionCategory.MOUSE_CLICK, "click", 1, 1, SessionMode.DESKTOP, expected_hwnd=1001, adapter="windows_sendinput")
    d0 = disp.dispatch(req)
    assert d0.allowed is False and d0.reason == "os_output_disabled"
    assert fb.sent_events == []

    # Explicitly opt in.
    assert disp.set_os_output_enabled(True)[0] is True
    assert adapter.enabled is True

    # First click executes one down + one up.
    d1 = disp.dispatch(req)
    assert d1.allowed is True and d1.dispatched is True
    assert fb.sent_events == [
        (0, 0, 0, MOUSEEVENTF_LEFTDOWN),
        (0, 0, 0, MOUSEEVENTF_LEFTUP),
    ]

    # Replaying exact same event produces ZERO second click.
    d_replay = disp.dispatch(req)
    assert d_replay.allowed is False and d_replay.reason == "duplicate_event_id"
    assert len(fb.sent_events) == 2

    # Different event_id with stale/duplicate sequence also rejected.
    d_old_seq = disp.dispatch(
        DispatchRequest("evt-2", ActionCategory.MOUSE_CLICK, "click", 1, 1, SessionMode.DESKTOP, expected_hwnd=1001, adapter="windows_sendinput")
    )
    assert d_old_seq.allowed is False and d_old_seq.reason == "stale_sequence"
    assert len(fb.sent_events) == 2


def test_stale_epoch_wrong_mode_hotkey_lock_and_target_guards() -> None:
    sm, fb, _adapter, _ledger, disp = _active_desktop_setup(enable_os=True)

    # Stale epoch rejected.
    assert disp.dispatch(DispatchRequest("e-old", ActionCategory.MOUSE_CLICK, "click", 0, 1, SessionMode.DESKTOP, adapter="windows_sendinput")).reason == "stale_epoch"
    # Mode mismatch rejected.
    assert disp.dispatch(DispatchRequest("e-mode", ActionCategory.MOUSE_CLICK, "click", 1, 1, SessionMode.KEYBOARD, adapter="windows_sendinput")).reason == "mode_mismatch"
    # Hotkey missing rejected.
    assert disp.dispatch(DispatchRequest("e-hk", ActionCategory.MOUSE_CLICK, "click", 1, 1, SessionMode.DESKTOP, adapter="windows_sendinput"), hotkey_ready=False).reason == "hotkey_not_ready"
    # Watchdog unhealthy rejected.
    assert disp.dispatch(DispatchRequest("e-wd", ActionCategory.MOUSE_CLICK, "click", 1, 1, SessionMode.DESKTOP, adapter="windows_sendinput"), watchdog_ok=False).reason == "watchdog_not_ok"
    # Target hwnd mismatch rejected.
    assert disp.dispatch(DispatchRequest("e-hwnd", ActionCategory.MOUSE_CLICK, "click", 1, 1, SessionMode.DESKTOP, expected_hwnd=9999, adapter="windows_sendinput")).reason == "target_hwnd_mismatch"

    # Unapproved window rejected.
    fb.target_window = WindowIdentity(hwnd=2002, title="Random Browser", class_name="Chrome")
    assert disp.dispatch(DispatchRequest("e-unapp", ActionCategory.MOUSE_CLICK, "click", 1, 1, SessionMode.DESKTOP, adapter="windows_sendinput")).reason == "unapproved_target_window"

    # Elevated (UAC) window blocked.
    fb.target_window = WindowIdentity(hwnd=3003, title="AERIS Test Editor", is_elevated=True)
    assert disp.dispatch(DispatchRequest("e-uac", ActionCategory.MOUSE_CLICK, "click", 1, 1, SessionMode.DESKTOP, adapter="windows_sendinput")).reason == "blocked_elevated_window"

    # Secure desktop blocked.
    fb.target_window = WindowIdentity(hwnd=4004, title="AERIS Test Editor", is_secure_desktop=True)
    assert disp.dispatch(DispatchRequest("e-sec", ActionCategory.MOUSE_CLICK, "click", 1, 1, SessionMode.DESKTOP, adapter="windows_sendinput")).reason == "blocked_secure_desktop"

    assert fb.sent_events == []
    assert sm.session.state is SessionState.ACTIVE


def test_native_error_disables_adapter_while_cleanup_release_still_works() -> None:
    fb = FakeNativeInputBackend(
        target_window=TEST_EDITOR,
        fail_flags={MOUSEEVENTF_WHEEL},
        error_code=ERROR_ACCESS_DENIED,
    )
    _sm, fb, adapter, ledger, disp = _active_desktop_setup(backend=fb, enable_os=True)

    # Start a drag (holds left_button).
    d_down = disp.dispatch(DispatchRequest("d1", ActionCategory.MOUSE_DRAG, "down", 1, 1, SessionMode.DESKTOP, expected_hwnd=1001, adapter="windows_sendinput"))
    assert d_down.dispatched is True
    assert ledger.is_owned("left_button") is True

    # Native SendInput wheel failure (UIPI / ACCESS_DENIED) disables adapter.
    d_fail = disp.dispatch(DispatchRequest("s1", ActionCategory.POINTER_MOVE, "scroll", 1, 2, SessionMode.DESKTOP, scroll_steps=2, expected_hwnd=1001, adapter="windows_sendinput"))
    assert d_fail.dispatched is False
    assert d_fail.reason == "blocked_target_or_uipi"
    assert disp.os_output_enabled is False
    assert adapter.enabled is False

    # Cleanup release MUST still succeed even though normal output is disabled!
    report = disp.release_all_owned("adapter_error_cleanup")
    assert report.released == ("left_button",)
    assert ledger.owned_inputs() == ()
    assert fb.sent_events == [
        (0, 0, 0, MOUSEEVENTF_LEFTDOWN),
        (0, 0, 0, MOUSEEVENTF_LEFTUP),
    ]


def test_drag_lost_releases_button_and_ignores_other_hand_plus_20_targets_and_stop() -> None:
    sm, fb, _adapter, ledger, disp = _active_desktop_setup(enable_os=True)

    # Simulated 20-target clicks + replay check.
    for i in range(1, 21):
        res = disp.dispatch(
            DispatchRequest(f"hit-{i}", ActionCategory.MOUSE_CLICK, "click", 1, i, SessionMode.DESKTOP, expected_hwnd=1001, adapter="windows_sendinput")
        )
        assert res.dispatched is True
    assert len(fb.sent_events) == 40  # 20 down + 20 up

    # Start drag, then hide wristband (lock_valid=False / TRACKING_LOST).
    assert disp.dispatch(DispatchRequest("drag-down", ActionCategory.MOUSE_DRAG, "down", 1, 21, SessionMode.DESKTOP, expected_hwnd=1001, adapter="windows_sendinput")).dispatched is True
    sm.transition(ControlEvent.TRACKING_LOST)
    report = disp.release_all_owned("wristband_hidden")
    assert report.released == ("left_button",)
    assert ledger.owned_inputs() == ()

    # Another hand attempting to move or click while Lost is ignored.
    other = disp.dispatch(DispatchRequest("other-hand", ActionCategory.POINTER_MOVE, "move", 1, 22, SessionMode.DESKTOP, x_px=500, y_px=500, expected_hwnd=1001, adapter="windows_sendinput"), lock_valid=False)
    assert other.dispatched is False

    # Emergency stop blocks any further dispatch immediately.
    sm.transition(ControlEvent.STOP)
    stopped = disp.dispatch(DispatchRequest("after-stop", ActionCategory.MOUSE_CLICK, "click", 1, 23, SessionMode.DESKTOP, expected_hwnd=1001, adapter="windows_sendinput"))
    assert stopped.dispatched is False
    assert stopped.reason == "stale_epoch"


def test_coordinate_conversion_scroll_units_struct_size_and_no_forbidden_imports() -> None:
    had_cv2 = "cv2" in sys.modules

    assert normalize_to_sendinput_abs(0, 0, 1920, 1080) == (0, 0)
    assert normalize_to_sendinput_abs(1919, 1079, 1920, 1080) == (65535, 65535)
    ax, ay = normalize_to_sendinput_abs(959.5, 539.5, 1920, 1080)
    assert ax == 32768 and ay == 32768

    # Scroll sends WHEEL_DELTA * steps, move sends ABSOLUTE | MOVE.
    _sm, fb, _adapter, _ledger, disp = _active_desktop_setup(enable_os=True)
    assert disp.dispatch(DispatchRequest("m1", ActionCategory.POINTER_MOVE, "move", 1, 1, SessionMode.DESKTOP, x_px=1919, y_px=0, expected_hwnd=1001, adapter="windows_sendinput")).dispatched is True
    assert disp.dispatch(DispatchRequest("w1", ActionCategory.POINTER_MOVE, "scroll", 1, 2, SessionMode.DESKTOP, scroll_steps=-2, expected_hwnd=1001, adapter="windows_sendinput")).dispatched is True
    assert fb.sent_events == [
        (65535, 0, 0, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE),
        (0, 0, -2 * WHEEL_DELTA, MOUSEEVENTF_WHEEL),
    ]

    if sys.platform.startswith("win") and ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(_INPUT) == 40

    assert ("cv2" in sys.modules) == had_cv2
    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules
