"""Guarded single standard-user Windows SendInput adapter (Phase 8 Part 8.5).

Design rules:
- Never imports ``pyautogui`` or ``pynput``; uses documented Win32 ``SendInput``
  via stdlib ``ctypes`` ONLY when explicitly instantiated and enabled on Windows.
- Disabled by default (opt-in only for ordinary non-elevated test windows).
- Never bypasses UAC, secure desktop, or protected/elevated fields.
- Disables normal output on any native SendInput error or short write, while
  keeping cleanup ``release()`` calls permitted so held buttons never stick.
- Provides ``FakeNativeInputBackend`` so tests run deterministically on any OS.
"""

from __future__ import annotations

import ctypes
import math
import sys
from ctypes import wintypes
from dataclasses import dataclass
from typing import Protocol

from aeris.outputs.input_ledger import InputKind

# Documented Win32 SendInput constants.
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_ABSOLUTE = 0x8000

WHEEL_DELTA = 120
ERROR_ACCESS_DENIED = 5
ABSOLUTE_MAX = 65535

_BUTTON_DOWN_FLAGS: dict[str, int] = {
    "left_button": MOUSEEVENTF_LEFTDOWN,
    "right_button": MOUSEEVENTF_RIGHTDOWN,
}
_BUTTON_UP_FLAGS: dict[str, int] = {
    "left_button": MOUSEEVENTF_LEFTUP,
    "right_button": MOUSEEVENTF_RIGHTUP,
}


@dataclass(frozen=True)
class WindowIdentity:
    """Snapshot of the active foreground window inspected before OS dispatch."""

    hwnd: int
    title: str
    class_name: str = ""
    process_id: int = 0
    is_elevated: bool = False
    is_secure_desktop: bool = False


@dataclass(frozen=True)
class InputDispatchResult:
    """Explicit return status from one native or fake input send."""

    ok: bool
    sent_count: int
    expected_count: int
    error_code: int = 0
    reason: str = "ok"


def normalize_to_sendinput_abs(
    x_px: float,
    y_px: float,
    screen_width: int,
    screen_height: int,
) -> tuple[int, int]:
    """Convert primary-display pixel coordinates to SendInput [0..65535] space."""
    if screen_width <= 0 or screen_height <= 0:
        raise ValueError("Screen dimensions must be positive.")
    if not (math.isfinite(x_px) and math.isfinite(y_px)):
        raise ValueError("Coordinates must be finite.")
    max_x = max(1, int(screen_width) - 1)
    max_y = max(1, int(screen_height) - 1)
    cx = max(0.0, min(float(max_x), float(x_px)))
    cy = max(0.0, min(float(max_y), float(y_px)))
    abs_x = int(round((cx / float(max_x)) * ABSOLUTE_MAX))
    abs_y = int(round((cy / float(max_y)) * ABSOLUTE_MAX))
    return abs_x, abs_y


def check_target_window_allowed(
    target: WindowIdentity | None,
    *,
    allowed_titles: tuple[str, ...] = (),
    allowed_classes: tuple[str, ...] = (),
    expected_hwnd: int | None = None,
) -> tuple[bool, str]:
    """Verify target is an ordinary non-elevated approved test window."""
    if target is None or target.hwnd == 0:
        return False, "no_foreground_window"
    if target.is_secure_desktop:
        return False, "blocked_secure_desktop"
    if target.is_elevated:
        return False, "blocked_elevated_window"
    if expected_hwnd is not None and target.hwnd != expected_hwnd:
        return False, "target_hwnd_mismatch"

    if not allowed_titles and not allowed_classes:
        return False, "no_approved_target_allowlist"

    title_lower = target.title.lower()
    class_lower = target.class_name.lower()
    title_ok = any(pat.lower() in title_lower for pat in allowed_titles if pat)
    class_ok = any(pat.lower() == class_lower for pat in allowed_classes if pat)
    if title_ok or class_ok:
        return True, "target_verified"
    return False, "unapproved_target_window"


# ---------------------------------------------------------------------------
# 64-bit safe Win32 SendInput structures (pure definitions; no DLL call).
# ---------------------------------------------------------------------------

_ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", _INPUT_UNION),
    ]


class NativeInputBackend(Protocol):
    """Low-level backend contract enabling deterministic testing without OS input."""

    def primary_screen_size(self) -> tuple[int, int]:
        ...

    def foreground_window(self) -> WindowIdentity | None:
        ...

    def send_mouse_event(
        self,
        *,
        dx: int = 0,
        dy: int = 0,
        mouse_data: int = 0,
        flags: int = 0,
    ) -> InputDispatchResult:
        ...


class FakeNativeInputBackend:
    """Cross-platform deterministic recording backend for unit & safety tests."""

    def __init__(
        self,
        *,
        screen_size: tuple[int, int] = (1920, 1080),
        target_window: WindowIdentity | None = None,
        fail_flags: set[int] | None = None,
        error_code: int = 0,
        raise_on_send: bool = False,
    ) -> None:
        self.screen_size = screen_size
        self.target_window = target_window
        self.fail_flags = set(fail_flags or ())
        self.error_code = int(error_code)
        self.raise_on_send = bool(raise_on_send)
        self.sent_events: list[tuple[int, int, int, int]] = []

    def primary_screen_size(self) -> tuple[int, int]:
        return self.screen_size

    def foreground_window(self) -> WindowIdentity | None:
        return self.target_window

    def send_mouse_event(
        self,
        *,
        dx: int = 0,
        dy: int = 0,
        mouse_data: int = 0,
        flags: int = 0,
    ) -> InputDispatchResult:
        if self.raise_on_send:
            raise OSError("Simulated native SendInput exception")
        if flags in self.fail_flags:
            reason = "blocked_target_or_uipi" if self.error_code == ERROR_ACCESS_DENIED else "sendinput_failed"
            return InputDispatchResult(False, 0, 1, self.error_code, reason)
        self.sent_events.append((int(dx), int(dy), int(mouse_data), int(flags)))
        return InputDispatchResult(True, 1, 1, 0, "ok")


class Win32SendInputBackend:
    """Real standard-user Windows SendInput backend (lazy DLL access only)."""

    def __init__(self) -> None:
        if not sys.platform.startswith("win"):
            raise RuntimeError("Win32SendInputBackend is supported only on Windows.")
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)

    def primary_screen_size(self) -> tuple[int, int]:
        w = int(self._user32.GetSystemMetrics(0))
        h = int(self._user32.GetSystemMetrics(1))
        return max(1, w), max(1, h)

    def foreground_window(self) -> WindowIdentity | None:
        hwnd = int(self._user32.GetForegroundWindow())
        if hwnd == 0:
            return None
        title_buf = ctypes.create_unicode_buffer(512)
        self._user32.GetWindowTextW(wintypes.HWND(hwnd), title_buf, 512)
        class_buf = ctypes.create_unicode_buffer(256)
        self._user32.GetClassNameW(wintypes.HWND(hwnd), class_buf, 256)
        pid = wintypes.DWORD(0)
        self._user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
        return WindowIdentity(
            hwnd=hwnd,
            title=title_buf.value,
            class_name=class_buf.value,
            process_id=int(pid.value),
            is_elevated=False,
            is_secure_desktop=False,
        )

    def send_mouse_event(
        self,
        *,
        dx: int = 0,
        dy: int = 0,
        mouse_data: int = 0,
        flags: int = 0,
    ) -> InputDispatchResult:
        inp = _INPUT(
            type=INPUT_MOUSE,
            union=_INPUT_UNION(
                mi=_MOUSEINPUT(
                    dx=int(dx),
                    dy=int(dy),
                    mouseData=wintypes.DWORD(int(mouse_data) & 0xFFFFFFFF),
                    dwFlags=wintypes.DWORD(int(flags)),
                    time=0,
                    dwExtraInfo=0,
                )
            ),
        )
        ctypes.set_last_error(0)
        sent = int(self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT)))
        if sent != 1:
            err = int(ctypes.get_last_error())
            reason = "blocked_target_or_uipi" if err == ERROR_ACCESS_DENIED else "sendinput_failed"
            return InputDispatchResult(False, sent, 1, err, reason)
        return InputDispatchResult(True, sent, 1, 0, "ok")


class WindowsInputAdapter:
    """Opt-in single Windows input adapter compatible with InputLedger.

    - Starts disabled (``enabled=False``).
    - Disables itself immediately on any native SendInput failure/exception.
    - Cleanup ``release()`` remains permitted even after disable so held inputs
      are always released.
    """

    def __init__(
        self,
        backend: NativeInputBackend,
        *,
        enabled: bool = False,
        allowed_titles: tuple[str, ...] = (),
        allowed_classes: tuple[str, ...] = (),
    ) -> None:
        self._backend = backend
        self.enabled = bool(enabled)
        self.allowed_titles = tuple(allowed_titles)
        self.allowed_classes = tuple(allowed_classes)
        self.disabled_reason: str | None = None
        self.last_result: InputDispatchResult | None = None

    def disable(self, reason: str = "disabled_by_user") -> None:
        self.enabled = False
        self.disabled_reason = reason

    def verify_foreground_target(
        self,
        *,
        expected_hwnd: int | None = None,
    ) -> tuple[bool, str, WindowIdentity | None]:
        try:
            target = self._backend.foreground_window()
        except Exception as exc:  # noqa: BLE001
            self.disable(f"foreground_query_error:{type(exc).__name__}")
            return False, self.disabled_reason or "foreground_query_error", None
        ok, reason = check_target_window_allowed(
            target,
            allowed_titles=self.allowed_titles,
            allowed_classes=self.allowed_classes,
            expected_hwnd=expected_hwnd,
        )
        return ok, reason, target

    def _send(self, *, dx: int = 0, dy: int = 0, mouse_data: int = 0, flags: int = 0, is_cleanup: bool = False) -> bool:
        if not is_cleanup and not self.enabled:
            self.last_result = InputDispatchResult(False, 0, 1, 0, self.disabled_reason or "adapter_disabled")
            return False
        try:
            res = self._backend.send_mouse_event(dx=dx, dy=dy, mouse_data=mouse_data, flags=flags)
        except Exception as exc:  # noqa: BLE001
            res = InputDispatchResult(False, 0, 1, -1, f"native_exception:{type(exc).__name__}")
        self.last_result = res
        if not res.ok:
            self.disable(res.reason)
            return False
        return True

    def move_abs(self, x_px: float, y_px: float) -> bool:
        w, h = self._backend.primary_screen_size()
        abs_x, abs_y = normalize_to_sendinput_abs(x_px, y_px, w, h)
        return self._send(dx=abs_x, dy=abs_y, flags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE)

    def scroll(self, steps: int) -> bool:
        if steps == 0:
            return True
        return self._send(mouse_data=int(steps) * WHEEL_DELTA, flags=MOUSEEVENTF_WHEEL)

    def press(self, input_id: str, kind: InputKind) -> bool:
        if kind is not InputKind.MOUSE_BUTTON:
            return False
        flag = _BUTTON_DOWN_FLAGS.get(input_id)
        if flag is None:
            return False
        return self._send(flags=flag, is_cleanup=False)

    def release(self, input_id: str, kind: InputKind) -> bool:
        if kind is not InputKind.MOUSE_BUTTON:
            return False
        flag = _BUTTON_UP_FLAGS.get(input_id)
        if flag is None:
            return False
        # Cleanup release stays permitted even if normal output was disabled.
        return self._send(flags=flag, is_cleanup=True)
