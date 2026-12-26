"""Win32 RegisterHotKey emergency stop adapter (Phase 7 Part 7.2).

Design rules:
- Uses Win32 RegisterHotKey / UnregisterHotKey (no background keylogging or
  keyboard hooks).
- Never pretends registration succeeded on non-Windows hosts or failures.
- Desktop control remains strictly disabled unless a stop hotkey is registered
  AND a practice stop test has fired successfully.
- Provides FakeHotkeyBackend for deterministic testing without OS side effects.
"""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

DEFAULT_STOP_HOTKEY = "Ctrl+Alt+F10"
ALTERNATIVE_STOP_HOTKEYS: tuple[str, ...] = (
    "Ctrl+Alt+F9",
    "Ctrl+Alt+F11",
    "Ctrl+Alt+Shift+S",
)

HOTKEY_ID_EMERGENCY_STOP = 0xAE01
WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000
ERROR_HOTKEY_ALREADY_REGISTERED = 1409

_VK_MAP: dict[str, int] = {
    "F9": 0x78,
    "F10": 0x79,
    "F11": 0x7A,
    "F12": 0x7B,
    "S": 0x53,
    "X": 0x58,
    "Q": 0x51,
}


class HotkeyStatus(str, Enum):
    """Honest status of global emergency-stop hotkey registration."""

    UNREGISTERED = "unregistered"
    REGISTERED = "registered"
    CONFLICT = "conflict"
    UNSUPPORTED = "unsupported"
    FAILED = "failed"


@dataclass(frozen=True)
class HotkeyRegistrationResult:
    """Immutable registration outcome with desktop-permission gating flag."""

    status: HotkeyStatus
    shortcut: str
    message: str
    desktop_control_allowed: bool


class HotkeyBackend(Protocol):
    """Backend contract for registering/unregistering a single global stop hotkey."""

    def register(self, hotkey_id: int, modifiers: int, vk: int) -> HotkeyStatus:
        ...

    def unregister(self, hotkey_id: int) -> bool:
        ...


def parse_hotkey(shortcut: str) -> tuple[int, int]:
    """Parse a shortcut string like ``'Ctrl+Alt+F10'`` into ``(modifiers, vk)``."""
    parts = [p.strip().upper() for p in shortcut.split("+") if p.strip()]
    if len(parts) < 2:
        raise ValueError(f"Invalid hotkey specification: {shortcut!r}.")

    key_name = parts[-1]
    if key_name not in _VK_MAP:
        raise ValueError(f"Unsupported hotkey key: {key_name!r}.")

    modifiers = MOD_NOREPEAT
    for mod in parts[:-1]:
        if mod in ("CTRL", "CONTROL"):
            modifiers |= MOD_CONTROL
        elif mod == "ALT":
            modifiers |= MOD_ALT
        elif mod == "SHIFT":
            modifiers |= MOD_SHIFT
        else:
            raise ValueError(f"Unsupported hotkey modifier: {mod!r}.")

    return modifiers, _VK_MAP[key_name]


class Win32HotkeyBackend:
    """Real Win32 RegisterHotKey backend (safe no-op returning UNSUPPORTED off Windows)."""

    def __init__(self, hwnd: int = 0) -> None:
        self._hwnd = int(hwnd)

    def register(self, hotkey_id: int, modifiers: int, vk: int) -> HotkeyStatus:
        if not sys.platform.startswith("win"):
            return HotkeyStatus.UNSUPPORTED
        try:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            ok = bool(user32.RegisterHotKey(self._hwnd, hotkey_id, modifiers, vk))
            if ok:
                return HotkeyStatus.REGISTERED
            err = int(kernel32.GetLastError())
            if err == ERROR_HOTKEY_ALREADY_REGISTERED:
                return HotkeyStatus.CONFLICT
            return HotkeyStatus.FAILED
        except Exception:  # noqa: BLE001
            return HotkeyStatus.FAILED

    def unregister(self, hotkey_id: int) -> bool:
        if not sys.platform.startswith("win"):
            return False
        try:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            return bool(user32.UnregisterHotKey(self._hwnd, hotkey_id))
        except Exception:  # noqa: BLE001
            return False


class FakeHotkeyBackend:
    """Deterministic test double for global hotkey registration."""

    def __init__(self, outcomes: list[HotkeyStatus] | None = None) -> None:
        self._outcomes = list(outcomes) if outcomes is not None else [HotkeyStatus.REGISTERED]
        self.register_calls: list[tuple[int, int, int]] = []
        self.unregister_calls: list[int] = []
        self.active_ids: set[int] = set()

    def register(self, hotkey_id: int, modifiers: int, vk: int) -> HotkeyStatus:
        self.register_calls.append((hotkey_id, modifiers, vk))
        status = self._outcomes.pop(0) if self._outcomes else HotkeyStatus.REGISTERED
        if status is HotkeyStatus.REGISTERED:
            self.active_ids.add(hotkey_id)
        return status

    def unregister(self, hotkey_id: int) -> bool:
        self.unregister_calls.append(hotkey_id)
        if hotkey_id in self.active_ids:
            self.active_ids.remove(hotkey_id)
            return True
        return False


class EmergencyStopController:
    """Manages global stop registration, collision recovery, and practice verification."""

    def __init__(
        self,
        backend: HotkeyBackend,
        on_emergency_stop: Callable[[], None],
        hotkey_id: int = HOTKEY_ID_EMERGENCY_STOP,
    ) -> None:
        self._backend = backend
        self._on_emergency_stop = on_emergency_stop
        self.hotkey_id = int(hotkey_id)
        self._status = HotkeyStatus.UNREGISTERED
        self._shortcut = ""
        self._practice_stop_verified = False

    @property
    def status(self) -> HotkeyStatus:
        return self._status

    @property
    def shortcut(self) -> str:
        return self._shortcut

    @property
    def practice_stop_verified(self) -> bool:
        return self._practice_stop_verified

    def can_enable_desktop_control(self) -> bool:
        """Desktop output requires BOTH registered hotkey AND verified practice stop."""
        return self._status is HotkeyStatus.REGISTERED and self._practice_stop_verified

    def _build_message(self, status: HotkeyStatus, shortcut: str) -> str:
        alts = ", ".join(ALTERNATIVE_STOP_HOTKEYS)
        if status is HotkeyStatus.REGISTERED:
            if self._practice_stop_verified:
                return f"Emergency stop ready ({shortcut})."
            return f"{shortcut} registered. Press it once in practice mode to verify before enabling desktop control."
        if status is HotkeyStatus.CONFLICT:
            return (
                f"{shortcut} is already used by another app. Choose an alternative "
                f"({alts}). Desktop control remains disabled."
            )
        if status is HotkeyStatus.UNSUPPORTED:
            return (
                f"Global hotkey registration is unsupported on this OS ({shortcut}). "
                "Use the dashboard Stop button; desktop control remains disabled."
            )
        return (
            f"Could not register emergency stop shortcut ({shortcut}). "
            "Use the dashboard Stop button; desktop control remains disabled."
        )

    def register(self, shortcut: str = DEFAULT_STOP_HOTKEY) -> HotkeyRegistrationResult:
        """Register or switch the global stop shortcut (idempotent for same active key)."""
        modifiers, vk = parse_hotkey(shortcut)

        if self._status is HotkeyStatus.REGISTERED and self._shortcut == shortcut:
            return HotkeyRegistrationResult(
                status=self._status,
                shortcut=shortcut,
                message=self._build_message(self._status, shortcut),
                desktop_control_allowed=self.can_enable_desktop_control(),
            )

        if self._status is HotkeyStatus.REGISTERED:
            self._backend.unregister(self.hotkey_id)
            self._status = HotkeyStatus.UNREGISTERED
            self._shortcut = ""
            self._practice_stop_verified = False

        status = self._backend.register(self.hotkey_id, modifiers, vk)
        self._status = status
        if status is HotkeyStatus.REGISTERED:
            self._shortcut = shortcut
            self._practice_stop_verified = False
        else:
            self._shortcut = ""
            self._practice_stop_verified = False

        return HotkeyRegistrationResult(
            status=status,
            shortcut=shortcut,
            message=self._build_message(status, shortcut),
            desktop_control_allowed=self.can_enable_desktop_control(),
        )

    def handle_hotkey_message(self, hotkey_id: int) -> bool:
        """Handle a received hotkey message ID (returns True if ours)."""
        if self._status is not HotkeyStatus.REGISTERED or hotkey_id != self.hotkey_id:
            return False
        self._practice_stop_verified = True
        self._on_emergency_stop()
        return True

    def unregister(self) -> None:
        """Release any registered global stop shortcut cleanly."""
        if self._status is HotkeyStatus.REGISTERED:
            self._backend.unregister(self.hotkey_id)
        self._status = HotkeyStatus.UNREGISTERED
        self._shortcut = ""
        self._practice_stop_verified = False
