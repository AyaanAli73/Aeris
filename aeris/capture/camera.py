"""Camera device abstraction, fake provider, and bounded OpenCV backend.

Design rules for Phase 2 Part 2.2:
- Importing this module must NOT import cv2, enumerate devices, or open a camera.
- Enumeration and opening occur strictly on explicit user action.
- Any temporary probe capture is bounded and released immediately in finally.
- No administrator permissions are required.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Protocol

DEFAULT_MAX_PROBE_DEVICES = 4

BACKEND_DETECTION_LIMITATIONS = (
    "OpenCV VideoCapture (CAP_DSHOW / CAP_MSMF) returns only a boolean from "
    "isOpened() on Windows. Without OS-level error codes, OpenCV can confirm "
    "an empty probe list (NO_DEVICE) and surface explicit permission/busy "
    "exceptions if a wrapper raises them, but an ambiguous False from "
    "isOpened() is reported honestly as OPEN_FAILED rather than guessed to be "
    "ACCESS_DENIED or BUSY."
)


class CameraStatus(str, Enum):
    """Distinct camera setup outcomes exposed to the UI and tests."""

    IDLE = "idle"
    OK = "ok"
    NO_DEVICE = "no_device"
    ACCESS_DENIED = "access_denied"
    BUSY = "busy"
    OPEN_FAILED = "open_failed"


@dataclass(frozen=True)
class CameraDevice:
    """Metadata describing one selectable camera device."""

    index: int
    label: str
    backend: str = "default"


@dataclass(frozen=True)
class CameraOpenResult:
    """Structured result of attempting to list or open a camera device."""

    status: CameraStatus
    device: CameraDevice | None
    message: str
    detail: str = ""


class CameraHandle(Protocol):
    """Minimal handle interface for an opened camera device."""

    def is_opened(self) -> bool:
        ...

    def read(self) -> tuple[bool, object]:
        ...

    def release(self) -> None:
        ...


class CameraProvider(Protocol):
    """Provider contract allowing deterministic fake testing without hardware."""

    backend_name: str

    def list_devices(self, max_devices: int = DEFAULT_MAX_PROBE_DEVICES) -> tuple[CameraDevice, ...]:
        ...

    def open_device(
        self,
        device: CameraDevice,
    ) -> tuple[CameraOpenResult, CameraHandle | None]:
        ...


def describe_camera_status(
    status: CameraStatus,
    device_label: str | None = None,
) -> str:
    """Return a distinct, actionable user-facing message per CameraStatus."""
    name = device_label or "selected camera"
    if status is CameraStatus.IDLE:
        return "Camera idle — click Refresh Cameras or Start Preview when ready."
    if status is CameraStatus.OK:
        return (
            f"Connected to {name}. Preview is ready and control remains Paused."
        )
    if status is CameraStatus.NO_DEVICE:
        return (
            "No camera device was detected. Connect or enable a webcam, "
            "then click Retry."
        )
    if status is CameraStatus.ACCESS_DENIED:
        return (
            f"Camera access denied for {name}. Allow desktop apps in "
            "Windows Settings → Privacy & security → Camera (no admin rights "
            "needed), then click Retry."
        )
    if status is CameraStatus.BUSY:
        return (
            f"{name} appears to be busy in another application. Close the "
            "other app using the webcam, then click Retry."
        )
    return (
        f"Could not open {name}. The backend reported a generic open failure "
        "(it cannot always tell permission denial, busy state, or disconnection "
        "apart). Check the camera and click Retry."
    )


def _classify_exception(exc: Exception) -> CameraStatus:
    """Map an explicit backend exception to a truthful CameraStatus."""
    if isinstance(exc, PermissionError):
        return CameraStatus.ACCESS_DENIED
    text = f"{type(exc).__name__}: {exc}".lower()
    if any(token in text for token in ("permission", "denied", "access", "privacy")):
        return CameraStatus.ACCESS_DENIED
    if any(token in text for token in ("busy", "in use", "occupied", "resource")):
        return CameraStatus.BUSY
    if any(token in text for token in ("not found", "no device", "missing")):
        return CameraStatus.NO_DEVICE
    return CameraStatus.OPEN_FAILED


def _bounded_probe_count(max_devices: int) -> int:
    if max_devices < 0:
        raise ValueError("max_devices must be non-negative.")
    return min(max_devices, 16)


class OpenCVHandleAdapter:
    """Thin adapter around cv2.VideoCapture matching CameraHandle."""

    def __init__(self, cap: object) -> None:
        self._cap = cap
        self._released = False

    def is_opened(self) -> bool:
        if self._released:
            return False
        return bool(self._cap.isOpened())  # type: ignore[attr-defined]

    def read(self) -> tuple[bool, object]:
        if self._released:
            return False, None
        return self._cap.read()  # type: ignore[attr-defined]

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._cap.release()  # type: ignore[attr-defined]


class OpenCVCameraProvider:
    """Real OpenCV camera provider with lazy import and bounded probing.

    Uses CAP_DSHOW on Windows when available (with fallback to CAP_ANY).
    Never imports cv2 or touches devices until the user invokes list_devices()
    or open_device().
    """

    def __init__(
        self,
        cv2_loader: Callable[[], object] | None = None,
        platform_name: str | None = None,
    ) -> None:
        self._cv2_loader = cv2_loader
        self._platform_name = platform_name if platform_name is not None else sys.platform
        self.backend_name = "opencv-dshow" if self._platform_name.startswith("win") else "opencv-any"

    def _load_cv2(self) -> object:
        if self._cv2_loader is not None:
            return self._cv2_loader()
        import cv2  # noqa: PLC0415

        return cv2

    def _backend_flag(self, cv2_mod: object) -> int:
        if self._platform_name.startswith("win") and hasattr(cv2_mod, "CAP_DSHOW"):
            return int(cv2_mod.CAP_DSHOW)  # type: ignore[attr-defined]
        return int(getattr(cv2_mod, "CAP_ANY", 0))

    def list_devices(
        self,
        max_devices: int = DEFAULT_MAX_PROBE_DEVICES,
    ) -> tuple[CameraDevice, ...]:
        limit = _bounded_probe_count(max_devices)
        if limit == 0:
            return ()

        cv2_mod = self._load_cv2()
        backend_flag = self._backend_flag(cv2_mod)
        devices: list[CameraDevice] = []

        for index in range(limit):
            cap = None
            try:
                cap = cv2_mod.VideoCapture(index, backend_flag)  # type: ignore[attr-defined]
                if cap is not None and cap.isOpened():
                    devices.append(
                        CameraDevice(
                            index=index,
                            label=f"Camera {index}",
                            backend=self.backend_name,
                        )
                    )
            except Exception:  # noqa: BLE001
                continue
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:  # noqa: BLE001
                        pass

        return tuple(devices)

    def open_device(
        self,
        device: CameraDevice,
    ) -> tuple[CameraOpenResult, CameraHandle | None]:
        cv2_mod = self._load_cv2()
        backend_flag = self._backend_flag(cv2_mod)
        cap = None
        try:
            cap = cv2_mod.VideoCapture(device.index, backend_flag)  # type: ignore[attr-defined]
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                return (
                    CameraOpenResult(
                        status=CameraStatus.OPEN_FAILED,
                        device=device,
                        message=describe_camera_status(CameraStatus.OPEN_FAILED, device.label),
                        detail=BACKEND_DETECTION_LIMITATIONS,
                    ),
                    None,
                )
            return (
                CameraOpenResult(
                    status=CameraStatus.OK,
                    device=device,
                    message=describe_camera_status(CameraStatus.OK, device.label),
                ),
                OpenCVHandleAdapter(cap),
            )
        except Exception as exc:  # noqa: BLE001
            if cap is not None:
                try:
                    cap.release()
                except Exception:  # noqa: BLE001
                    pass
            status = _classify_exception(exc)
            return (
                CameraOpenResult(
                    status=status,
                    device=device,
                    message=describe_camera_status(status, device.label),
                    detail=type(exc).__name__,
                ),
                None,
            )


class FakeCameraHandle:
    """Deterministic in-memory camera handle for unit and UI tests."""

    def __init__(self, label: str = "Fake Camera 0") -> None:
        self.label = label
        self.opened = True
        self.read_calls = 0
        self.release_calls = 0

    def is_opened(self) -> bool:
        return self.opened

    def read(self) -> tuple[bool, object]:
        if not self.opened:
            return False, None
        self.read_calls += 1
        return True, f"frame-{self.read_calls}"

    def release(self) -> None:
        if self.opened:
            self.opened = False
        self.release_calls += 1


class FakeCameraProvider:
    """Scriptable fake camera provider with full call tracking."""

    def __init__(
        self,
        devices: Sequence[CameraDevice] | None = None,
        open_outcomes: Sequence[CameraStatus] | None = None,
        backend_name: str = "fake",
    ) -> None:
        self.backend_name = backend_name
        self._devices: tuple[CameraDevice, ...] = tuple(devices or ())
        self._open_outcomes: list[CameraStatus] = list(
            open_outcomes if open_outcomes is not None else [CameraStatus.OK]
        )
        self.list_calls = 0
        self.open_calls = 0
        self.opened_handles: list[FakeCameraHandle] = []

    def set_devices(self, devices: Sequence[CameraDevice]) -> None:
        self._devices = tuple(devices)

    def queue_open_outcomes(self, outcomes: Sequence[CameraStatus]) -> None:
        self._open_outcomes = list(outcomes)

    def list_devices(
        self,
        max_devices: int = DEFAULT_MAX_PROBE_DEVICES,
    ) -> tuple[CameraDevice, ...]:
        limit = _bounded_probe_count(max_devices)
        self.list_calls += 1
        return self._devices[:limit]

    def open_device(
        self,
        device: CameraDevice,
    ) -> tuple[CameraOpenResult, CameraHandle | None]:
        self.open_calls += 1
        if self._open_outcomes:
            status = self._open_outcomes.pop(0)
        else:
            status = CameraStatus.OK

        if status is CameraStatus.OK:
            handle = FakeCameraHandle(label=device.label)
            self.opened_handles.append(handle)
            return (
                CameraOpenResult(
                    status=CameraStatus.OK,
                    device=device,
                    message=describe_camera_status(CameraStatus.OK, device.label),
                ),
                handle,
            )

        return (
            CameraOpenResult(
                status=status,
                device=device,
                message=describe_camera_status(status, device.label),
            ),
            None,
        )
