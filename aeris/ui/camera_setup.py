"""Camera access explanation, device selection, and preview start panel.

Does NOT enumerate or open any camera device during construction.
All probes and opens occur only after explicit user button clicks.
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

from aeris.capture.camera import (
    CameraDevice,
    CameraHandle,
    CameraProvider,
    CameraStatus,
    OpenCVCameraProvider,
    describe_camera_status,
)


class CameraSetupPanel(QFrame):
    """Overview panel explaining camera usage and letting the user select/open a webcam."""

    camera_status_changed = Signal(str, bool)
    device_preference_changed = Signal(int)

    def __init__(
        self,
        provider: CameraProvider | None = None,
        preferred_device_index: int | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._provider: CameraProvider = provider if provider is not None else OpenCVCameraProvider()
        self._devices: tuple[CameraDevice, ...] = ()
        self._handle: CameraHandle | None = None
        self._last_status: CameraStatus = CameraStatus.IDLE
        self._preferred_device_index: int | None = preferred_device_index

        self.setObjectName("CameraPanel")
        self.setAccessibleName("Camera setup and preview panel")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        # Purpose / privacy explanation (no admin rights required).
        reason_title = QLabel("Why AERIS needs the camera", self)
        reason_title.setObjectName("PreviewTitle")
        layout.addWidget(reason_title)

        self.reason_label = QLabel(
            "AERIS uses your webcam locally to spot the printed ID 07 wrist marker "
            "and hand landmarks for practice control. Video stays on this PC — "
            "nothing is recorded or uploaded, and administrator rights are not required. "
            "Starting preview keeps control Paused.",
            self,
        )
        self.reason_label.setObjectName("PreviewDetail")
        self.reason_label.setWordWrap(True)
        layout.addWidget(self.reason_label)

        # Controls row: selector + explicit user actions.
        controls_row = QHBoxLayout()
        controls_row.setContentsMargins(0, 4, 0, 0)
        controls_row.setSpacing(8)

        self.device_combo = QComboBox(self)
        self.device_combo.setObjectName("CameraCombo")
        self.device_combo.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.device_combo.setAccessibleName("Camera device selector")
        self.device_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.device_combo.addItem("No cameras scanned yet", userData=None)
        self.device_combo.setEnabled(False)
        self.device_combo.currentIndexChanged.connect(self._on_device_changed)
        controls_row.addWidget(self.device_combo, 1)

        self.refresh_button = QPushButton("Refresh Cameras", self)
        self.refresh_button.setObjectName("SecondaryButton")
        self.refresh_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.refresh_button.setAccessibleName("Refresh available cameras")
        self.refresh_button.clicked.connect(self.refresh_devices)
        controls_row.addWidget(self.refresh_button, 0)

        self.start_button = QPushButton("Start Preview", self)
        self.start_button.setObjectName("PrimaryButton")
        self.start_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.start_button.setAccessibleName("Start camera preview")
        self.start_button.clicked.connect(self.start_preview)
        controls_row.addWidget(self.start_button, 0)

        self.retry_button = QPushButton("Retry", self)
        self.retry_button.setObjectName("SecondaryButton")
        self.retry_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.retry_button.setAccessibleName("Retry camera access")
        self.retry_button.setVisible(False)
        self.retry_button.clicked.connect(self.retry_camera)
        controls_row.addWidget(self.retry_button, 0)

        layout.addLayout(controls_row)

        # Idle preview / status area.
        preview_card = QFrame(self)
        preview_card.setObjectName("PageCard")
        preview_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        preview_layout = QVBoxLayout(preview_card)
        preview_layout.setContentsMargins(20, 20, 20, 20)
        preview_layout.setSpacing(8)
        preview_layout.addStretch(1)

        self.preview_title_label = QLabel("Camera preview idle — no device opened", preview_card)
        self.preview_title_label.setObjectName("PreviewTitle")
        self.preview_title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_title_label.setWordWrap(True)
        preview_layout.addWidget(self.preview_title_label)

        self.status_message_label = QLabel(
            describe_camera_status(CameraStatus.IDLE),
            preview_card,
        )
        self.status_message_label.setObjectName("PreviewDetail")
        self.status_message_label.setAccessibleName("Camera setup status message")
        self.status_message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_message_label.setWordWrap(True)
        preview_layout.addWidget(self.status_message_label)

        preview_layout.addStretch(1)
        layout.addWidget(preview_card, 1)

    @property
    def last_status(self) -> CameraStatus:
        return self._last_status

    @property
    def preferred_device_index(self) -> int | None:
        return self._preferred_device_index

    @property
    def devices(self) -> tuple[CameraDevice, ...]:
        return self._devices

    @property
    def active_handle(self) -> CameraHandle | None:
        return self._handle

    def _on_device_changed(self, combo_idx: int) -> None:
        data = self.device_combo.itemData(combo_idx)
        if isinstance(data, int):
            self._preferred_device_index = data
            self.device_preference_changed.emit(data)

    def _populate_devices(self, devices: tuple[CameraDevice, ...]) -> None:
        self._devices = devices
        self.device_combo.blockSignals(True)
        self.device_combo.clear()
        if not devices:
            self.device_combo.addItem("No camera detected", userData=None)
            self.device_combo.setEnabled(False)
            self.device_combo.blockSignals(False)
            return

        selected_row = 0
        for row, dev in enumerate(devices):
            self.device_combo.addItem(f"{dev.label} ({dev.backend})", userData=dev.index)
            if self._preferred_device_index is not None and dev.index == self._preferred_device_index:
                selected_row = row

        self.device_combo.setCurrentIndex(selected_row)
        self.device_combo.setEnabled(True)
        self.device_combo.blockSignals(False)
        chosen = devices[selected_row]
        self._preferred_device_index = chosen.index
        self.device_preference_changed.emit(chosen.index)

    def _selected_device(self) -> CameraDevice | None:
        if not self._devices:
            return None
        current_data = self.device_combo.currentData()
        for dev in self._devices:
            if dev.index == current_data:
                return dev
        return self._devices[0]

    def _apply_status(
        self,
        status: CameraStatus,
        message: str,
        badge_text: str,
        preview_active: bool,
        show_retry: bool,
    ) -> None:
        self._last_status = status
        self.status_message_label.setText(message)
        self.retry_button.setVisible(show_retry)
        if preview_active:
            self.preview_title_label.setText("Preview ready — session remains Paused")
        elif status is CameraStatus.IDLE:
            self.preview_title_label.setText("Camera preview idle — no device opened")
        elif status is CameraStatus.NO_DEVICE:
            self.preview_title_label.setText("No camera found")
        elif status is CameraStatus.ACCESS_DENIED:
            self.preview_title_label.setText("Camera access denied")
        elif status is CameraStatus.BUSY:
            self.preview_title_label.setText("Camera is busy")
        else:
            self.preview_title_label.setText("Camera failed to open")
        self.camera_status_changed.emit(badge_text, preview_active)

    def refresh_devices(self) -> tuple[CameraDevice, ...]:
        """Explicit user action: enumerate cameras with bounded probing."""
        devices = self._provider.list_devices()
        self._populate_devices(devices)
        if not devices:
            self._apply_status(
                CameraStatus.NO_DEVICE,
                describe_camera_status(CameraStatus.NO_DEVICE),
                "OFF — No device",
                preview_active=False,
                show_retry=True,
            )
        else:
            self._apply_status(
                CameraStatus.IDLE,
                f"Found {len(devices)} camera(s). Click Start Preview to open the selected device.",
                "OFF — Ready to preview",
                preview_active=False,
                show_retry=False,
            )
        return devices

    def start_preview(self) -> CameraStatus:
        """Explicit user action: probe if needed and open the selected camera."""
        self.release_camera(emit_idle=False)

        if not self._devices:
            devices = self._provider.list_devices()
            self._populate_devices(devices)
            if not devices:
                self._apply_status(
                    CameraStatus.NO_DEVICE,
                    describe_camera_status(CameraStatus.NO_DEVICE),
                    "OFF — No device",
                    preview_active=False,
                    show_retry=True,
                )
                return CameraStatus.NO_DEVICE

        device = self._selected_device()
        if device is None:
            self._apply_status(
                CameraStatus.NO_DEVICE,
                describe_camera_status(CameraStatus.NO_DEVICE),
                "OFF — No device",
                preview_active=False,
                show_retry=True,
            )
            return CameraStatus.NO_DEVICE

        result, handle = self._provider.open_device(device)
        if result.status is CameraStatus.OK and handle is not None:
            self._handle = handle
            self._apply_status(
                CameraStatus.OK,
                result.message,
                f"Preview Ready — {device.label} (Paused)",
                preview_active=True,
                show_retry=False,
            )
            return CameraStatus.OK

        if handle is not None:
            handle.release()

        badge_map = {
            CameraStatus.NO_DEVICE: "OFF — No device",
            CameraStatus.ACCESS_DENIED: "OFF — Access denied",
            CameraStatus.BUSY: "OFF — Camera busy",
            CameraStatus.OPEN_FAILED: "OFF — Open failed",
        }
        self._apply_status(
            result.status,
            result.message,
            badge_map.get(result.status, "OFF — Open failed"),
            preview_active=False,
            show_retry=True,
        )
        return result.status

    def retry_camera(self) -> CameraStatus:
        """Re-run camera discovery and open after an error or empty list."""
        return self.start_preview()

    def release_camera(self, emit_idle: bool = True) -> None:
        """Immediately release any opened camera handle."""
        if self._handle is not None:
            try:
                self._handle.release()
            finally:
                self._handle = None
        if emit_idle:
            self._apply_status(
                CameraStatus.IDLE,
                describe_camera_status(CameraStatus.IDLE),
                "OFF — Idle",
                preview_active=False,
                show_retry=False,
            )
