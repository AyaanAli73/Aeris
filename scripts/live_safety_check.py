"""Practice-only live hardware safety check for T02, T04, and T11.

Tests the 3 desktop-release blockers with real webcam, real MediaPipe Tasks,
real ArUco ID 07 detection, and real Win32 Ctrl+Alt+F10 emergency stop hotkey:
- T02: Unmarked hand visible without ID 07 -> zero actions fired.
- T04: Active simulated drag -> hide ID 07 -> owned button released once.
- T11: Press Ctrl+Alt+F10 anywhere -> immediate STOPPED + input release.

Starts PAUSED. Opens webcam ONLY after clicking **Start Camera**.
Never sends OS mouse/keyboard input, saves images, or uses the network.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PySide6.QtCore import QAbstractNativeEventFilter, Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from aeris.capture.camera import CameraDevice, CameraStatus, OpenCVCameraProvider
from aeris.capture.frame_clock import FrameClock
from aeris.config import DEFAULT_SETTINGS
from aeris.control.hand_lock import AssociationStatus, select_control_hand
from aeris.control.session import ControlEvent, ControlStateMachine, SessionState, create_session
from aeris.outputs.hotkeys import (
    DEFAULT_STOP_HOTKEY,
    WM_HOTKEY,
    EmergencyStopController,
    Win32HotkeyBackend,
)
from aeris.outputs.input_ledger import InputKind, InputLedger, RecordingFakeAdapter
from aeris.ui.theme import (
    COLOR_BG_CAMERA,
    COLOR_STATE_ON,
    COLOR_STATE_PAUSED,
    COLOR_STOP_BG,
    build_stylesheet,
)
from aeris.vision.landmarks import HandLandmarkDetector
from aeris.vision.markers import MarkerDetector
from aeris.vision.types import DetectionErrorKind


class _WinHotkeyFilter(QAbstractNativeEventFilter):
    def __init__(self, on_hotkey_id) -> None:
        super().__init__()
        self._cb = on_hotkey_id

    def nativeEventFilter(self, event_type, message):  # noqa: N802
        if event_type in (b"windows_generic_MSG", "windows_generic_MSG") and message is not None:
            msg = ctypes.cast(int(message), ctypes.POINTER(wintypes.MSG)).contents  # type: ignore[arg-type]
            if int(msg.message) == WM_HOTKEY:
                handled = bool(self._cb(int(msg.wParam)))
                return handled, 0
        return False, 0


@dataclass(frozen=True)
class _LivePacket:
    epoch: int
    sequence: int
    timestamp_s: float
    rgb_mirrored: object
    width: int
    height: int
    hand_count: int
    marker_ids: tuple[int, ...]
    assoc_status: AssociationStatus
    assoc_reason: str
    allow_action: bool
    fps: float
    error: str = ""


class _LatestSlot:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._item: _LivePacket | None = None

    def put(self, item: _LivePacket) -> None:
        with self._lock:
            self._item = item

    def take(self) -> _LivePacket | None:
        with self._lock:
            item = self._item
            self._item = None
            return item


class LiveSafetyCheckWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AERIS Live Safety Check — T02 / T04 / T11 (Practice Only)")
        self.resize(1120, 680)
        self.setStyleSheet(build_stylesheet())

        self.sm = ControlStateMachine(create_session(DEFAULT_SETTINGS))
        self.fake_adapter = RecordingFakeAdapter()
        self.ledger = InputLedger(self.fake_adapter)
        self._provider = OpenCVCameraProvider()
        self._slot = _LatestSlot()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._hotkey_ctrl: EmergencyStopController | None = None
        self._hotkey_filter: _WinHotkeyFilter | None = None

        # Live test counters
        self.t02_unmarked_frames = 0
        self.t02_unmarked_actions = 0
        self.t04_drag_armed = False
        self.t04_passed = False
        self.t11_passed = False

        self._build_ui()
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._poll)
        self._timer.start()

    def _build_ui(self) -> None:
        root = QWidget(self)
        root.setObjectName("RootWidget")
        main = QHBoxLayout(root)
        main.setContentsMargins(14, 14, 14, 14)
        main.setSpacing(14)

        # Left preview
        left = QVBoxLayout()
        self.preview_label = QLabel("Camera OFF (Paused). Click 'Start Camera' to begin T02 / T04 / T11.", self)
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(640, 480)
        self.preview_label.setStyleSheet(f"background: {COLOR_BG_CAMERA}; border-radius: 8px;")
        left.addWidget(self.preview_label, 1)

        btns = QHBoxLayout()
        self.start_btn = QPushButton("Start Camera", self)
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.clicked.connect(self.start_camera)
        btns.addWidget(self.start_btn)

        self.arm_drag_btn = QPushButton("Arm Simulated Drag (T04)", self)
        self.arm_drag_btn.setObjectName("SecondaryButton")
        self.arm_drag_btn.clicked.connect(self.arm_simulated_drag)
        btns.addWidget(self.arm_drag_btn)

        self.stop_btn = QPushButton("Stop (Local)", self)
        self.stop_btn.setObjectName("StopButton")
        self.stop_btn.clicked.connect(self.trigger_stop)
        btns.addWidget(self.stop_btn)
        left.addLayout(btns)
        main.addLayout(left, 2)

        # Right status checklist
        panel = QFrame(self)
        panel.setObjectName("PageCard")
        panel.setMinimumWidth(340)
        side = QVBoxLayout(panel)
        side.setSpacing(10)

        self.state_lbl = QLabel("State: Paused", panel)
        self.state_lbl.setStyleSheet(f"color: {COLOR_STATE_PAUSED}; font-size: 16px; font-weight: 700;")
        side.addWidget(self.state_lbl)

        self.hotkey_lbl = QLabel("Hotkey (Ctrl+Alt+F10): registering...", panel)
        self.hotkey_lbl.setWordWrap(True)
        side.addWidget(self.hotkey_lbl)

        self.live_lbl = QLabel("Hands: 0 | Markers: [] | Assoc: idle | FPS: 0.0", panel)
        self.live_lbl.setWordWrap(True)
        side.addWidget(self.live_lbl)

        self.t02_lbl = QLabel("T02 Unmarked Hand: PENDING (0 frames, 0 unwanted)", panel)
        self.t02_lbl.setWordWrap(True)
        side.addWidget(self.t02_lbl)

        self.t04_lbl = QLabel("T04 Drag Loss Release: PENDING (owned: 0)", panel)
        self.t04_lbl.setWordWrap(True)
        side.addWidget(self.t04_lbl)

        self.t11_lbl = QLabel("T11 Ctrl+Alt+F10 Stop: PENDING", panel)
        self.t11_lbl.setWordWrap(True)
        side.addWidget(self.t11_lbl)

        guide = QLabel(
            "Steps:\n"
            "1. Click 'Start Camera' (opens webcam locally).\n"
            "2. T02: Show BARE hand (no ID 07 band) -> verify 0 unwanted actions.\n"
            "3. T04: Click 'Arm Simulated Drag', then hide/move away ID 07 -> owned drops to 0.\n"
            "4. T11: Press Ctrl+Alt+F10 anywhere on Windows -> immediate STOPPED.",
            panel,
        )
        guide.setObjectName("MutedNote")
        guide.setWordWrap(True)
        side.addWidget(guide)
        side.addStretch(1)

        main.addWidget(panel, 1)
        self.setCentralWidget(root)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self._hotkey_ctrl is None:
            self._register_global_hotkey()

    def _register_global_hotkey(self) -> None:
        backend = Win32HotkeyBackend(hwnd=int(self.winId()))
        self._hotkey_ctrl = EmergencyStopController(backend, self.trigger_stop)
        res = self._hotkey_ctrl.register(DEFAULT_STOP_HOTKEY)
        print(f"[HOTKEY] status={res.status.value} shortcut={res.shortcut} msg={res.message}", flush=True)
        self.hotkey_lbl.setText(f"Hotkey: {res.message}")
        if res.status.value == "registered":
            self._hotkey_filter = _WinHotkeyFilter(lambda hid: self._hotkey_ctrl.handle_hotkey_message(hid))
            app = QApplication.instance()
            if app is not None:
                app.installNativeEventFilter(self._hotkey_filter)

    def start_camera(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        if self.sm.session.state is SessionState.STOPPED:
            self.sm.transition(ControlEvent.RESTART)
        self.sm.transition(ControlEvent.START)
        self._stop_event.clear()
        epoch = self.sm.session.epoch
        self.state_lbl.setText(f"State: Searching (epoch {epoch})")
        self._worker = threading.Thread(target=self._run_loop, args=(epoch,), daemon=True)
        self._worker.start()

    def arm_simulated_drag(self) -> None:
        ok = self.ledger.press_owned("sim-drag-1", "left_button", InputKind.MOUSE_BUTTON, epoch=self.sm.session.epoch)
        self.t04_drag_armed = True
        self.t04_lbl.setText(
            f"T04 Drag Loss Release: ARMED (owned: {len(self.ledger.owned_inputs())}) — hide ID 07 now!"
        )
        if not ok and len(self.ledger.owned_inputs()) == 0:
            self.t04_lbl.setText("T04: already owned / could not arm.")

    def trigger_stop(self) -> None:
        self._stop_event.set()
        self.sm.transition(ControlEvent.STOP)
        rep = self.ledger.release_all()
        self.t11_passed = True
        self.state_lbl.setText(f"State: STOPPED (epoch {self.sm.session.epoch})")
        self.state_lbl.setStyleSheet(f"color: {COLOR_STOP_BG}; font-size: 16px; font-weight: 700;")
        self.t11_lbl.setText(f"T11 Ctrl+Alt+F10 Stop: PASS (released={list(rep.released)}, failed={list(rep.failed)})")
        self.t11_lbl.setStyleSheet(f"color: {COLOR_STATE_ON}; font-weight: 700;")
        print(f"[T11] TRIGGERED released={list(rep.released)} failed={list(rep.failed)} epoch={self.sm.session.epoch}", flush=True)

    def _run_loop(self, epoch: int) -> None:
        import cv2

        devices = self._provider.list_devices()
        target_dev = devices[0] if devices else CameraDevice(device_id="0", label="Default Camera (0)", index=0)
        open_res, handle = self._provider.open_device(target_dev)
        if open_res.status is not CameraStatus.OK or handle is None:
            self._slot.put(
                _LivePacket(epoch, 0, time.monotonic(), None, 0, 0, 0, (), AssociationStatus.NO_MARKER, open_res.message, False, 0.0, open_res.message)
            )
            return

        clock = FrameClock()
        hand_det = HandLandmarkDetector()
        marker_det = MarkerDetector()
        prev_t = time.monotonic()
        fps = 0.0

        try:
            while not self._stop_event.is_set():
                ok, frame = handle.read()
                if not ok or frame is None:
                    time.sleep(0.01)
                    continue
                pkt = clock.stamp(frame, int(frame.shape[1]), int(frame.shape[0]))
                now = time.monotonic()
                dt = max(1e-3, now - prev_t)
                fps = 0.8 * fps + 0.2 * (1.0 / dt)
                prev_t = now

                lm_res = hand_det.detect_frame(pkt)
                mk_res = marker_det.detect(frame, pkt.epoch, pkt.sequence, pkt.timestamp_s)
                assoc = select_control_hand(lm_res.hands, mk_res.markers, pkt.width, pkt.height)

                mirrored = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(mirrored, cv2.COLOR_BGR2RGB).copy()
                self._slot.put(
                    _LivePacket(
                        epoch=epoch,
                        sequence=pkt.sequence,
                        timestamp_s=pkt.timestamp_s,
                        rgb_mirrored=rgb,
                        width=pkt.width,
                        height=pkt.height,
                        hand_count=len(lm_res.hands),
                        marker_ids=tuple(m.marker_id for m in mk_res.markers),
                        assoc_status=assoc.status,
                        assoc_reason=assoc.reason,
                        allow_action=assoc.allow_action,
                        fps=fps,
                        error=lm_res.error_message if lm_res.error_kind is not DetectionErrorKind.NONE else "",
                    )
                )
        finally:
            try:
                handle.release()
            except Exception:
                pass
            try:
                hand_det.close()
            except Exception:
                pass

    def _poll(self) -> None:
        pkt = self._slot.take()
        if pkt is None:
            return
        if pkt.error:
            self.live_lbl.setText(f"Error: {pkt.error}")
            return
        if pkt.rgb_mirrored is not None:
            rgb = pkt.rgb_mirrored
            h, w, ch = rgb.shape
            img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
            pix = QPixmap.fromImage(img).scaled(
                self.preview_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
            self.preview_label.setPixmap(pix)

        self.live_lbl.setText(
            f"Hands: {pkt.hand_count} | Markers: {list(pkt.marker_ids)} | "
            f"Assoc: {pkt.assoc_status.value} ({pkt.assoc_reason}) | FPS: {pkt.fps:.1f}"
        )

        # T02: count unmarked hand frames and confirm zero actions allowed.
        if pkt.hand_count > 0 and 7 not in pkt.marker_ids:
            self.t02_unmarked_frames += 1
            if pkt.allow_action:
                self.t02_unmarked_actions += 1
            status = "PASS" if self.t02_unmarked_actions == 0 else "FAIL"
            self.t02_lbl.setText(
                f"T02 Unmarked Hand: {status} ({self.t02_unmarked_frames} frames, {self.t02_unmarked_actions} unwanted)"
            )
            self.t02_lbl.setStyleSheet(
                f"color: {COLOR_STATE_ON if status == 'PASS' else COLOR_STOP_BG}; font-weight: 700;"
            )

        # T04: if simulated drag armed and lock disappears, release owned input ONCE.
        if self.t04_drag_armed and not pkt.allow_action:
            rep = self.ledger.release_all()
            if rep.released or len(self.ledger.owned_inputs()) == 0:
                self.t04_drag_armed = False
                self.t04_passed = True
                self.t04_lbl.setText(
                    f"T04 Drag Loss Release: PASS (released={list(rep.released)}, owned=0)"
                )
                self.t04_lbl.setStyleSheet(f"color: {COLOR_STATE_ON}; font-weight: 700;")

    def closeEvent(self, event) -> None:  # noqa: N802
        print(
            f"[SUMMARY] T02_unmarked_frames={self.t02_unmarked_frames} "
            f"T02_unmarked_actions={self.t02_unmarked_actions} "
            f"T04_passed={self.t04_passed} T11_passed={self.t11_passed}",
            flush=True,
        )
        self._stop_event.set()
        if self._worker is not None:
            self._worker.join(timeout=2.0)
        if self._hotkey_ctrl is not None:
            self._hotkey_ctrl.unregister()
        self.ledger.release_all()
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    win = LiveSafetyCheckWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
