"""Live 1366x768 desktop visual & touchless reach inspector for Part 9.1.

Safety rules:
- Opens at 1366x768 with camera IDLE (opens ONLY after clicking Start Camera).
- Strictly local draft mode: zero OS keystrokes, zero clicks behind window,
  zero recorded photos/videos, zero network calls.
- Hovering your mirrored index fingertip over the keyboard highlights the key
  under your reach (``set_selected_key``) so you can inspect corner reachability
  across Standard, Large Keys, and Left-Handed Reach layouts.
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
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
from aeris.control.calibration import compute_pinch_ratio
from aeris.control.filters import PinchHysteresis, PointerFilter
from aeris.control.session import SessionMode
from aeris.ui.keyboard import VirtualKeyboardPanel
from aeris.ui.theme import (
    COLOR_ACCENT_TEAL,
    COLOR_BG_CAMERA,
    COLOR_BG_CARD,
    COLOR_BG_WINDOW,
    COLOR_BORDER,
    COLOR_STATE_ON,
    COLOR_STATE_PAUSED,
    COLOR_STOP_BG,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    FONT_FAMILY,
)
from aeris.vision.landmarks import HAND_CONNECTIONS, HandLandmarkDetector
from aeris.vision.types import HandObservation


@dataclass(frozen=True)
class _Sample:
    epoch: int
    sequence: int
    width: int
    height: int
    rgb_mirrored: object
    hand: HandObservation | None
    fps: float
    error: str = ""


class _Latest:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._item: _Sample | None = None

    def put(self, s: _Sample) -> None:
        with self._lock:
            self._item = s

    def take(self) -> _Sample | None:
        with self._lock:
            s = self._item
            self._item = None
            return s

    def clear(self) -> None:
        with self._lock:
            self._item = None


class KeyboardInspectionWindow(QMainWindow):
    """1366x768 visual & optional webcam reach inspector for VirtualKeyboardPanel."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AERIS — Live Pinch-Typing Key Accuracy Tester 1366x768 (Local Only)")
        self.resize(1366, 768)
        self.setStyleSheet(
            f"""
            QMainWindow, QWidget#Root {{
                background-color: {COLOR_BG_WINDOW};
                color: {COLOR_TEXT_PRIMARY};
                font-family: {FONT_FAMILY};
                font-size: 13px;
            }}
            QFrame#TopBar {{
                background-color: {COLOR_BG_CARD};
                border: 1px solid {COLOR_BORDER};
                border-radius: 8px;
            }}
            QPushButton#StartBtn {{
                background-color: {COLOR_ACCENT_TEAL};
                color: #042F2E;
                border-radius: 6px;
                font-weight: 700;
                padding: 7px 14px;
            }}
            QPushButton#StopBtn {{
                background-color: {COLOR_STOP_BG};
                color: #FFFFFF;
                border-radius: 6px;
                font-weight: 700;
                padding: 7px 14px;
            }}
            QLabel#MiniCam {{
                background-color: {COLOR_BG_CAMERA};
                border: 1px solid {COLOR_BORDER};
                border-radius: 6px;
                color: {COLOR_TEXT_SECONDARY};
                font-size: 11px;
            }}
            """
        )

        self._clock = FrameClock(initial_epoch=1)
        self._slot = _Latest()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._pointer_filter = PointerFilter(alpha=0.35)
        self._pinch_hyst = PinchHysteresis(close_threshold=0.22, release_threshold=0.35)
        self._committed_count = 0
        self._cancelled_count = 0
        self._last_pinch_text = "—"

        self._build_ui()

        self._esc = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._esc.activated.connect(self.stop_camera)

        self._timer = QTimer(self)
        self._timer.setInterval(25)
        self._timer.timeout.connect(self._poll)

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("Root")
        self.setCentralWidget(root)

        outer = QVBoxLayout(root)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(8)

        # Compact top bar (keeps maximum height for 1366x768 keyboard inspection).
        top = QFrame()
        top.setObjectName("TopBar")
        top_layout = QHBoxLayout(top)
        top_layout.setContentsMargins(10, 6, 10, 6)
        top_layout.setSpacing(10)

        self.start_btn = QPushButton("Start Camera (Pinch-Type)")
        self.start_btn.setObjectName("StartBtn")
        self.start_btn.clicked.connect(self.start_camera)
        top_layout.addWidget(self.start_btn)

        self.stop_btn = QPushButton("Stop Camera (Esc)")
        self.stop_btn.setObjectName("StopBtn")
        self.stop_btn.clicked.connect(self.stop_camera)
        top_layout.addWidget(self.stop_btn)

        info_col = QVBoxLayout()
        info_col.setSpacing(2)
        self.status_label = QLabel("Window: 1366×768 | Cam: OFF | OS: OFF | Hover: — | Pinch: —")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet(f"color: {COLOR_STATE_PAUSED}; font-weight: 600;")
        info_col.addWidget(self.status_label)

        self.event_label = QLabel("Try typing 'AERIS' or 'SS' by hovering + pinching! Committed: 0 | Cancelled: 0")
        self.event_label.setWordWrap(True)
        self.event_label.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-size: 12px;")
        info_col.addWidget(self.event_label)
        top_layout.addLayout(info_col, 1)

        self.mini_cam = QLabel("Cam OFF")
        self.mini_cam.setObjectName("MiniCam")
        self.mini_cam.setFixedSize(160, 90)
        self.mini_cam.setAlignment(Qt.AlignmentFlag.AlignCenter)
        top_layout.addWidget(self.mini_cam)

        outer.addWidget(top, 0)

        # Full VirtualKeyboardPanel below top bar.
        self.keyboard = VirtualKeyboardPanel(root)
        self.keyboard.insert_requested.connect(self._on_insert)
        self.keyboard.cancelled.connect(self._on_cancel)
        outer.addWidget(self.keyboard, 1)

    def _on_insert(self, text: str) -> None:
        self.event_label.setText(f"Local Insert signal ({len(text)} chars, no OS send)")

    def _on_cancel(self, cleared: str) -> None:
        self.event_label.setText(f"Cancelled draft ({len(cleared)} chars cleared)")

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._refresh_status_line(None)

    def _refresh_status_line(self, hovered: str | None, fps: float = 0.0, pending: str | None = None) -> None:
        cam_on = self._worker is not None and self._worker.is_alive()
        cam_txt = f"ON ({fps:.1f} fps)" if cam_on else "OFF"
        color = COLOR_STATE_ON if cam_on else COLOR_STATE_PAUSED
        self.status_label.setStyleSheet(f"color: {color}; font-weight: 600;")
        pend_txt = f" [HOLD {pending}]" if pending else ""
        self.status_label.setText(
            f"Win: {self.width()}×{self.height()} | Cam: {cam_txt} | OS: OFF | Hover: {hovered or '—'}{pend_txt} | Pinch: {self._last_pinch_text}"
        )

    def start_camera(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._slot.clear()
        epoch = self._clock.reset()
        self._pointer_filter.reset()
        self._pinch_hyst.reset(require_open_before_entry=False)
        self.keyboard.selector.reset(new_epoch=epoch)
        self._committed_count = 0
        self._cancelled_count = 0
        self._last_pinch_text = "—"
        self.event_label.setText("Try typing 'AERIS' or 'SS' by hovering + pinching! Committed: 0 | Cancelled: 0")
        self.start_btn.setEnabled(False)
        self.mini_cam.setText("Opening…")
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()
        self._timer.start()

    def stop_camera(self) -> None:
        self._timer.stop()
        self._stop_event.set()
        if self._worker is not None:
            self._worker.join(timeout=2.0)
            self._worker = None
        self._slot.clear()
        self._pointer_filter.reset()
        self._pinch_hyst.reset(require_open_before_entry=True)
        self.keyboard.clear_pending_selection("stopped")
        self._last_pinch_text = "—"
        self.start_btn.setEnabled(True)
        self.mini_cam.setPixmap(QPixmap())
        self.mini_cam.setText("Cam OFF")
        self._refresh_status_line(None)

    def _loop(self) -> None:
        provider = OpenCVCameraProvider()
        res, handle = provider.open_device(CameraDevice(index=0, label="Camera 0", backend=provider.backend_name))
        if res.status is not CameraStatus.OK or handle is None:
            self._slot.put(_Sample(epoch=0, sequence=0, width=0, height=0, rgb_mirrored=None, hand=None, fps=0.0, error=res.message))
            return

        detector = HandLandmarkDetector()
        prev_t = time.monotonic()
        fps = 0.0
        try:
            while not self._stop_event.is_set():
                ok, frame_bgr = handle.read()
                if not ok or frame_bgr is None:
                    continue
                now = time.monotonic()
                dt = now - prev_t
                prev_t = now
                if dt > 0:
                    inst = 1.0 / dt
                    fps = inst if fps == 0.0 else (0.85 * fps + 0.15 * inst)

                h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
                pkt = self._clock.stamp(frame_bgr, w, h)
                obs = detector.detect_frame(pkt)
                rgb_mirrored = frame_bgr[:, ::-1, 2::-1].copy()
                hand = obs.hands[0] if obs.hands else None
                self._slot.put(_Sample(epoch=pkt.epoch, sequence=pkt.sequence, width=w, height=h, rgb_mirrored=rgb_mirrored, hand=hand, fps=fps))
        finally:
            detector.close()
            handle.release()

    def _poll(self) -> None:
        sample = self._slot.take()
        if sample is None:
            return
        if sample.error and sample.rgb_mirrored is None:
            self.mini_cam.setText("Error")
            self.event_label.setText(sample.error)
            return

        hovered: str | None = None
        pending: str | None = None
        pinch_active = False

        if sample.hand is not None and sample.width > 0 and sample.height > 0:
            ratio, _ = compute_pinch_ratio(sample.hand, float(sample.width), float(sample.height))
            pinch_active, _ = self._pinch_hyst.update(ratio)
            if ratio is not None:
                self._last_pinch_text = f"{ratio:.2f} {'PINCH' if pinch_active else 'OPEN'}"
            else:
                self._last_pinch_text = "—"

            tip = sample.hand.landmarks[8]
            raw_x = max(0.0, min(1.0, 1.0 - float(tip.x)))
            raw_y = max(0.0, min(1.0, float(tip.y)))
            smoothed = self._pointer_filter.update(raw_x, raw_y)
            px = smoothed[0] * max(1, self.keyboard.width() - 1) if smoothed else raw_x * max(1, self.keyboard.width() - 1)
            py = smoothed[1] * max(1, self.keyboard.height() - 1) if smoothed else raw_y * max(1, self.keyboard.height() - 1)

            ks = self.keyboard.selector.update(
                pointer_xy=(px, py),
                keys=self.keyboard.key_rects(),
                pinch_active=pinch_active,
                epoch=sample.epoch,
                sequence=sample.sequence,
                layout_version=self.keyboard.layout_version,
                mode=SessionMode.KEYBOARD,
                lock_valid=True,
            )
            hovered = ks.hovered_key_id
            pending = ks.pending_key_id
            if ks.cancelled:
                self._cancelled_count += 1
                self.event_label.setText(
                    f"Cancelled ({ks.reason}) | Committed: {self._committed_count} | Cancelled: {self._cancelled_count}"
                )
            elif ks.committed_key_id is not None:
                self._committed_count += 1
                self.keyboard.activate_key_id(ks.committed_key_id)
                self.event_label.setText(
                    f"Typed '{ks.committed_key_id}' (1 commit, blocked click-through) | Committed: {self._committed_count} | Cancelled: {self._cancelled_count}"
                )
            self.keyboard.set_selected_key(pending or hovered)
        else:
            self._last_pinch_text = "no hand"
            self._pointer_filter.reset()
            ks = self.keyboard.selector.clear_pending("lock_lost", require_open=True)
            if ks.cancelled:
                self._cancelled_count += 1
                self.event_label.setText(
                    f"Cancelled (hand lost) | Committed: {self._committed_count} | Cancelled: {self._cancelled_count}"
                )
            self.keyboard.set_selected_key(None)

        self._refresh_status_line(hovered, sample.fps, pending=pending)

        rgb = sample.rgb_mirrored
        if rgb is not None:
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
            pix = QPixmap.fromImage(qimg)
            if sample.hand is not None:
                painter = QPainter(pix)
                lm = sample.hand.landmarks
                painter.setPen(QPen(QColor(COLOR_ACCENT_TEAL), 2.0))
                for a, b in HAND_CONNECTIONS:
                    painter.drawLine(int((1.0 - lm[a].x) * w), int(lm[a].y * h), int((1.0 - lm[b].x) * w), int(lm[b].y * h))
                painter.setBrush(QColor(COLOR_STATE_PAUSED if pinch_active else "#F1F5F9"))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(int((1.0 - lm[8].x) * w) - 6, int(lm[8].y * h) - 6, 12, 12)
                painter.end()
            self.mini_cam.setPixmap(pix.scaled(self.mini_cam.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation))

    def closeEvent(self, event) -> None:  # noqa: N802
        self.stop_camera()
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    win = KeyboardInspectionWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
