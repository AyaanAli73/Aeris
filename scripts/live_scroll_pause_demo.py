"""Practice-only live webcam tester for Part 8.4 scrolling & open-palm pause.

Safety & architecture rules:
- Starts PAUSED — camera opens ONLY after clicking **Start Camera**.
- Camera capture and MediaPipe Tasks inference run on a background thread
  with bounded latest-result delivery (UI never blocks).
- Analysis runs on unmirrored BGR frames; horizontal mirroring is applied
  strictly once for display.
- Strictly internal: scrolls an in-app QScrollArea only (zero OS input events,
  zero recording/saved images, zero network calls).
- Releases camera and detector cleanly on **Stop**, ``Esc``, or window close.
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

# Allow running directly as `python scripts/live_scroll_pause_demo.py`.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from aeris.capture.camera import CameraDevice, CameraStatus, OpenCVCameraProvider
from aeris.capture.frame_clock import FrameClock, FramePacket
from aeris.config import DEFAULT_SETTINGS
from aeris.control.scroll_pause import (
    ScrollPauseController,
    ScrollPausePose,
    ScrollPauseResult,
)
from aeris.control.session import ControlEvent, ControlStateMachine, SessionState, create_session
from aeris.ui.overlay import PauseProgressRing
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
from aeris.vision.types import DetectionErrorKind, HandObservation

PIXELS_PER_SCROLL_STEP = 48


@dataclass(frozen=True)
class LiveSample:
    """Latest detached result from the camera/vision worker thread."""

    epoch: int
    sequence: int
    timestamp_s: float
    rgb_mirrored: object
    width: int
    height: int
    hand: HandObservation | None
    fps: float
    error_message: str = ""


class _LatestSlot:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._item: LiveSample | None = None

    def put(self, item: LiveSample) -> None:
        with self._lock:
            self._item = item

    def take(self) -> LiveSample | None:
        with self._lock:
            item = self._item
            self._item = None
            return item

    def clear(self) -> None:
        with self._lock:
            self._item = None


class ScrollPauseLiveWindow(QMainWindow):
    """Interactive practice window for testing live webcam scroll & pause feel."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AERIS — Live Scroll & Open-Palm Pause Tester (Practice Only)")
        self.resize(1120, 700)
        self.setStyleSheet(
            f"""
            QMainWindow, QWidget#Root {{
                background-color: {COLOR_BG_WINDOW};
                color: {COLOR_TEXT_PRIMARY};
                font-family: {FONT_FAMILY};
                font-size: 13px;
            }}
            QFrame#Card {{
                background-color: {COLOR_BG_CARD};
                border: 1px solid {COLOR_BORDER};
                border-radius: 10px;
            }}
            QLabel#Preview {{
                background-color: {COLOR_BG_CAMERA};
                border: 1px solid {COLOR_BORDER};
                border-radius: 8px;
                color: {COLOR_TEXT_SECONDARY};
            }}
            QPushButton#StartBtn {{
                background-color: {COLOR_ACCENT_TEAL};
                color: #042F2E;
                border-radius: 6px;
                font-weight: 700;
                padding: 8px 16px;
            }}
            QPushButton#StopBtn {{
                background-color: {COLOR_STOP_BG};
                color: #FFFFFF;
                border-radius: 6px;
                font-weight: 700;
                padding: 8px 16px;
            }}
            QPushButton#SecondaryBtn {{
                background-color: {COLOR_BG_CARD};
                color: {COLOR_TEXT_PRIMARY};
                border: 1px solid {COLOR_BORDER};
                border-radius: 6px;
                font-weight: 600;
                padding: 8px 14px;
            }}
            """
        )

        self._sm = ControlStateMachine(create_session(DEFAULT_SETTINGS, epoch=0))
        self._clock = FrameClock(initial_epoch=0)
        self._scroll_ctrl = ScrollPauseController(
            dead_zone=0.02,
            scroll_step=0.05,
            max_delta=0.25,
            max_steps_per_frame=3,
            pause_dwell_s=1.0,
            natural_scroll=True,
            state_machine=self._sm,
        )
        self._slot = _LatestSlot()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._total_scroll_steps = 0

        self._build_ui()

        self._esc_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._esc_shortcut.activated.connect(self.stop_camera)

        self._timer = QTimer(self)
        self._timer.setInterval(25)
        self._timer.timeout.connect(self._poll_latest)

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("Root")
        self.setCentralWidget(root)

        outer = QVBoxLayout(root)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(12)

        # Top control bar
        bar = QHBoxLayout()
        bar.setSpacing(10)

        self.start_btn = QPushButton("Start Camera (Practice)")
        self.start_btn.setObjectName("StartBtn")
        self.start_btn.clicked.connect(self.start_camera)
        bar.addWidget(self.start_btn)

        self.resume_btn = QPushButton("Resume Control")
        self.resume_btn.setObjectName("SecondaryBtn")
        self.resume_btn.setEnabled(False)
        self.resume_btn.clicked.connect(self.resume_control)
        bar.addWidget(self.resume_btn)

        self.stop_btn = QPushButton("Stop Camera (Esc)")
        self.stop_btn.setObjectName("StopBtn")
        self.stop_btn.clicked.connect(self.stop_camera)
        bar.addWidget(self.stop_btn)

        bar.addStretch(1)

        self.state_badge = QLabel("State: Paused")
        self.state_badge.setStyleSheet(f"color: {COLOR_STATE_PAUSED}; font-weight: 700; font-size: 14px;")
        bar.addWidget(self.state_badge)
        outer.addLayout(bar)

        # Body: left webcam + pause ring, right scrollable practice feed
        body = QHBoxLayout()
        body.setSpacing(14)

        left_col = QVBoxLayout()
        left_col.setSpacing(10)

        self.preview_label = QLabel("Camera idle — click 'Start Camera (Practice)' to begin.\nNo OS mouse events will be sent.")
        self.preview_label.setObjectName("Preview")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(620, 460)
        left_col.addWidget(self.preview_label, 1)

        # Status & Open-palm pause ring card
        ring_card = QFrame()
        ring_card.setObjectName("Card")
        ring_layout = QHBoxLayout(ring_card)
        ring_layout.setContentsMargins(14, 10, 14, 10)
        ring_layout.setSpacing(12)

        self.pause_ring = PauseProgressRing(ring_card)
        ring_layout.addWidget(self.pause_ring)

        info_col = QVBoxLayout()
        info_col.setSpacing(2)
        self.pose_label = QLabel("Pose: —   |   FPS: 0.0   |   Scroll Steps: 0")
        self.pose_label.setStyleSheet(f"color: {COLOR_TEXT_PRIMARY}; font-weight: 600;")
        info_col.addWidget(self.pose_label)

        self.hint_label = QLabel(
            "• Scroll: raise Index + Middle (ring/pinky curled), move hand up/down.\n"
            "• Pause: hold all 4 fingers Open Palm steady for 1.0 s (ring fills to 100%)."
        )
        self.hint_label.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-size: 12px;")
        info_col.addWidget(self.hint_label)
        ring_layout.addLayout(info_col, 1)

        left_col.addWidget(ring_card)
        body.addLayout(left_col, 3)

        # Right column: scrollable practice list
        right_card = QFrame()
        right_card.setObjectName("Card")
        right_layout = QVBoxLayout(right_card)
        right_layout.setContentsMargins(12, 12, 12, 12)
        right_layout.setSpacing(8)

        feed_title = QLabel("Practice Scroll Feed (Internal Only)")
        feed_title.setStyleSheet(f"color: {COLOR_ACCENT_TEAL}; font-weight: 700;")
        right_layout.addWidget(feed_title)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setStyleSheet(f"border: 1px solid {COLOR_BORDER}; border-radius: 6px;")

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(10, 10, 10, 10)
        content_layout.setSpacing(8)
        for i in range(1, 37):
            item = QLabel(f"  #{i:02d}  —  Two-finger scroll test card  (raise index + middle)")
            item.setMinimumHeight(46)
            item.setStyleSheet(
                f"background-color: {'#15202B' if i % 2 else '#1A2634'};"
                f"border: 1px solid {COLOR_BORDER}; border-radius: 6px;"
                f"color: {COLOR_TEXT_PRIMARY}; padding: 6px;"
            )
            content_layout.addWidget(item)
        content_layout.addStretch(1)
        self.scroll_area.setWidget(content)
        right_layout.addWidget(self.scroll_area, 1)

        body.addWidget(right_card, 2)
        outer.addLayout(body, 1)

    def _set_state_badge(self) -> None:
        st = self._sm.session.state
        color = COLOR_STATE_ON if st is SessionState.ACTIVE else COLOR_STATE_PAUSED
        if st is SessionState.STOPPED:
            color = COLOR_STOP_BG
        self.state_badge.setText(f"State: {st.value}")
        self.state_badge.setStyleSheet(f"color: {color}; font-weight: 700; font-size: 14px;")
        self.resume_btn.setEnabled(
            self._worker is not None and self._worker.is_alive() and st is not SessionState.ACTIVE
        )

    def start_camera(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._slot.clear()
        epoch = self._clock.reset()
        self._scroll_ctrl.reset(new_epoch=epoch)
        self._total_scroll_steps = 0

        # Transition PAUSED -> SEARCHING -> READY -> ACTIVE explicitly on user Start click.
        if self._sm.session.state is SessionState.STOPPED:
            self._sm.transition(ControlEvent.RESTART)
        if self._sm.session.state is SessionState.PAUSED:
            self._sm.transition(ControlEvent.START)
        if self._sm.session.state is SessionState.SEARCHING:
            self._sm.transition(ControlEvent.LOCK_ACQUIRED, selected_hand="LIVE_TEST_HAND")
        if self._sm.session.state is SessionState.READY:
            self._sm.transition(ControlEvent.ENABLE_ACTIVE, neutral_pose=True, user_approved=True)
        self._set_state_badge()

        self.start_btn.setEnabled(False)
        self.preview_label.setText("Opening webcam and loading hand model…")

        self._worker = threading.Thread(target=self._capture_loop, args=(epoch,), daemon=True)
        self._worker.start()
        self._timer.start()

    def resume_control(self) -> None:
        if self._sm.session.state is SessionState.STOPPED:
            self._sm.transition(ControlEvent.RESTART)
        if self._sm.session.state is SessionState.PAUSED:
            self._sm.transition(ControlEvent.START)
        if self._sm.session.state is SessionState.SEARCHING:
            self._sm.transition(ControlEvent.LOCK_ACQUIRED, selected_hand="LIVE_TEST_HAND")
        if self._sm.session.state is SessionState.READY:
            self._sm.transition(ControlEvent.ENABLE_ACTIVE, neutral_pose=True, user_approved=True)
        self._scroll_ctrl.reset(new_epoch=self._clock.epoch)
        self.pause_ring.set_progress(0.0)
        self._set_state_badge()

    def stop_camera(self) -> None:
        self._timer.stop()
        self._stop_event.set()
        if self._worker is not None:
            self._worker.join(timeout=2.0)
            self._worker = None
        self._slot.clear()
        self.pause_ring.set_progress(0.0)
        if self._sm.session.state not in (SessionState.PAUSED, SessionState.STOPPED):
            self._sm.transition(ControlEvent.PAUSE)
        self.start_btn.setEnabled(True)
        self.preview_label.setPixmap(QPixmap())
        self.preview_label.setText("Camera stopped (Paused). Click 'Start Camera (Practice)' to test again.")
        self._set_state_badge()

    def _capture_loop(self, epoch: int) -> None:
        provider = OpenCVCameraProvider()
        res, handle = provider.open_device(CameraDevice(index=0, label="Camera 0", backend=provider.backend_name))
        if res.status is not CameraStatus.OK or handle is None:
            self._slot.put(
                LiveSample(
                    epoch=epoch,
                    sequence=0,
                    timestamp_s=time.monotonic(),
                    rgb_mirrored=None,
                    width=0,
                    height=0,
                    hand=None,
                    fps=0.0,
                    error_message=f"Could not open Camera 0: {res.message}",
                )
            )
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
                    inst_fps = 1.0 / dt
                    fps = inst_fps if fps == 0.0 else (0.85 * fps + 0.15 * inst_fps)

                h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
                pkt = self._clock.stamp(frame_bgr, w, h)
                now = pkt.timestamp_s
                seq = pkt.sequence
                obs = detector.detect_frame(pkt)

                err = ""
                if obs.error_kind is not DetectionErrorKind.NONE:
                    err = obs.error_message

                # Mirror strictly once for display only (analysis above stayed unmirrored).
                rgb_mirrored = frame_bgr[:, ::-1, 2::-1].copy()
                hand = obs.hands[0] if obs.hands else None
                self._slot.put(
                    LiveSample(
                        epoch=epoch,
                        sequence=seq,
                        timestamp_s=now,
                        rgb_mirrored=rgb_mirrored,
                        width=w,
                        height=h,
                        hand=hand,
                        fps=fps,
                        error_message=err,
                    )
                )
        finally:
            detector.close()
            handle.release()

    def _poll_latest(self) -> None:
        sample = self._slot.take()
        if sample is None:
            return
        if sample.error_message and sample.rgb_mirrored is None:
            self.preview_label.setText(sample.error_message)
            self.stop_btn.setEnabled(True)
            return

        if self._sm.session.state is SessionState.ACTIVE and sample.hand is not None:
            sp: ScrollPauseResult = self._scroll_ctrl.update(
                sample.hand,
                frame_width=float(sample.width),
                frame_height=float(sample.height),
                epoch=sample.epoch,
                sequence=sample.sequence,
                timestamp_s=sample.timestamp_s,
                lock_valid=True,
                pinch_active=False,
            )
            self.pause_ring.set_progress(sp.pause_progress)
            if sp.scroll_steps != 0:
                self._total_scroll_steps += sp.scroll_steps
                sb = self.scroll_area.verticalScrollBar()
                # Positive scroll_steps means scroll UP (smaller scrollbar value).
                sb.setValue(sb.value() - sp.scroll_steps * PIXELS_PER_SCROLL_STEP)
            if sp.pause_triggered:
                self._set_state_badge()
            pose_text = sp.pose.value.upper()
            if sp.reason == "open_palm_dwelling":
                pose_text = f"OPEN PALM ({int(round(sp.pause_progress * 100))}%)"
            elif sp.pause_triggered:
                pose_text = "PAUSED BY OPEN PALM"
        else:
            if self._sm.session.state is not SessionState.ACTIVE:
                self.pause_ring.set_progress(0.0)
            pose_text = "PAUSED" if self._sm.session.state is not SessionState.ACTIVE else "NO HAND"

        self.pose_label.setText(
            f"Pose: {pose_text}   |   FPS: {sample.fps:.1f}   |   Scroll Steps: {self._total_scroll_steps}"
        )

        # Render mirrored frame + 21-point skeleton overlay.
        rgb = sample.rgb_mirrored
        if rgb is not None:
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
            pixmap = QPixmap.fromImage(qimg)
            if sample.hand is not None:
                painter = QPainter(pixmap)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                lm = sample.hand.landmarks
                painter.setPen(QPen(QColor(COLOR_ACCENT_TEAL), 2.5))
                for a, b in HAND_CONNECTIONS:
                    ax, ay = (1.0 - lm[a].x) * w, lm[a].y * h
                    bx, by = (1.0 - lm[b].x) * w, lm[b].y * h
                    painter.drawLine(int(ax), int(ay), int(bx), int(by))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor("#F1F5F9"))
                for pt in lm:
                    px, py = (1.0 - pt.x) * w, pt.y * h
                    painter.drawEllipse(int(px) - 3, int(py) - 3, 6, 6)
                painter.end()

            scaled = pixmap.scaled(
                self.preview_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
            self.preview_label.setPixmap(scaled)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.stop_camera()
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    win = ScrollPauseLiveWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
