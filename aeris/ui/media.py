"""Viewer-local Qt media player panel (Phase 13 Part 13.1).

Design rules:
- Uses ``PySide6.QtMultimedia`` (``QMediaPlayer``, ``QAudioOutput``,
  ``QVideoWidget``) lazily inside ``QtMediaBackend`` — **viewer audio only**,
  never alters Windows system volume.
- Injects ``FakeMediaBackend`` cleanly for deterministic offscreen testing.
- Starts cleanly stopped/paused with zero auto-play and zero audio hardware
  opened until the user selects a local authorized test clip.
- One short pinch per Play/Pause toggle; bounded relative volume drag stops
  immediately on release, tracking loss, pause, wrong mode, or Stop.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from aeris.control.media_actions import (
    DEFAULT_VIEWER_VOLUME,
    MediaActionController,
    MediaActionEvent,
    MediaActionKind,
    MediaPlaybackState,
    MediaTarget,
    clamp_viewer_volume,
)
from aeris.control.session import SessionMode, SessionState
from aeris.ui.theme import COLOR_BG_CAMERA, COLOR_STATE_PAUSED, build_stylesheet


class MediaPlayerBackend(Protocol):
    """Viewer-local playback backend contract (never changes system volume)."""

    affects_system_volume: bool

    def load(self, path: str) -> tuple[bool, str]: ...
    def play(self) -> None: ...
    def pause(self) -> None: ...
    def stop(self) -> None: ...
    def set_volume(self, level: float) -> None: ...
    def state(self) -> MediaPlaybackState: ...
    def volume(self) -> float: ...
    def widget(self) -> QWidget | None: ...


class FakeMediaBackend:
    """Deterministic in-memory media backend for unit & offscreen Qt tests."""

    def __init__(self, *, fail_load_reason: str | None = None) -> None:
        self.affects_system_volume = False
        self.fail_load_reason = fail_load_reason
        self.loaded_path: str | None = None
        self.play_count = 0
        self.pause_count = 0
        self.stop_count = 0
        self.volume_history: list[float] = []
        self._state = MediaPlaybackState.STOPPED
        self._volume = DEFAULT_VIEWER_VOLUME

    def load(self, path: str) -> tuple[bool, str]:
        if self.fail_load_reason is not None:
            self._state = MediaPlaybackState.ERROR
            return False, self.fail_load_reason
        self.loaded_path = path
        self._state = MediaPlaybackState.PAUSED
        return True, "loaded"

    def play(self) -> None:
        if self.loaded_path is None or self._state is MediaPlaybackState.ERROR:
            return
        self.play_count += 1
        self._state = MediaPlaybackState.PLAYING

    def pause(self) -> None:
        if self.loaded_path is None or self._state is MediaPlaybackState.ERROR:
            return
        self.pause_count += 1
        self._state = MediaPlaybackState.PAUSED

    def stop(self) -> None:
        self.stop_count += 1
        if self._state is not MediaPlaybackState.ERROR:
            self._state = MediaPlaybackState.STOPPED

    def set_volume(self, level: float) -> None:
        clamped = clamp_viewer_volume(level)
        self._volume = clamped
        self.volume_history.append(clamped)

    def state(self) -> MediaPlaybackState:
        return self._state

    def volume(self) -> float:
        return self._volume

    def widget(self) -> QWidget | None:
        return None


class QtMediaBackend:
    """Local PySide6 QtMultimedia backend (viewer-scoped QAudioOutput only)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
        from PySide6.QtMultimediaWidgets import QVideoWidget

        self._qurl = QUrl
        self._media_player_cls = QMediaPlayer
        self.affects_system_volume = False
        self._audio = QAudioOutput(parent)
        self._audio.setVolume(DEFAULT_VIEWER_VOLUME)
        self._video = QVideoWidget(parent)
        self._player = QMediaPlayer(parent)
        self._player.setAudioOutput(self._audio)
        self._player.setVideoOutput(self._video)
        self._loaded = False
        self._error = False

    def load(self, path: str) -> tuple[bool, str]:
        p = Path(path)
        if not p.is_file():
            self._loaded = False
            self._error = True
            return False, "file_not_found"
        self._error = False
        self._loaded = True
        self._player.setSource(self._qurl.fromLocalFile(str(p.resolve())))
        self._player.pause()
        return True, "loaded"

    def play(self) -> None:
        if self._loaded and not self._error:
            self._player.play()

    def pause(self) -> None:
        if self._loaded and not self._error:
            self._player.pause()

    def stop(self) -> None:
        self._player.stop()

    def set_volume(self, level: float) -> None:
        # Adjusts QAudioOutput attached to THIS QMediaPlayer only (never OS mixer).
        self._audio.setVolume(clamp_viewer_volume(level))

    def state(self) -> MediaPlaybackState:
        if self._error:
            return MediaPlaybackState.ERROR
        st = self._player.playbackState()
        if st == self._media_player_cls.PlaybackState.PlayingState:
            return MediaPlaybackState.PLAYING
        if st == self._media_player_cls.PlaybackState.PausedState:
            return MediaPlaybackState.PAUSED
        return MediaPlaybackState.STOPPED

    def volume(self) -> float:
        return clamp_viewer_volume(float(self._audio.volume()))

    def widget(self) -> QWidget | None:
        return self._video


class MediaViewerPanel(QFrame):
    """Offline viewer-local media playback panel with Play/Pause & volume handle."""

    state_changed = Signal(str)
    volume_changed = Signal(float)

    def __init__(
        self,
        backend: MediaPlayerBackend | None = None,
        controller: MediaActionController | None = None,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.backend: MediaPlayerBackend = (
            backend if backend is not None else QtMediaBackend(self)
        )
        self.controller = (
            controller if controller is not None else MediaActionController()
        )

        self.setObjectName("PageCard")
        self.setAccessibleName("AERIS Local Media Viewer")
        self.setStyleSheet(build_stylesheet())
        self._build_ui()
        self._sync_volume_ui(self.controller.volume)
        self._refresh_status()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("Local Media Viewer (Viewer Audio Only)", self)
        title.setObjectName("PreviewTitle")
        header.addWidget(title)
        header.addStretch(1)
        self.status_label = QLabel("State: Stopped", self)
        self.status_label.setObjectName("CameraBadge")
        self.status_label.setAccessibleName("Media playback status")
        header.addWidget(self.status_label)
        outer.addLayout(header)

        # Video stage (or placeholder frame when using fake backend).
        video_w = self.backend.widget()
        if video_w is not None:
            video_w.setMinimumHeight(240)
            outer.addWidget(video_w, 1)
        else:
            stage = QFrame(self)
            stage.setMinimumHeight(200)
            stage.setStyleSheet(f"background-color: {COLOR_BG_CAMERA}; border-radius: 8px;")
            stage_l = QVBoxLayout(stage)
            self.stage_label = QLabel("No local test video loaded", stage)
            self.stage_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            stage_l.addWidget(self.stage_label)
            outer.addWidget(stage, 1)

        # Controls row.
        controls = QHBoxLayout()
        controls.setSpacing(8)

        self.open_btn = QPushButton("Open Video…", self)
        self.open_btn.setObjectName("SecondaryButton")
        self.open_btn.setAccessibleName("Open local test video file")
        self.open_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.open_btn.clicked.connect(self._prompt_open_file)
        controls.addWidget(self.open_btn)

        self.play_pause_btn = QPushButton("Play / Pause", self)
        self.play_pause_btn.setObjectName("PrimaryButton")
        self.play_pause_btn.setAccessibleName("Play or pause local video")
        self.play_pause_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.play_pause_btn.clicked.connect(self.toggle_play_pause)
        controls.addWidget(self.play_pause_btn)

        self.stop_btn = QPushButton("Stop", self)
        self.stop_btn.setObjectName("StopButton")
        self.stop_btn.setAccessibleName("Stop local video and release handle")
        self.stop_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.stop_btn.clicked.connect(self.stop_playback)
        controls.addWidget(self.stop_btn)

        controls.addSpacing(12)
        vol_title = QLabel("Viewer Vol:", self)
        controls.addWidget(vol_title)

        self.volume_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setAccessibleName("Viewer-only volume slider")
        self.volume_slider.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.volume_slider.valueChanged.connect(self._on_slider_changed)
        controls.addWidget(self.volume_slider, 1)

        self.volume_label = QLabel("50%", self)
        self.volume_label.setMinimumWidth(42)
        controls.addWidget(self.volume_label)
        outer.addLayout(controls)

        self.note_label = QLabel(
            "Adjusts AERIS viewer audio only — Windows system volume is never modified.",
            self,
        )
        self.note_label.setObjectName("MutedNote")
        self.note_label.setStyleSheet(f"color: {COLOR_STATE_PAUSED};")
        self.note_label.setWordWrap(True)
        outer.addWidget(self.note_label)

    def _sync_volume_ui(self, level: float) -> None:
        clamped = clamp_viewer_volume(level)
        pct = int(round(clamped * 100))
        self.volume_slider.blockSignals(True)
        self.volume_slider.setValue(pct)
        self.volume_slider.blockSignals(False)
        self.volume_label.setText(f"{pct}%")

    def _on_slider_changed(self, pct: int) -> None:
        clamped = self.controller.set_volume(pct / 100.0)
        self.backend.set_volume(clamped)
        self.volume_label.setText(f"{int(round(clamped * 100))}%")
        self.volume_changed.emit(clamped)

    def _refresh_status(self, extra: str = "") -> None:
        st = self.backend.state().value
        text = f"State: {st}" + (f" ({extra})" if extra else "")
        self.status_label.setText(text)
        self.state_changed.emit(st)

    def _prompt_open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Authorized Local Test Video",
            "",
            "Video Files (*.mp4 *.mkv *.mov *.avi *.webm);;All Files (*.*)",
        )
        if path:
            self.load_file(path)

    def load_file(self, path: str) -> tuple[bool, str]:
        self.controller.release_all("loading_new_file")
        ok, reason = self.backend.load(path)
        if ok:
            self.backend.set_volume(self.controller.volume)
            self._refresh_status(Path(path).name)
        else:
            self._refresh_status(f"load failed: {reason}")
        return ok, reason

    def toggle_play_pause(self) -> None:
        st = self.backend.state()
        if st is MediaPlaybackState.ERROR:
            self._refresh_status("cannot play — load error")
            return
        if st is MediaPlaybackState.PLAYING:
            self.backend.pause()
        else:
            self.backend.play()
        self._refresh_status()

    def stop_playback(self) -> None:
        self.controller.stop()
        self.backend.stop()
        self._refresh_status("stopped")

    def handle_gesture_step(
        self,
        *,
        target: MediaTarget,
        pinch_active: bool,
        pointer_x: float,
        epoch: int,
        session_state: SessionState,
        mode: SessionMode,
        lock_valid: bool,
    ) -> MediaActionEvent:
        """Route one guarded gesture step to the viewer-local backend only."""
        event = self.controller.step(
            target=target,
            pinch_active=pinch_active,
            pointer_x=pointer_x,
            epoch=epoch,
            session_state=session_state,
            mode=mode,
            lock_valid=lock_valid,
        )
        if event.kind is MediaActionKind.TOGGLE_PLAY_PAUSE:
            self.toggle_play_pause()
        elif event.kind in (MediaActionKind.VOLUME_CHANGE, MediaActionKind.VOLUME_RELEASE):
            if event.volume is not None:
                self.backend.set_volume(event.volume)
                self._sync_volume_ui(event.volume)
                self.volume_changed.emit(event.volume)
        elif event.kind is MediaActionKind.STOP:
            self.backend.stop()
            self._refresh_status("stopped")
        return event
