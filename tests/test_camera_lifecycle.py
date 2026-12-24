"""Lifecycle tests for AERIS Phase 2 Part 2.5: stop, restart, switch, and epochs.

Uses deterministic fake cameras and bounded waits — never opens a real webcam.
"""

from __future__ import annotations

import os
import threading

import numpy as np
import pytest

from aeris.capture.camera import (
    CameraDevice,
    CameraOpenResult,
    CameraStatus,
    FakeCameraProvider,
    describe_camera_status,
)
from aeris.capture.frame_clock import FramePacket
from aeris.capture.worker import CaptureErrorKind, CaptureWorker, WorkerState
from aeris.config import DEFAULT_SETTINGS
from aeris.control.session import (
    Session,
    SessionState,
    create_session,
    is_frame_epoch_current,
    next_session_epoch,
    pause_session,
)


def _bgr_frame(val: int) -> np.ndarray:
    return np.full((4, 6, 3), val, dtype=np.uint8)


class _StreamingHandle:
    def __init__(self, frame_value: int, read_event: threading.Event | None = None, block_event: threading.Event | None = None) -> None:
        self._val = frame_value
        self._opened = True
        self.release_calls = 0
        self.read_event = read_event
        self.block_event = block_event

    def is_opened(self) -> bool:
        return self._opened

    def read(self) -> tuple[bool, object]:
        if self.read_event is not None:
            self.read_event.set()
        if self.block_event is not None:
            self.block_event.wait(timeout=2.0)
        return True, _bgr_frame(self._val)

    def release(self) -> None:
        self._opened = False
        self.release_calls += 1


class _LifecycleProvider:
    def __init__(
        self,
        outcomes: list[CameraStatus],
        block_event: threading.Event | None = None,
        read_event: threading.Event | None = None,
    ) -> None:
        self.backend_name = "lifecycle-fake"
        self._outcomes = list(outcomes)
        self.block_event = block_event
        self.read_event = read_event
        self.handles: list[_StreamingHandle] = []
        self.opened_devices: list[int] = []

    def list_devices(self, max_devices: int = 4) -> tuple[CameraDevice, ...]:
        del max_devices
        return (
            CameraDevice(index=0, label="Cam 0", backend=self.backend_name),
            CameraDevice(index=1, label="Cam 1", backend=self.backend_name),
        )

    def open_device(self, device: CameraDevice) -> tuple[CameraOpenResult, _StreamingHandle | None]:
        status = self._outcomes.pop(0) if self._outcomes else CameraStatus.OK
        self.opened_devices.append(device.index)
        if status is not CameraStatus.OK:
            return (
                CameraOpenResult(
                    status=status,
                    device=device,
                    message=describe_camera_status(status, device.label),
                ),
                None,
            )
        handle = _StreamingHandle(
            frame_value=10 + device.index,
            read_event=self.read_event,
            block_event=self.block_event,
        )
        self.handles.append(handle)
        return (
            CameraOpenResult(
                status=CameraStatus.OK,
                device=device,
                message=describe_camera_status(CameraStatus.OK, device.label),
            ),
            handle,
        )


def test_three_start_stop_cycles_release_once_each() -> None:
    provider = _LifecycleProvider([CameraStatus.OK, CameraStatus.OK, CameraStatus.OK])
    worker = CaptureWorker(provider=provider, read_backoff_s=0.002)
    cam0 = CameraDevice(index=0, label="Cam 0")

    epochs: list[int] = []
    for _cycle in range(3):
        running = threading.Event()
        worker._on_status = lambda st, ev=running: ev.set() if st.state is WorkerState.RUNNING else None  # type: ignore[assignment]
        ep = worker.start(cam0)
        epochs.append(ep)
        assert running.wait(timeout=1.0)
        # Repeated start while active must not create a second worker.
        same_ep = worker.start(cam0)
        assert same_ep == ep
        status = worker.stop(timeout_s=1.0)
        assert status.state is WorkerState.STOPPED
        assert worker.is_running() is False
        # Repeated stop is idempotent.
        status_again = worker.stop(timeout_s=1.0)
        assert status_again.state is WorkerState.STOPPED

    assert epochs == [1, 2, 3]
    assert len(provider.handles) == 3
    for handle in provider.handles:
        assert handle.release_calls == 1
        assert handle.is_opened() is False


def test_retry_after_denied_starts_cleanly_without_restart() -> None:
    done_err = threading.Event()
    provider = _LifecycleProvider([CameraStatus.ACCESS_DENIED, CameraStatus.OK])
    worker = CaptureWorker(
        provider=provider,
        read_backoff_s=0.002,
        on_status=lambda st: done_err.set() if st.state is WorkerState.ERROR else None,
    )
    cam0 = CameraDevice(index=0, label="Cam 0")

    ep1 = worker.start(cam0)
    assert done_err.wait(timeout=1.0)
    st1 = worker.stop(timeout_s=1.0)
    assert st1.state is WorkerState.ERROR
    assert st1.camera_status is CameraStatus.ACCESS_DENIED
    assert worker.is_running() is False

    # Retry succeeds on a bumped epoch without recreating the worker.
    ep2 = worker.start(cam0)
    assert ep2 == ep1 + 1
    st2 = worker.stop(timeout_s=1.0)
    assert st2.state is WorkerState.STOPPED
    assert len(provider.handles) == 1
    assert provider.handles[0].release_calls == 1


def test_switch_camera_releases_previous_before_opening_next() -> None:
    provider = _LifecycleProvider([CameraStatus.OK, CameraStatus.OK])
    worker = CaptureWorker(provider=provider, read_backoff_s=0.002)
    cam0 = CameraDevice(index=0, label="Cam 0")
    cam1 = CameraDevice(index=1, label="Cam 1")

    ep1 = worker.start(cam0)
    _st, ep2 = worker.switch_device(cam1, timeout_s=1.0)
    assert ep2 is not None and ep2 > ep1
    assert provider.handles[0].release_calls == 1
    assert provider.handles[0].is_opened() is False

    worker.stop(timeout_s=1.0)
    assert provider.handles[1].release_calls == 1
    assert provider.opened_devices == [0, 1]


def test_close_while_reading_and_old_frame_discarded_after_restart() -> None:
    read_event = threading.Event()
    provider = _LifecycleProvider([CameraStatus.OK, CameraStatus.OK], read_event=read_event)
    worker = CaptureWorker(provider=provider, read_backoff_s=0.002)
    cam0 = CameraDevice(index=0, label="Cam 0")

    ep1 = worker.start(cam0)
    assert read_event.wait(timeout=1.0)
    st1 = worker.stop(timeout_s=1.0)
    assert st1.state is WorkerState.STOPPED
    assert provider.handles[0].release_calls == 1
    assert worker.take_latest_frame() is None

    # Restart at a new epoch and inject a stale frame from epoch 1.
    ep2 = worker.start(cam0)
    assert ep2 > ep1
    stale_packet = FramePacket(
        epoch=ep1,
        sequence=99,
        timestamp_s=1.0,
        width=6,
        height=4,
        bgr=_bgr_frame(99),
    )
    worker.mailbox.put(stale_packet)
    assert worker.take_latest_frame() is None

    worker.stop(timeout_s=1.0)
    assert provider.handles[1].release_calls == 1


def test_switch_refused_while_ownership_unresolved() -> None:
    read_event = threading.Event()
    block_event = threading.Event()
    provider = _LifecycleProvider(
        [CameraStatus.OK, CameraStatus.OK],
        block_event=block_event,
        read_event=read_event,
    )
    worker = CaptureWorker(provider=provider)
    cam0 = CameraDevice(index=0, label="Cam 0")
    cam1 = CameraDevice(index=1, label="Cam 1")

    worker.start(cam0)
    assert read_event.wait(timeout=1.0)

    # Attempt switch with short timeout while native read is stalled.
    status, new_epoch = worker.switch_device(cam1, timeout_s=0.05)
    assert status.state is WorkerState.STOPPING
    assert status.error_kind is CaptureErrorKind.STOP_TIMEOUT
    assert new_epoch is None
    assert len(provider.handles) == 1

    block_event.set()
    final_status = worker.stop(timeout_s=1.0)
    assert final_status.state is WorkerState.STOPPED
    assert provider.handles[0].release_calls == 1


def test_session_epoch_helpers_and_clean_paused_state() -> None:
    session = create_session(DEFAULT_SETTINGS)
    assert session.state is SessionState.PAUSED
    assert session.epoch == 0
    assert is_frame_epoch_current(session, 0) is True
    assert is_frame_epoch_current(session, 1) is False

    active = Session(
        state=SessionState.ACTIVE,
        selected_hand="ID 07",
        held_inputs=("pinch",),
        settings=DEFAULT_SETTINGS,
        epoch=session.epoch,
    )
    paused = pause_session(active)
    assert paused.state is SessionState.PAUSED
    assert paused.selected_hand is None
    assert paused.held_inputs == ()
    assert paused.epoch == 0

    reopened = next_session_epoch(active)
    assert reopened.state is SessionState.PAUSED
    assert reopened.selected_hand is None
    assert reopened.held_inputs == ()
    assert reopened.epoch == 1
    assert is_frame_epoch_current(reopened, 0) is False
    assert is_frame_epoch_current(reopened, 1) is True


def test_dashboard_close_functional_after_camera_failure() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from aeris.startup import build_startup_report
    from aeris.ui.dashboard import AerisDashboard

    app = QApplication.instance() or QApplication([])
    provider = FakeCameraProvider(
        devices=[CameraDevice(index=0, label="Cam 0")],
        open_outcomes=[CameraStatus.ACCESS_DENIED, CameraStatus.OK],
    )
    window = AerisDashboard(report=build_startup_report(), camera_provider=provider)
    try:
        window.show()
        QApplication.processEvents()
        window.camera_setup_panel.start_button.click()
        QApplication.processEvents()
        assert window.camera_setup_panel.last_status is CameraStatus.ACCESS_DENIED

        # Retry succeeds, then close releases handle cleanly.
        window.camera_setup_panel.retry_button.click()
        QApplication.processEvents()
        assert window.camera_setup_panel.last_status is CameraStatus.OK
        assert len(provider.opened_handles) == 1
    finally:
        window.close()
        del app
    assert provider.opened_handles[0].release_calls == 1
    assert provider.opened_handles[0].is_opened() is False
