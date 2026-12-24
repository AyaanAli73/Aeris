"""Deterministic tests for AERIS Phase 2 Part 2.3 capture worker and mailbox.

Uses fake cameras, fake monotonic clock, and bounded waits — never opens a
physical webcam or blocks indefinitely.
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
    describe_camera_status,
)
from aeris.capture.frame_clock import FrameClock, LatestFrameMailbox, validate_frame
from aeris.capture.worker import CaptureErrorKind, CaptureWorker, WorkerState


class _FakeClock:
    def __init__(self, start: float = 100.0, step: float = 0.016) -> None:
        self.now = start
        self.step = step

    def __call__(self) -> float:
        val = self.now
        self.now += self.step
        return val


class _ScriptedHandle:
    def __init__(
        self,
        reads: list[tuple[bool, object]],
        block_on_read: threading.Event | None = None,
        read_started: threading.Event | None = None,
    ) -> None:
        self._reads = list(reads)
        self._opened = True
        self.release_calls = 0
        self.block_on_read = block_on_read
        self.read_started = read_started

    def is_opened(self) -> bool:
        return self._opened

    def read(self) -> tuple[bool, object]:
        if self.read_started is not None:
            self.read_started.set()
        if self.block_on_read is not None:
            self.block_on_read.wait(timeout=2.0)
        if not self._reads:
            return False, None
        return self._reads.pop(0)

    def release(self) -> None:
        self._opened = False
        self.release_calls += 1


class _ScriptedProvider:
    def __init__(
        self,
        status: CameraStatus,
        handle: _ScriptedHandle | None,
        open_started: threading.Event | None = None,
        open_gate: threading.Event | None = None,
    ) -> None:
        self.backend_name = "scripted-fake"
        self._status = status
        self._handle = handle
        self.open_started = open_started
        self.open_gate = open_gate

    def list_devices(self, max_devices: int = 4) -> tuple[CameraDevice, ...]:
        del max_devices
        return (CameraDevice(index=0, label="Scripted Cam", backend=self.backend_name),)

    def open_device(self, device: CameraDevice) -> tuple[CameraOpenResult, _ScriptedHandle | None]:
        if self.open_started is not None:
            self.open_started.set()
        if self.open_gate is not None:
            self.open_gate.wait(timeout=2.0)
        return (
            CameraOpenResult(
                status=self._status,
                device=device,
                message=describe_camera_status(self._status, device.label),
            ),
            self._handle,
        )


def _make_frame(value: int, height: int = 4, width: int = 6) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


def test_latest_frame_mailbox_keeps_only_newest_pending_frame() -> None:
    clock = _FakeClock(start=10.0, step=0.5)
    fc = FrameClock(clock=clock)
    epoch = fc.reset()
    mailbox = LatestFrameMailbox()

    for idx in range(1, 11):
        pkt = fc.stamp(_make_frame(idx), width=6, height=4)
        mailbox.put(pkt)

    assert mailbox.published_count == 10
    assert mailbox.dropped_count == 9
    latest = mailbox.take(min_epoch=epoch)
    assert latest is not None
    assert latest.epoch == epoch
    assert latest.sequence == 10
    assert latest.timestamp_s == pytest.approx(14.5)
    assert int(latest.bgr[0, 0, 0]) == 10
    assert mailbox.take() is None


def test_mailbox_epoch_filtering_drops_stale_packet() -> None:
    fc = FrameClock(clock=_FakeClock())
    ep1 = fc.reset()
    mailbox = LatestFrameMailbox()
    mailbox.put(fc.stamp(_make_frame(1), width=6, height=4))
    ep2 = fc.reset()
    assert ep2 > ep1
    assert mailbox.take(min_epoch=ep2) is None


def test_worker_fast_stream_copies_frames_and_keeps_latest() -> None:
    source_frames = [_make_frame(i) for i in range(1, 6)]
    handle = _ScriptedHandle([(True, f) for f in source_frames])
    provider = _ScriptedProvider(CameraStatus.OK, handle)
    fc = FrameClock(clock=_FakeClock(start=50.0, step=1.0))
    mailbox = LatestFrameMailbox()
    done = threading.Event()

    def _on_status(st: object) -> None:
        if getattr(st, "state", None) is WorkerState.ERROR:
            done.set()

    worker = CaptureWorker(provider=provider, mailbox=mailbox, clock=fc, on_status=_on_status)
    device = CameraDevice(index=0, label="Fast Fake")

    epoch = worker.start(device)
    assert done.wait(timeout=1.0)
    status = worker.stop(timeout_s=1.0)
    # Worker hits EOF after 5 frames and releases handle cleanly.
    assert handle.release_calls == 1
    assert status.epoch == epoch
    assert status.error_kind is CaptureErrorKind.EOF

    # Mutate original source array after capture; mailbox copy must stay intact.
    source_frames[-1][:] = 255
    pkt = mailbox.take(min_epoch=epoch)
    assert pkt is not None
    assert pkt.sequence == 5
    assert pkt.width == 6
    assert pkt.height == 4
    assert int(pkt.bgr[0, 0, 0]) == 5
    assert mailbox.dropped_count == 4


def test_worker_slow_open_cancellation_releases_handle_without_publishing() -> None:
    open_started = threading.Event()
    open_gate = threading.Event()
    handle = _ScriptedHandle([(True, _make_frame(1))])
    provider = _ScriptedProvider(
        CameraStatus.OK,
        handle,
        open_started=open_started,
        open_gate=open_gate,
    )
    worker = CaptureWorker(provider=provider)
    worker.start(CameraDevice(index=0, label="Slow Open Cam"))

    assert open_started.wait(timeout=1.0)
    # Request cooperative stop before open finishes.
    worker.request_stop()
    open_gate.set()
    status = worker.stop(timeout_s=1.0)

    assert status.state is WorkerState.STOPPED
    assert handle.release_calls == 1
    assert worker.mailbox.peek() is None


def test_worker_slow_read_enters_recoverable_stopping_state() -> None:
    read_started = threading.Event()
    block_on_read = threading.Event()
    handle = _ScriptedHandle(
        [(True, _make_frame(1))],
        block_on_read=block_on_read,
        read_started=read_started,
    )
    provider = _ScriptedProvider(CameraStatus.OK, handle)
    worker = CaptureWorker(provider=provider)
    worker.start(CameraDevice(index=0, label="Slow Read Cam"))

    assert read_started.wait(timeout=1.0)
    # Bounded stop returns promptly with STOPPING instead of killing thread.
    status = worker.stop(timeout_s=0.05)
    assert status.state is WorkerState.STOPPING
    assert status.error_kind is CaptureErrorKind.STOP_TIMEOUT
    assert worker.is_running() is True

    # Starting another worker while stalled must not overwrite the live thread.
    worker.start(CameraDevice(index=0, label="Second Try"))
    assert worker.get_status().state is WorkerState.STOPPING

    # Unblock native read and confirm clean exit + handle release.
    block_on_read.set()
    final_status = worker.stop(timeout_s=1.0)
    assert final_status.state is WorkerState.STOPPED
    assert worker.is_running() is False
    assert handle.release_calls == 1


@pytest.mark.parametrize(
    "bad_frame",
    [
        None,
        np.zeros((4, 6), dtype=np.uint8),
        np.zeros((0, 6, 3), dtype=np.uint8),
        np.zeros((4, 6, 1), dtype=np.uint8),
    ],
)
def test_worker_reports_malformed_frame_and_releases(bad_frame: object) -> None:
    valid, _w, _h, _reason = validate_frame(bad_frame)
    assert valid is False

    handle = _ScriptedHandle([(True, bad_frame)])
    provider = _ScriptedProvider(CameraStatus.OK, handle)
    worker = CaptureWorker(provider=provider)
    worker.start(CameraDevice(index=0, label="Malformed Cam"))

    status = worker.stop(timeout_s=1.0)
    assert status.state is WorkerState.ERROR
    assert status.error_kind is CaptureErrorKind.MALFORMED_FRAME
    assert handle.release_calls == 1


def test_worker_reports_open_failure_with_camera_status() -> None:
    provider = _ScriptedProvider(CameraStatus.ACCESS_DENIED, None)
    worker = CaptureWorker(provider=provider)
    worker.start(CameraDevice(index=0, label="Denied Cam"))

    status = worker.stop(timeout_s=1.0)
    assert status.state is WorkerState.ERROR
    assert status.error_kind is CaptureErrorKind.OPEN_FAILED
    assert status.camera_status is CameraStatus.ACCESS_DENIED


def test_stop_button_stays_responsive_in_ui() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from aeris.control.session import SessionState
    from aeris.startup import build_startup_report
    from aeris.ui.dashboard import AerisDashboard

    app = QApplication.instance() or QApplication([])
    window = AerisDashboard(report=build_startup_report())
    try:
        window.show()
        QApplication.processEvents()
        window.stop_button.click()
        QApplication.processEvents()
        assert window.session.state is SessionState.PAUSED
        assert window.stop_button.isEnabled()
    finally:
        window.close()
        del app
