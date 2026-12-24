"""Single-owner background capture worker thread with bounded latest-frame delivery.

Design rules for Phase 2 Part 2.3:
- One owner worker thread handles open(), read(), and release().
- Frames are copied safely, stamped with epoch/sequence/monotonic timestamp,
  and written to a capacity-1 LatestFrameMailbox (never an unbounded queue).
- Cancellation is cooperative with bounded join timeouts.
- If a native backend stalls past the join timeout, the worker enters a
  recoverable STOPPING state and is NEVER forcibly terminated/destroyed.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from aeris.capture.camera import CameraDevice, CameraHandle, CameraProvider, CameraStatus
from aeris.capture.frame_clock import (
    FrameClock,
    FramePacket,
    LatestFrameMailbox,
    copy_frame_safely,
    validate_frame,
)


class WorkerState(str, Enum):
    """Lifecycle states of the capture worker."""

    IDLE = "idle"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"


class CaptureErrorKind(str, Enum):
    """Typed error categories reported by the capture worker."""

    NONE = "none"
    OPEN_FAILED = "open_failed"
    READ_FAILED = "read_failed"
    MALFORMED_FRAME = "malformed_frame"
    EOF = "eof"
    STOP_TIMEOUT = "stop_timeout"


@dataclass(frozen=True)
class WorkerStatus:
    """Immutable snapshot of capture worker health and counters."""

    state: WorkerState
    epoch: int
    error_kind: CaptureErrorKind = CaptureErrorKind.NONE
    message: str = ""
    camera_status: CameraStatus | None = None
    last_sequence: int = 0
    published_frames: int = 0
    dropped_frames: int = 0


class CaptureWorker:
    """Background frame capture worker owning one camera handle at a time."""

    def __init__(
        self,
        provider: CameraProvider,
        mailbox: LatestFrameMailbox | None = None,
        clock: FrameClock | None = None,
        on_status: Callable[[WorkerStatus], None] | None = None,
        read_backoff_s: float = 0.0,
    ) -> None:
        self._provider = provider
        self.mailbox = mailbox if mailbox is not None else LatestFrameMailbox()
        self.clock = clock if clock is not None else FrameClock()
        self._on_status = on_status
        self._read_backoff_s = max(0.0, read_backoff_s)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._accepting_epoch: int | None = None
        self._status = WorkerStatus(state=WorkerState.IDLE, epoch=self.clock.epoch)

    @property
    def active_epoch(self) -> int | None:
        """Current epoch accepting frames, or None when stopped/invalidated."""
        with self._lock:
            return self._accepting_epoch

    def can_start(self) -> bool:
        """Return True only when no previous owner thread is still alive."""
        return not self.is_running()

    def take_latest_frame(self) -> FramePacket | None:
        """Take the newest frame only if it belongs to the active epoch."""
        epoch = self.active_epoch
        if epoch is None:
            self.mailbox.clear()
            return None
        packet = self.mailbox.take(min_epoch=epoch)
        if packet is not None and packet.epoch != epoch:
            return None
        return packet

    def is_running(self) -> bool:
        """Return True if the owner thread is currently alive."""
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def get_status(self) -> WorkerStatus:
        """Return the latest immutable WorkerStatus snapshot."""
        with self._lock:
            return self._status

    def _set_status(
        self,
        state: WorkerState,
        epoch: int,
        error_kind: CaptureErrorKind = CaptureErrorKind.NONE,
        message: str = "",
        camera_status: CameraStatus | None = None,
    ) -> WorkerStatus:
        published, dropped = self.mailbox.stats()
        status = WorkerStatus(
            state=state,
            epoch=epoch,
            error_kind=error_kind,
            message=message,
            camera_status=camera_status,
            last_sequence=self.clock.sequence,
            published_frames=published,
            dropped_frames=dropped,
        )
        with self._lock:
            self._status = status
        if self._on_status is not None:
            self._on_status(status)
        return status

    def start(self, device: CameraDevice) -> int:
        """Start capturing ``device`` on a new background owner thread.

        If a previous owner thread is still alive (for example, stalled inside
        a native driver), refuses to start a overlapping thread and keeps the
        recoverable STOPPING status.
        """
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                current_epoch = self._status.epoch
                still_stopping = True
            else:
                still_stopping = False
                current_epoch = self.clock.reset()
                self.mailbox.clear()
                self._stop_event.clear()
                self._accepting_epoch = current_epoch
                thread = threading.Thread(
                    target=self._run_loop,
                    args=(device, current_epoch),
                    name=f"aeris-capture-worker-{current_epoch}",
                    daemon=True,
                )
                self._thread = thread

        if still_stopping:
            self._set_status(
                state=WorkerState.STOPPING,
                epoch=current_epoch,
                error_kind=CaptureErrorKind.STOP_TIMEOUT,
                message="Previous capture worker is still stopping; wait before restarting.",
            )
            return current_epoch

        self._set_status(
            state=WorkerState.STARTING,
            epoch=current_epoch,
            message=f"Opening {device.label} on background worker.",
        )
        thread.start()
        return current_epoch

    def request_stop(self) -> None:
        """Non-blocking cooperative stop signal (safe to call from UI thread)."""
        with self._lock:
            self._accepting_epoch = None
        self._stop_event.set()

    def stop(self, timeout_s: float = 1.0) -> WorkerStatus:
        """Request cooperative stop and wait up to ``timeout_s`` seconds."""
        self.request_stop()
        with self._lock:
            thread = self._thread
            epoch = self._status.epoch
            current_state = self._status.state
            was_running = thread is not None and thread.is_alive()

        if was_running and current_state is not WorkerState.ERROR:
            self.mailbox.clear()

        if thread is None:
            return self._set_status(
                state=WorkerState.STOPPED,
                epoch=epoch,
                message="Capture worker stopped.",
            )

        thread.join(timeout=max(0.0, timeout_s))
        if thread.is_alive():
            return self._set_status(
                state=WorkerState.STOPPING,
                epoch=epoch,
                error_kind=CaptureErrorKind.STOP_TIMEOUT,
                message=(
                    "Capture backend did not exit within the stop timeout; "
                    "worker remains in recoverable stopping state (thread not killed)."
                ),
            )

        with self._lock:
            self._thread = None
            current_state = self._status.state

        if current_state is WorkerState.ERROR:
            return self.get_status()

        return self._set_status(
            state=WorkerState.STOPPED,
            epoch=epoch,
            message="Capture worker stopped cleanly.",
        )

    def switch_device(
        self,
        device: CameraDevice,
        timeout_s: float = 1.0,
    ) -> tuple[WorkerStatus, int | None]:
        """Stop current device and start ``device`` on a new epoch if ownership is clear."""
        stop_status = self.stop(timeout_s=timeout_s)
        if stop_status.state is WorkerState.STOPPING or self.is_running():
            return stop_status, None
        self.mailbox.clear()
        new_epoch = self.start(device)
        return self.get_status(), new_epoch

    def _run_loop(self, device: CameraDevice, epoch: int) -> None:
        handle: CameraHandle | None = None
        errored = False
        try:
            result, handle = self._provider.open_device(device)

            if self._stop_event.is_set():
                return

            if result.status is not CameraStatus.OK or handle is None:
                errored = True
                self._set_status(
                    state=WorkerState.ERROR,
                    epoch=epoch,
                    error_kind=CaptureErrorKind.OPEN_FAILED,
                    message=result.message,
                    camera_status=result.status,
                )
                return

            self._set_status(
                state=WorkerState.RUNNING,
                epoch=epoch,
                message=f"Capturing from {device.label}.",
                camera_status=CameraStatus.OK,
            )

            while not self._stop_event.is_set():
                try:
                    ok, frame = handle.read()
                except Exception as exc:  # noqa: BLE001
                    if self._stop_event.is_set():
                        break
                    errored = True
                    self._set_status(
                        state=WorkerState.ERROR,
                        epoch=epoch,
                        error_kind=CaptureErrorKind.READ_FAILED,
                        message=f"Camera read failed ({type(exc).__name__}).",
                    )
                    break

                if self._stop_event.is_set():
                    break

                if not ok:
                    errored = True
                    self._set_status(
                        state=WorkerState.ERROR,
                        epoch=epoch,
                        error_kind=CaptureErrorKind.EOF,
                        message="Camera stream ended (EOF).",
                    )
                    break

                valid, width, height, reason = validate_frame(frame)
                if not valid:
                    errored = True
                    self._set_status(
                        state=WorkerState.ERROR,
                        epoch=epoch,
                        error_kind=CaptureErrorKind.MALFORMED_FRAME,
                        message=f"Malformed frame received: {reason}",
                    )
                    break

                owned = copy_frame_safely(frame)
                packet = self.clock.stamp(owned, width, height)
                self.mailbox.put(packet)

                if self._read_backoff_s > 0.0:
                    self._stop_event.wait(self._read_backoff_s)
        except Exception as exc:  # noqa: BLE001
            errored = True
            self._set_status(
                state=WorkerState.ERROR,
                epoch=epoch,
                error_kind=CaptureErrorKind.OPEN_FAILED,
                message=f"Capture worker error ({type(exc).__name__}).",
            )
        finally:
            if handle is not None:
                try:
                    handle.release()
                except Exception:  # noqa: BLE001
                    pass
            if not errored:
                self._set_status(
                    state=WorkerState.STOPPED,
                    epoch=epoch,
                    message="Capture worker stopped cleanly.",
                )
