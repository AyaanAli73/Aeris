"""Bounded vision result mailbox and background inference worker.

Design rules for Phase 3 Part 3.5:
- Keyed strictly by ``(epoch, sequence)``: late results from an old epoch or
  an older frame sequence are discarded and never overwrite newer state.
- Empty (no-hand) results immediately clear the previous hand observation.
- Configurable monotonic stale-result timeout transitions display status to
  ``Tracking unavailable`` instead of showing the previous hand.
- Logs/tracks integer counts only (never stores images).
- Cancels vision cleanly on camera stop or model failure without enabling
  pointer actions.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from aeris.capture.frame_clock import LatestFrameMailbox
from aeris.vision.landmarks import HandLandmarkDetector
from aeris.vision.types import DetectionErrorKind, FrameLandmarks

DEFAULT_STALE_TIMEOUT_S = 0.5


class TrackingDisplayState(str, Enum):
    """High-level observation state shown on the preview overlay."""

    SEARCHING = "Searching"
    TRACKING = "Tracking"
    UNAVAILABLE = "Tracking unavailable"


class FreshnessDecision(str, Enum):
    """Decision taken when submitting a FrameLandmarks result."""

    ACCEPTED = "accepted"
    DISCARDED_OLD_EPOCH = "discarded_old_epoch"
    DISCARDED_OUT_OF_ORDER = "discarded_out_of_order"


@dataclass(frozen=True)
class VisionCounters:
    """Image-free diagnostic counts for the vision freshness pipeline."""

    accepted: int = 0
    empty_results: int = 0
    discarded_old_epoch: int = 0
    discarded_out_of_order: int = 0
    stale_timeouts: int = 0
    errors: int = 0


class VisionResultMailbox:
    """Thread-safe capacity-1 mailbox enforcing epoch, sequence, and freshness."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        stale_timeout_s: float = DEFAULT_STALE_TIMEOUT_S,
        initial_epoch: int = 0,
    ) -> None:
        if stale_timeout_s <= 0:
            raise ValueError("stale_timeout_s must be positive.")
        self._clock = clock
        self._stale_timeout_s = float(stale_timeout_s)
        self._lock = threading.Lock()

        self._active_epoch: int | None = initial_epoch
        self._last_accepted_seq: int | None = None
        self._latest: FrameLandmarks | None = None

        self._accepted = 0
        self._empty_results = 0
        self._discarded_old_epoch = 0
        self._discarded_out_of_order = 0
        self._stale_timeouts = 0
        self._errors = 0

    def reset_epoch(self, new_epoch: int) -> None:
        """Advance/set active epoch and clear any pending or previous hand state."""
        with self._lock:
            self._active_epoch = new_epoch
            self._last_accepted_seq = None
            self._latest = None

    def invalidate(self) -> None:
        """Invalidate current epoch (e.g., on camera stop) and clear pending hand."""
        with self._lock:
            self._active_epoch = None
            self._last_accepted_seq = None
            self._latest = None

    def submit(self, observation: FrameLandmarks) -> FreshnessDecision:
        """Submit a FrameLandmarks result, discarding old-epoch or out-of-order entries."""
        with self._lock:
            if self._active_epoch is None or observation.epoch != self._active_epoch:
                self._discarded_old_epoch += 1
                return FreshnessDecision.DISCARDED_OLD_EPOCH

            if (
                self._last_accepted_seq is not None
                and observation.sequence <= self._last_accepted_seq
            ):
                self._discarded_out_of_order += 1
                return FreshnessDecision.DISCARDED_OUT_OF_ORDER

            self._last_accepted_seq = observation.sequence
            self._latest = observation
            self._accepted += 1
            if observation.error_kind is not DetectionErrorKind.NONE:
                self._errors += 1
            elif len(observation.hands) == 0:
                self._empty_results += 1
            return FreshnessDecision.ACCEPTED

    def take_current(self) -> tuple[FrameLandmarks | None, TrackingDisplayState]:
        """Return the latest valid observation and display state (never stale hands)."""
        with self._lock:
            if self._active_epoch is None:
                self._latest = None
                return None, TrackingDisplayState.UNAVAILABLE

            obs = self._latest
            if obs is None:
                return None, TrackingDisplayState.SEARCHING

            if obs.error_kind is not DetectionErrorKind.NONE:
                self._latest = None
                return obs, TrackingDisplayState.UNAVAILABLE

            age_s = float(self._clock()) - obs.timestamp_s
            if age_s > self._stale_timeout_s:
                self._latest = None
                self._stale_timeouts += 1
                return None, TrackingDisplayState.UNAVAILABLE

            if len(obs.hands) == 0:
                return obs, TrackingDisplayState.SEARCHING

            return obs, TrackingDisplayState.TRACKING

    def counters(self) -> VisionCounters:
        """Return immutable image-free counts snapshot."""
        with self._lock:
            return VisionCounters(
                accepted=self._accepted,
                empty_results=self._empty_results,
                discarded_old_epoch=self._discarded_old_epoch,
                discarded_out_of_order=self._discarded_out_of_order,
                stale_timeouts=self._stale_timeouts,
                errors=self._errors,
            )


class VisionWorker:
    """Background inference worker draining LatestFrameMailbox into VisionResultMailbox."""

    def __init__(
        self,
        frame_mailbox: LatestFrameMailbox,
        detector: HandLandmarkDetector,
        result_mailbox: VisionResultMailbox | None = None,
        poll_interval_s: float = 0.005,
    ) -> None:
        self._frame_mailbox = frame_mailbox
        self._detector = detector
        self.result_mailbox = (
            result_mailbox if result_mailbox is not None else VisionResultMailbox()
        )
        self._poll_interval_s = max(0.001, poll_interval_s)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._active_epoch: int | None = None
        self.cancelled_on_error = False

    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def start(self, epoch: int) -> bool:
        """Start processing frames for ``epoch`` if no prior thread is alive."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._active_epoch = epoch
            self.cancelled_on_error = False
            self._stop_event.clear()
            self.result_mailbox.reset_epoch(epoch)
            thread = threading.Thread(
                target=self._run_loop,
                args=(epoch,),
                name=f"aeris-vision-worker-{epoch}",
                daemon=True,
            )
            self._thread = thread
        thread.start()
        return True

    def request_stop(self) -> None:
        """Non-blocking cooperative stop and immediate mailbox invalidation."""
        self.result_mailbox.invalidate()
        self._stop_event.set()

    def stop(self, timeout_s: float = 1.0) -> bool:
        """Stop cooperatively with bounded wait. Returns True if thread exited."""
        self.request_stop()
        with self._lock:
            thread = self._thread
        if thread is None:
            return True
        thread.join(timeout=max(0.0, timeout_s))
        if thread.is_alive():
            return False
        with self._lock:
            self._thread = None
        return True

    def _run_loop(self, epoch: int) -> None:
        try:
            while not self._stop_event.is_set():
                packet = self._frame_mailbox.take(min_epoch=epoch)
                if packet is None:
                    self._stop_event.wait(self._poll_interval_s)
                    continue

                if self._stop_event.is_set():
                    break

                obs = self._detector.detect_frame(packet)
                if self._stop_event.is_set():
                    break

                self.result_mailbox.submit(obs)
                if obs.error_kind is DetectionErrorKind.DETECTOR_UNAVAILABLE:
                    self.cancelled_on_error = True
                    break
        finally:
            self._detector.close()
