"""Deterministic freshness tests for AERIS Phase 3 Part 3.5."""

from __future__ import annotations

import os
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from aeris.capture.frame_clock import FramePacket, LatestFrameMailbox
from aeris.vision.types import (
    LANDMARKS_PER_HAND,
    DetectionErrorKind,
    FrameLandmarks,
    HandObservation,
    LandmarkPoint,
)
from aeris.vision.worker import (
    FreshnessDecision,
    TrackingDisplayState,
    VisionResultMailbox,
    VisionWorker,
)


class _ControllableClock:
    def __init__(self, now: float = 10.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _hand() -> HandObservation:
    return HandObservation(
        landmarks=tuple(LandmarkPoint(x=0.3 + i * 0.01, y=0.5, z=0.0) for i in range(LANDMARKS_PER_HAND))
    )


def _obs(
    epoch: int,
    sequence: int,
    timestamp_s: float,
    hands: tuple[HandObservation, ...],
    error_kind: DetectionErrorKind = DetectionErrorKind.NONE,
) -> FrameLandmarks:
    return FrameLandmarks(
        epoch=epoch,
        sequence=sequence,
        timestamp_s=timestamp_s,
        timestamp_ms=int(round(timestamp_s * 1000.0)),
        width=640,
        height=480,
        hands=hands,
        error_kind=error_kind,
    )


def test_out_of_order_and_empty_results() -> None:
    clock = _ControllableClock(10.0)
    mb = VisionResultMailbox(clock=clock, stale_timeout_s=0.5, initial_epoch=1)

    assert mb.submit(_obs(1, 5, 10.0, (_hand(),))) is FreshnessDecision.ACCEPTED
    # Late frames from same epoch must be discarded.
    assert mb.submit(_obs(1, 3, 9.9, (_hand(),))) is FreshnessDecision.DISCARDED_OUT_OF_ORDER
    assert mb.submit(_obs(1, 4, 9.95, (_hand(),))) is FreshnessDecision.DISCARDED_OUT_OF_ORDER

    current, state = mb.take_current()
    assert current is not None and current.sequence == 5
    assert state is TrackingDisplayState.TRACKING

    # Empty result clears previous hand immediately.
    assert mb.submit(_obs(1, 6, 10.05, ())) is FreshnessDecision.ACCEPTED
    empty_obs, empty_state = mb.take_current()
    assert empty_obs is not None and empty_obs.sequence == 6 and empty_obs.hands == ()
    assert empty_state is TrackingDisplayState.SEARCHING

    c = mb.counters()
    assert c.accepted == 2
    assert c.empty_results == 1
    assert c.discarded_out_of_order == 2


def test_old_epoch_discarded_after_stop_restart() -> None:
    clock = _ControllableClock(20.0)
    mb = VisionResultMailbox(clock=clock, stale_timeout_s=0.5, initial_epoch=1)
    assert mb.submit(_obs(1, 5, 20.0, (_hand(),))) is FreshnessDecision.ACCEPTED

    # Stop invalidates and clears current result immediately.
    mb.invalidate()
    obs_after_stop, state_after_stop = mb.take_current()
    assert obs_after_stop is None
    assert state_after_stop is TrackingDisplayState.UNAVAILABLE

    # Restart on epoch 2; late epoch-1 result with huge sequence is rejected.
    mb.reset_epoch(2)
    assert mb.submit(_obs(1, 999, 20.0, (_hand(),))) is FreshnessDecision.DISCARDED_OLD_EPOCH
    obs2, state2 = mb.take_current()
    assert obs2 is None
    assert state2 is TrackingDisplayState.SEARCHING
    assert mb.counters().discarded_old_epoch == 1


def test_stale_result_timeout_returns_unavailable() -> None:
    clock = _ControllableClock(10.0)
    mb = VisionResultMailbox(clock=clock, stale_timeout_s=0.5, initial_epoch=1)
    mb.submit(_obs(1, 1, 10.0, (_hand(),)))

    clock.now = 10.4
    obs_fresh, state_fresh = mb.take_current()
    assert obs_fresh is not None
    assert state_fresh is TrackingDisplayState.TRACKING

    clock.now = 10.6  # > 0.5s stale timeout
    obs_stale, state_stale = mb.take_current()
    assert obs_stale is None
    assert state_stale is TrackingDisplayState.UNAVAILABLE
    assert mb.counters().stale_timeouts == 1


def test_worker_cancels_on_model_unavailable_and_handles_stall() -> None:
    class _UnavailableDetector:
        def detect_frame(self, packet: FramePacket) -> FrameLandmarks:
            return _obs(
                packet.epoch,
                packet.sequence,
                packet.timestamp_s,
                (),
                error_kind=DetectionErrorKind.DETECTOR_UNAVAILABLE,
            )

        def close(self) -> None:
            pass

    frame_mb = LatestFrameMailbox()
    frame_mb.put(FramePacket(epoch=1, sequence=1, timestamp_s=1.0, width=6, height=4, bgr=np.zeros((4, 6, 3), dtype=np.uint8)))
    worker = VisionWorker(frame_mb, _UnavailableDetector())  # type: ignore[arg-type]
    assert worker.start(epoch=1) is True
    assert worker.stop(timeout_s=1.0) is True
    assert worker.is_running() is False

    # Stalled worker test: bounded stop returns False without killing thread.
    started = threading.Event()
    gate = threading.Event()

    class _StalledDetector:
        def detect_frame(self, packet: FramePacket) -> FrameLandmarks:
            started.set()
            gate.wait(timeout=2.0)
            return _obs(packet.epoch, packet.sequence, packet.timestamp_s, (_hand(),))

        def close(self) -> None:
            pass

    frame_mb2 = LatestFrameMailbox()
    frame_mb2.put(FramePacket(epoch=2, sequence=1, timestamp_s=1.0, width=6, height=4, bgr=np.zeros((4, 6, 3), dtype=np.uint8)))
    stalled_worker = VisionWorker(frame_mb2, _StalledDetector())  # type: ignore[arg-type]
    assert stalled_worker.start(epoch=2) is True
    assert started.wait(timeout=1.0)
    assert stalled_worker.stop(timeout_s=0.05) is False
    assert stalled_worker.is_running() is True

    # Release stalled inference and verify clean exit.
    gate.set()
    assert stalled_worker.stop(timeout_s=1.0) is True
    assert stalled_worker.is_running() is False


def test_preview_clears_old_skeleton_on_empty_or_stale() -> None:
    from aeris.ui.preview import PreviewWidget

    app = QApplication.instance() or QApplication([])
    widget = PreviewWidget(mirror=False, show_skeleton=True)
    widget.resize(400, 300)
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    widget.set_frame_with_landmarks(frame, epoch=1, sequence=1, observations=_obs(1, 1, 1.0, (_hand(),)))
    widget.show()
    widget.repaint()
    QApplication.processEvents()
    assert len(widget.last_rendered_labels()) == 1

    # Clear overlay on empty/stale result -> zero old dots remain.
    widget.clear_overlay(TrackingDisplayState.SEARCHING.value)
    widget.repaint()
    assert widget.last_rendered_labels() == ()
    assert widget.tracking_status == "Searching"
    widget.close()
    del app
