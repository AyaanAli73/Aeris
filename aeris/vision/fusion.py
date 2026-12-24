"""Same-frame fusion of hand landmarks and ArUco marker detections (Part 5.1).

Design rules:
- Pure Python / standard-library module independent of UI and pointer output.
- Pairs hand and marker observations ONLY when epoch, sequence, unmirrored
  dimensions, and timestamps agree.
- Treats missing hand or missing marker as explicitly uncertain — never
  inherits observations from a previous frame.
- Bounded pending buffer keyed by ``(epoch, sequence)``; discards old epochs,
  delayed/out-of-order frames, and duplicate arrivals.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from dataclasses import dataclass

from aeris.vision.types import (
    UNMIRRORED_ANALYSIS,
    DetectionErrorKind,
    FrameLandmarks,
    FrameMarkers,
    FusedFrame,
    FusionStatus,
)

DEFAULT_MAX_PENDING_FRAMES = 8
DEFAULT_MAX_TIMESTAMP_SKEW_S = 0.001


@dataclass(frozen=True)
class FusionCounters:
    """Diagnostic integer counts for frame fusion (stores no imagery)."""

    matched: int = 0
    uncertain: int = 0
    inconsistent: int = 0
    discarded_old_epoch: int = 0
    discarded_old_sequence: int = 0
    discarded_duplicate: int = 0
    evicted_pending: int = 0


def fuse_frame_results(
    hand_result: FrameLandmarks | None,
    marker_result: FrameMarkers | None,
    coordinate_convention: str = UNMIRRORED_ANALYSIS,
    max_timestamp_skew_s: float = DEFAULT_MAX_TIMESTAMP_SKEW_S,
) -> FusedFrame:
    """Merge hand and marker results strictly for the same source frame."""
    if coordinate_convention != UNMIRRORED_ANALYSIS:
        ref = hand_result or marker_result
        return FusedFrame(
            status=FusionStatus.INCONSISTENT_FRAME,
            epoch=ref.epoch if ref is not None else -1,
            sequence=ref.sequence if ref is not None else -1,
            timestamp_s=ref.timestamp_s if ref is not None else 0.0,
            width=ref.width if ref is not None else 0,
            height=ref.height if ref is not None else 0,
            hand_result=None,
            marker_result=None,
            coordinate_convention=coordinate_convention,
            reason=f"Unsupported coordinate convention: {coordinate_convention!r}.",
        )

    if hand_result is None and marker_result is None:
        return FusedFrame(
            status=FusionStatus.INCONSISTENT_FRAME,
            epoch=-1,
            sequence=-1,
            timestamp_s=0.0,
            width=0,
            height=0,
            hand_result=None,
            marker_result=None,
            coordinate_convention=UNMIRRORED_ANALYSIS,
            reason="Both hand and marker results are missing.",
        )

    if hand_result is None:
        assert marker_result is not None
        return FusedFrame(
            status=FusionStatus.MISSING_HAND,
            epoch=marker_result.epoch,
            sequence=marker_result.sequence,
            timestamp_s=marker_result.timestamp_s,
            width=marker_result.width,
            height=marker_result.height,
            hand_result=None,
            marker_result=marker_result,
            coordinate_convention=UNMIRRORED_ANALYSIS,
            reason="Hand landmark result missing for this frame.",
        )

    if marker_result is None:
        return FusedFrame(
            status=FusionStatus.MISSING_MARKER,
            epoch=hand_result.epoch,
            sequence=hand_result.sequence,
            timestamp_s=hand_result.timestamp_s,
            width=hand_result.width,
            height=hand_result.height,
            hand_result=hand_result,
            marker_result=None,
            coordinate_convention=UNMIRRORED_ANALYSIS,
            reason="ArUco marker result missing for this frame.",
        )

    # Validate exact frame identity and dimensions.
    if hand_result.epoch != marker_result.epoch:
        return FusedFrame(
            status=FusionStatus.INCONSISTENT_FRAME,
            epoch=hand_result.epoch,
            sequence=hand_result.sequence,
            timestamp_s=hand_result.timestamp_s,
            width=hand_result.width,
            height=hand_result.height,
            hand_result=None,
            marker_result=None,
            coordinate_convention=UNMIRRORED_ANALYSIS,
            reason=f"Epoch mismatch: hand={hand_result.epoch}, marker={marker_result.epoch}.",
        )

    if hand_result.sequence != marker_result.sequence:
        return FusedFrame(
            status=FusionStatus.INCONSISTENT_FRAME,
            epoch=hand_result.epoch,
            sequence=hand_result.sequence,
            timestamp_s=hand_result.timestamp_s,
            width=hand_result.width,
            height=hand_result.height,
            hand_result=None,
            marker_result=None,
            coordinate_convention=UNMIRRORED_ANALYSIS,
            reason=f"Sequence mismatch: hand={hand_result.sequence}, marker={marker_result.sequence}.",
        )

    if (
        hand_result.width <= 0
        or hand_result.height <= 0
        or hand_result.width != marker_result.width
        or hand_result.height != marker_result.height
    ):
        return FusedFrame(
            status=FusionStatus.INCONSISTENT_FRAME,
            epoch=hand_result.epoch,
            sequence=hand_result.sequence,
            timestamp_s=hand_result.timestamp_s,
            width=hand_result.width,
            height=hand_result.height,
            hand_result=None,
            marker_result=None,
            coordinate_convention=UNMIRRORED_ANALYSIS,
            reason=(
                f"Dimension mismatch: hand={hand_result.width}x{hand_result.height}, "
                f"marker={marker_result.width}x{marker_result.height}."
            ),
        )

    if (
        not math.isfinite(hand_result.timestamp_s)
        or not math.isfinite(marker_result.timestamp_s)
        or abs(hand_result.timestamp_s - marker_result.timestamp_s) > max_timestamp_skew_s
    ):
        return FusedFrame(
            status=FusionStatus.INCONSISTENT_FRAME,
            epoch=hand_result.epoch,
            sequence=hand_result.sequence,
            timestamp_s=hand_result.timestamp_s,
            width=hand_result.width,
            height=hand_result.height,
            hand_result=None,
            marker_result=None,
            coordinate_convention=UNMIRRORED_ANALYSIS,
            reason=(
                f"Timestamp mismatch: hand={hand_result.timestamp_s}, "
                f"marker={marker_result.timestamp_s}."
            ),
        )

    # Frame identity matches; check whether either detection is empty/errored.
    if hand_result.error_kind is not DetectionErrorKind.NONE:
        return FusedFrame(
            status=FusionStatus.MISSING_HAND,
            epoch=hand_result.epoch,
            sequence=hand_result.sequence,
            timestamp_s=hand_result.timestamp_s,
            width=hand_result.width,
            height=hand_result.height,
            hand_result=hand_result,
            marker_result=marker_result,
            coordinate_convention=UNMIRRORED_ANALYSIS,
            reason=f"Hand detection error: {hand_result.error_kind.value}.",
        )

    if len(hand_result.hands) == 0:
        return FusedFrame(
            status=FusionStatus.MISSING_HAND,
            epoch=hand_result.epoch,
            sequence=hand_result.sequence,
            timestamp_s=hand_result.timestamp_s,
            width=hand_result.width,
            height=hand_result.height,
            hand_result=hand_result,
            marker_result=marker_result,
            coordinate_convention=UNMIRRORED_ANALYSIS,
            reason="No hands detected in this frame.",
        )

    if len(marker_result.markers) == 0:
        return FusedFrame(
            status=FusionStatus.MISSING_MARKER,
            epoch=marker_result.epoch,
            sequence=marker_result.sequence,
            timestamp_s=marker_result.timestamp_s,
            width=marker_result.width,
            height=marker_result.height,
            hand_result=hand_result,
            marker_result=marker_result,
            coordinate_convention=UNMIRRORED_ANALYSIS,
            reason="No allowed ArUco markers detected in this frame.",
        )

    return FusedFrame(
        status=FusionStatus.MATCHED,
        epoch=hand_result.epoch,
        sequence=hand_result.sequence,
        timestamp_s=hand_result.timestamp_s,
        width=hand_result.width,
        height=hand_result.height,
        hand_result=hand_result,
        marker_result=marker_result,
        coordinate_convention=UNMIRRORED_ANALYSIS,
        reason="ok",
    )


class _PendingSlot:
    __slots__ = ("hand", "marker")

    def __init__(self) -> None:
        self.hand: FrameLandmarks | None = None
        self.marker: FrameMarkers | None = None


class FrameFusionBuffer:
    """Bounded thread-safe buffer pairing hand and marker results by (epoch, sequence)."""

    def __init__(
        self,
        initial_epoch: int = 0,
        max_pending: int = DEFAULT_MAX_PENDING_FRAMES,
        max_timestamp_skew_s: float = DEFAULT_MAX_TIMESTAMP_SKEW_S,
    ) -> None:
        if max_pending <= 0:
            raise ValueError("max_pending must be positive.")
        self._lock = threading.Lock()
        self._active_epoch: int = initial_epoch
        self._max_pending = int(max_pending)
        self._max_timestamp_skew_s = float(max_timestamp_skew_s)

        self._last_emitted_seq: int | None = None
        self._pending: OrderedDict[tuple[int, int], _PendingSlot] = OrderedDict()

        self._matched = 0
        self._uncertain = 0
        self._inconsistent = 0
        self._discarded_old_epoch = 0
        self._discarded_old_sequence = 0
        self._discarded_duplicate = 0
        self._evicted_pending = 0

    def reset_epoch(self, new_epoch: int) -> None:
        """Reset session epoch and clear all pending partial frames immediately."""
        with self._lock:
            self._active_epoch = new_epoch
            self._last_emitted_seq = None
            self._pending.clear()

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def counters(self) -> FusionCounters:
        with self._lock:
            return FusionCounters(
                matched=self._matched,
                uncertain=self._uncertain,
                inconsistent=self._inconsistent,
                discarded_old_epoch=self._discarded_old_epoch,
                discarded_old_sequence=self._discarded_old_sequence,
                discarded_duplicate=self._discarded_duplicate,
                evicted_pending=self._evicted_pending,
            )

    def _evict_if_full(self) -> None:
        while len(self._pending) > self._max_pending:
            self._pending.popitem(last=False)
            self._evicted_pending += 1

    def _discard_older_pending(self, emitted_seq: int) -> None:
        stale_keys = [key for key in self._pending if key[1] <= emitted_seq]
        for key in stale_keys:
            self._pending.pop(key, None)

    def _record_result(self, fused: FusedFrame) -> FusedFrame:
        if fused.status is FusionStatus.MATCHED:
            self._matched += 1
        elif fused.status is FusionStatus.INCONSISTENT_FRAME:
            self._inconsistent += 1
        else:
            self._uncertain += 1
        return fused

    def submit_hands(self, hand_result: FrameLandmarks) -> FusedFrame | None:
        """Submit a hand result; returns FusedFrame once matching marker arrives."""
        with self._lock:
            if hand_result.epoch != self._active_epoch:
                self._discarded_old_epoch += 1
                return None
            if self._last_emitted_seq is not None and hand_result.sequence <= self._last_emitted_seq:
                self._discarded_old_sequence += 1
                return None

            key = (hand_result.epoch, hand_result.sequence)
            slot = self._pending.get(key)
            if slot is None:
                slot = _PendingSlot()
                self._pending[key] = slot
                self._evict_if_full()
            elif slot.hand is not None:
                self._discarded_duplicate += 1
                return None

            slot.hand = hand_result
            if slot.marker is None:
                return None

            self._pending.pop(key, None)
            fused = fuse_frame_results(
                slot.hand,
                slot.marker,
                max_timestamp_skew_s=self._max_timestamp_skew_s,
            )
            self._last_emitted_seq = hand_result.sequence
            self._discard_older_pending(hand_result.sequence)
            return self._record_result(fused)

    def submit_markers(self, marker_result: FrameMarkers) -> FusedFrame | None:
        """Submit a marker result; returns FusedFrame once matching hand arrives."""
        with self._lock:
            if marker_result.epoch != self._active_epoch:
                self._discarded_old_epoch += 1
                return None
            if self._last_emitted_seq is not None and marker_result.sequence <= self._last_emitted_seq:
                self._discarded_old_sequence += 1
                return None

            key = (marker_result.epoch, marker_result.sequence)
            slot = self._pending.get(key)
            if slot is None:
                slot = _PendingSlot()
                self._pending[key] = slot
                self._evict_if_full()
            elif slot.marker is not None:
                self._discarded_duplicate += 1
                return None

            slot.marker = marker_result
            if slot.hand is None:
                return None

            self._pending.pop(key, None)
            fused = fuse_frame_results(
                slot.hand,
                slot.marker,
                max_timestamp_skew_s=self._max_timestamp_skew_s,
            )
            self._last_emitted_seq = marker_result.sequence
            self._discard_older_pending(marker_result.sequence)
            return self._record_result(fused)
