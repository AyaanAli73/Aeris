"""Frame metadata, monotonic clock stamping, and capacity-1 latest-frame mailbox.

Pure Python module with no Qt or OpenCV dependency so frame ownership,
sequence numbering, epoch isolation, and drop-oldest delivery are cleanly
unit-testable with a deterministic fake clock.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class FramePacket:
    """Immutable metadata and owned pixel payload for a single captured frame."""

    epoch: int
    sequence: int
    timestamp_s: float
    width: int
    height: int
    bgr: object


class FrameClock:
    """Assigns monotonic timestamps, epochs, and strictly increasing sequences."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        initial_epoch: int = 0,
    ) -> None:
        self._clock = clock
        self._epoch = initial_epoch
        self._sequence = 0
        self._lock = threading.Lock()

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    @property
    def sequence(self) -> int:
        with self._lock:
            return self._sequence

    def reset(self, epoch: int | None = None) -> int:
        """Advance or set epoch and reset sequence counter to zero."""
        with self._lock:
            if epoch is None:
                self._epoch += 1
            else:
                self._epoch = epoch
            self._sequence = 0
            return self._epoch

    def stamp(self, frame: object, width: int, height: int) -> FramePacket:
        """Create an immutable FramePacket for the current epoch."""
        with self._lock:
            self._sequence += 1
            seq = self._sequence
            ep = self._epoch
            ts = float(self._clock())
        return FramePacket(
            epoch=ep,
            sequence=seq,
            timestamp_s=ts,
            width=width,
            height=height,
            bgr=frame,
        )


def validate_frame(frame: object) -> tuple[bool, int, int, str]:
    """Validate that a captured frame has non-empty BGR-like dimensions.

    Returns ``(is_valid, width, height, error_reason)``.
    """
    if frame is None:
        return False, 0, 0, "Frame is None."

    shape = getattr(frame, "shape", None)
    if shape is None or not isinstance(shape, tuple) or len(shape) != 3:
        return False, 0, 0, f"Malformed frame shape: {shape!r}."

    height, width, channels = shape
    if not all(isinstance(dim, int) for dim in (height, width, channels)):
        return False, 0, 0, f"Non-integer frame dimensions: {shape!r}."

    if height <= 0 or width <= 0:
        return False, 0, 0, f"Empty frame dimensions: {width}x{height}."

    if channels not in (3, 4):
        return False, 0, 0, f"Unsupported channel count: {channels} (expected 3 or 4)."

    size = getattr(frame, "size", None)
    if size is not None and size <= 0:
        return False, 0, 0, "Frame payload size is zero."

    return True, width, height, ""


def copy_frame_safely(frame: object) -> object:
    """Return an owned copy of the frame payload when supported."""
    copy_fn = getattr(frame, "copy", None)
    if callable(copy_fn):
        return copy_fn()
    return frame


class LatestFrameMailbox:
    """Thread-safe capacity-1 mailbox that keeps only the newest pending frame."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: FramePacket | None = None
        self._published = 0
        self._dropped = 0

    def put(self, packet: FramePacket) -> bool:
        """Store ``packet``, replacing any unconsumed frame.

        Returns True if an older pending frame was replaced (dropped).
        """
        with self._lock:
            replaced = self._latest is not None
            if replaced:
                self._dropped += 1
            self._latest = packet
            self._published += 1
            return replaced

    def take(self, min_epoch: int | None = None) -> FramePacket | None:
        """Atomically take and clear the latest frame (optionally epoch-filtered)."""
        with self._lock:
            packet = self._latest
            self._latest = None
            if packet is None:
                return None
            if min_epoch is not None and packet.epoch < min_epoch:
                return None
            return packet

    def peek(self) -> FramePacket | None:
        """Return the pending frame without removing it."""
        with self._lock:
            return self._latest

    def clear(self) -> None:
        """Discard any pending frame."""
        with self._lock:
            self._latest = None

    @property
    def published_count(self) -> int:
        with self._lock:
            return self._published

    @property
    def dropped_count(self) -> int:
        with self._lock:
            return self._dropped

    def stats(self) -> tuple[int, int]:
        """Return ``(published_count, dropped_count)``."""
        with self._lock:
            return self._published, self._dropped
