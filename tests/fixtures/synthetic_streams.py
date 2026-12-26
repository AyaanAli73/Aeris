"""Reusable fake clock, synthetic frame stream & recording adapter (Part 15.1).

Zero Qt, OpenCV, camera, microphone, or network dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from aeris.vision.types import (
    HandObservation,
    LandmarkPoint,
    MarkerCorner,
    MarkerObservation,
)


class FakeMonotonicClock:
    """Deterministic monotonic clock replacing ``time.monotonic`` and sleeps."""

    def __init__(self, start_s: float = 100.0) -> None:
        self._now_s = float(start_s)

    def now_s(self) -> float:
        return self._now_s

    def now_ms(self) -> int:
        return int(round(self._now_s * 1000.0))

    def advance(self, delta_s: float) -> float:
        if delta_s < 0.0:
            raise ValueError("Monotonic clock cannot move backwards.")
        self._now_s += float(delta_s)
        return self._now_s


@dataclass(frozen=True)
class SyntheticFrameSample:
    """One deterministic unmirrored frame tuple for pipeline replay."""

    epoch: int
    sequence: int
    timestamp_s: float
    width: int
    height: int
    hands: tuple[HandObservation, ...]
    markers: tuple[MarkerObservation, ...]


def make_hand_at(wx: float, wy: float, *, pinch_gap: float = 0.08) -> HandObservation:
    """Create a valid 21-landmark hand anchored at normalized wrist ``(wx, wy)``."""
    pts: list[LandmarkPoint] = []
    for i in range(21):
        if i == 0:
            pts.append(LandmarkPoint(wx, wy, 0.0))
        elif i == 4:
            pts.append(LandmarkPoint(wx - pinch_gap * 0.5, wy - 0.16, 0.0))
        elif i == 5:
            pts.append(LandmarkPoint(wx - 0.04, wy - 0.08, 0.0))
        elif i == 8:
            pts.append(LandmarkPoint(wx + pinch_gap * 0.5, wy - 0.16, 0.0))
        elif i == 17:
            pts.append(LandmarkPoint(wx + 0.04, wy - 0.08, 0.0))
        else:
            pts.append(
                LandmarkPoint(wx + (i % 5 - 2) * 0.014, wy - 0.04 - (i // 5) * 0.02, 0.0)
            )
    return HandObservation(landmarks=tuple(pts))


def make_marker(marker_id: int, cx_px: float, cy_px: float, half_px: float = 12.0) -> MarkerObservation:
    """Create a valid square ArUco marker observation in source pixel coordinates."""
    corners = (
        MarkerCorner(cx_px - half_px, cy_px - half_px),
        MarkerCorner(cx_px + half_px, cy_px - half_px),
        MarkerCorner(cx_px + half_px, cy_px + half_px),
        MarkerCorner(cx_px - half_px, cy_px + half_px),
    )
    side = half_px * 2.0
    return MarkerObservation(
        marker_id=marker_id,
        corners=corners,
        center_x=cx_px,
        center_y=cy_px,
        area_px=side * side,
        perimeter_px=side * 4.0,
        aspect_ratio=1.0,
    )


@dataclass
class RecordingActionAdapter:
    """Records exact dispatched event sequences and ownership transitions."""

    events: list[tuple[str, int, int, str]] = field(default_factory=list)
    owned_buttons: set[str] = field(default_factory=set)
    release_all_calls: int = 0

    def record(self, action: str, epoch: int, sequence: int, target: str) -> None:
        self.events.append((action, epoch, sequence, target))
        if action == "down":
            self.owned_buttons.add(target)
        elif action == "up":
            self.owned_buttons.discard(target)

    def release_all(self) -> int:
        self.release_all_calls += 1
        released = len(self.owned_buttons)
        self.owned_buttons.clear()
        return released


class SyntheticDetectorStream:
    """Deterministic frame generator producing replayable edge-case streams."""

    def __init__(self, clock: FakeMonotonicClock, *, width: int = 1000, height: int = 1000) -> None:
        self.clock = clock
        self.width = width
        self.height = height
        self._epoch = 1
        self._seq = 0

    def next_frame(
        self,
        hands: tuple[HandObservation, ...],
        markers: tuple[MarkerObservation, ...],
        *,
        dt_s: float = 0.05,
        epoch: int | None = None,
        sequence: int | None = None,
    ) -> SyntheticFrameSample:
        self.clock.advance(dt_s)
        ep = self._epoch if epoch is None else epoch
        if sequence is None:
            self._seq += 1
            seq = self._seq
        else:
            seq = sequence
        return SyntheticFrameSample(
            epoch=ep,
            sequence=seq,
            timestamp_s=self.clock.now_s(),
            width=self.width,
            height=self.height,
            hands=hands,
            markers=markers,
        )
