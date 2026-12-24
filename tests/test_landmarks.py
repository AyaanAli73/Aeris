"""Deterministic tests for AERIS Phase 3 Part 3.2 hand landmark detector.

Uses fake detector results (0, 1, 2 hands, repeated timestamps, malformed
landmarks, inference errors, session boundary recreate, and bounded mailbox).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from aeris.capture.frame_clock import FramePacket
from aeris.vision.landmarks import (
    HandLandmarkDetector,
    LatestObservationMailbox,
    bgr_to_rgb_contiguous,
    parse_hand_landmarks,
    to_strictly_increasing_ms,
)
from aeris.vision.types import (
    LANDMARKS_PER_HAND,
    DetectionErrorKind,
    HandDetectorConfig,
)


def _fake_hand(offset: float = 0.0) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(x=offset + i * 0.01, y=0.5, z=-0.01 * i)
        for i in range(LANDMARKS_PER_HAND)
    ]


def _fake_handedness(label: str, score: float = 0.95) -> list[SimpleNamespace]:
    return [SimpleNamespace(category_name=label, score=score)]


def _make_packet(epoch: int, sequence: int, timestamp_s: float) -> FramePacket:
    bgr = np.zeros((16, 24, 3), dtype=np.uint8)
    bgr[:, :, 2] = 255  # Pure red in BGR.
    return FramePacket(
        epoch=epoch,
        sequence=sequence,
        timestamp_s=timestamp_s,
        width=24,
        height=16,
        bgr=bgr,
    )


class _FakeVideoDetector:
    def __init__(self, results: list[object]) -> None:
        self._results = list(results)
        self.timestamps_ms: list[int] = []
        self.closed = False

    def detect_for_video(self, image: object, timestamp_ms: int) -> object:
        del image
        self.timestamps_ms.append(timestamp_ms)
        if not self._results:
            return SimpleNamespace(hand_landmarks=[], handedness=[])
        item = self._results.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self) -> None:
        self.closed = True


def test_bgr_to_rgb_contiguous_preserves_source() -> None:
    bgr = np.zeros((4, 6, 3), dtype=np.uint8)
    bgr[0, 0] = (10, 20, 200)  # B=10, G=20, R=200
    snap = bgr.copy()

    rgb = bgr_to_rgb_contiguous(bgr)
    assert rgb.flags["C_CONTIGUOUS"]
    assert tuple(int(v) for v in rgb[0, 0]) == (200, 20, 10)
    assert np.array_equal(bgr, snap)


def test_strictly_increasing_timestamps() -> None:
    t1 = to_strictly_increasing_ms(1.0, None)
    t2 = to_strictly_increasing_ms(1.0, t1)
    t3 = to_strictly_increasing_ms(0.95, t2)
    assert t1 == 1000
    assert t2 == 1001
    assert t3 == 1002


def test_zero_one_and_two_hands_preserve_frame_ids() -> None:
    zero = SimpleNamespace(hand_landmarks=[], handedness=[])
    one = SimpleNamespace(
        hand_landmarks=[_fake_hand(0.1)],
        handedness=[_fake_handedness("Right", 0.98)],
    )
    two = SimpleNamespace(
        hand_landmarks=[_fake_hand(0.1), _fake_hand(0.5)],
        handedness=[_fake_handedness("Right", 0.97), _fake_handedness("Left", 0.91)],
    )
    fake_det = _FakeVideoDetector([zero, one, two])
    detector = HandLandmarkDetector(
        config=HandDetectorConfig(num_hands=2),
        detector_factory=lambda _p, _c: fake_det,
        image_builder=lambda rgb: rgb,
    )

    obs0 = detector.detect_frame(_make_packet(epoch=1, sequence=1, timestamp_s=1.0))
    obs1 = detector.detect_frame(_make_packet(epoch=1, sequence=2, timestamp_s=1.0))  # repeated ts
    obs2 = detector.detect_frame(_make_packet(epoch=1, sequence=3, timestamp_s=1.05))

    assert obs0.error_kind is DetectionErrorKind.NONE
    assert len(obs0.hands) == 0
    assert (obs0.epoch, obs0.sequence, obs0.width, obs0.height) == (1, 1, 24, 16)

    assert len(obs1.hands) == 1
    assert len(obs1.hands[0].landmarks) == LANDMARKS_PER_HAND
    assert obs1.hands[0].handedness == "Right"
    assert (obs1.epoch, obs1.sequence) == (1, 2)

    assert len(obs2.hands) == 2
    assert obs2.hands[0].handedness == "Right"
    assert obs2.hands[1].handedness == "Left"
    assert (obs2.epoch, obs2.sequence) == (1, 3)

    # Detector received strictly increasing millisecond timestamps.
    assert fake_det.timestamps_ms == [1000, 1001, 1050]
    detector.close()
    assert fake_det.closed is True


def test_malformed_landmarks_rejected_without_inventing_points() -> None:
    short_hand = SimpleNamespace(hand_landmarks=[_fake_hand()[:19]])
    hands, err, _msg = parse_hand_landmarks(short_hand)
    assert hands == ()
    assert err is DetectionErrorKind.MALFORMED_RESULT

    nan_hand = _fake_hand()
    nan_hand[3] = SimpleNamespace(x=float("nan"), y=0.5, z=0.0)
    hands2, err2, _msg2 = parse_hand_landmarks(SimpleNamespace(hand_landmarks=[nan_hand]))
    assert hands2 == ()
    assert err2 is DetectionErrorKind.MALFORMED_RESULT


def test_inference_error_preserves_frame_ids() -> None:
    fake_det = _FakeVideoDetector([RuntimeError("simulated inference error")])
    detector = HandLandmarkDetector(
        detector_factory=lambda _p, _c: fake_det,
        image_builder=lambda rgb: rgb,
    )
    obs = detector.detect_frame(_make_packet(epoch=3, sequence=42, timestamp_s=2.5))
    assert obs.error_kind is DetectionErrorKind.INFERENCE_ERROR
    assert obs.hands == ()
    assert obs.epoch == 3
    assert obs.sequence == 42
    detector.close()


def test_session_boundary_closes_and_recreates_detector() -> None:
    created: list[_FakeVideoDetector] = []

    def _factory(_p: Path, _c: HandDetectorConfig) -> _FakeVideoDetector:
        det = _FakeVideoDetector([])
        created.append(det)
        return det

    detector = HandLandmarkDetector(detector_factory=_factory, image_builder=lambda rgb: rgb)
    detector.detect_frame(_make_packet(epoch=1, sequence=1, timestamp_s=5.0))
    assert len(created) == 1
    assert created[0].closed is False

    # Epoch bump must close old detector and create a fresh instance with reset timestamps.
    obs = detector.detect_frame(_make_packet(epoch=2, sequence=1, timestamp_s=1.0))
    assert len(created) == 2
    assert created[0].closed is True
    assert created[1].closed is False
    assert obs.timestamp_ms == 1000
    assert detector.recreate_count == 2
    detector.close()
    assert created[1].closed is True


def test_latest_observation_mailbox_stays_bounded() -> None:
    fake_det = _FakeVideoDetector([])
    detector = HandLandmarkDetector(
        detector_factory=lambda _p, _c: fake_det,
        image_builder=lambda rgb: rgb,
    )
    mailbox = LatestObservationMailbox()

    for seq in range(1, 11):
        obs = detector.detect_frame(_make_packet(epoch=1, sequence=seq, timestamp_s=seq * 0.03))
        mailbox.put(obs)

    published, dropped = mailbox.stats()
    assert published == 10
    assert dropped == 9
    latest = mailbox.take(min_epoch=1)
    assert latest is not None
    assert latest.sequence == 10
    assert mailbox.take() is None
    detector.close()
