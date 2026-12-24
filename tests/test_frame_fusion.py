"""Deterministic tests for AERIS Phase 5 Part 5.1: same-frame fusion."""

from __future__ import annotations

import pytest

from aeris.vision.fusion import FrameFusionBuffer, fuse_frame_results
from aeris.vision.types import (
    LANDMARKS_PER_HAND,
    UNMIRRORED_ANALYSIS,
    FrameLandmarks,
    FrameMarkers,
    FusionStatus,
    HandObservation,
    LandmarkPoint,
    MarkerCorner,
    MarkerObservation,
)


def _hand_obs() -> HandObservation:
    return HandObservation(
        landmarks=tuple(LandmarkPoint(0.2 + i * 0.01, 0.5, 0.0) for i in range(LANDMARKS_PER_HAND))
    )


def _marker_obs(marker_id: int = 7) -> MarkerObservation:
    corners = (
        MarkerCorner(100.0, 200.0),
        MarkerCorner(140.0, 200.0),
        MarkerCorner(140.0, 240.0),
        MarkerCorner(100.0, 240.0),
    )
    return MarkerObservation(
        marker_id=marker_id,
        corners=corners,
        center_x=120.0,
        center_y=220.0,
        area_px=1600.0,
        perimeter_px=160.0,
        aspect_ratio=1.0,
    )


def _hands(
    epoch: int = 1,
    seq: int = 1,
    ts: float = 10.0,
    w: int = 640,
    h: int = 480,
    non_empty: bool = True,
) -> FrameLandmarks:
    return FrameLandmarks(
        epoch=epoch,
        sequence=seq,
        timestamp_s=ts,
        timestamp_ms=int(round(ts * 1000.0)),
        width=w,
        height=h,
        hands=(_hand_obs(),) if non_empty else (),
    )


def _markers(
    epoch: int = 1,
    seq: int = 1,
    ts: float = 10.0,
    w: int = 640,
    h: int = 480,
    non_empty: bool = True,
) -> FrameMarkers:
    return FrameMarkers(
        epoch=epoch,
        sequence=seq,
        timestamp_s=ts,
        width=w,
        height=h,
        markers=(_marker_obs(7),) if non_empty else (),
    )


def test_valid_pair_matches_in_either_order() -> None:
    buf = FrameFusionBuffer(initial_epoch=1)
    assert buf.submit_hands(_hands(1, 5, 10.5)) is None
    fused = buf.submit_markers(_markers(1, 5, 10.5))
    assert fused is not None
    assert fused.status is FusionStatus.MATCHED
    assert fused.is_uncertain is False
    assert (fused.epoch, fused.sequence, fused.width, fused.height) == (1, 5, 640, 480)
    assert fused.coordinate_convention == UNMIRRORED_ANALYSIS

    # Reverse arrival order (marker first, then hand).
    assert buf.submit_markers(_markers(1, 6, 10.6)) is None
    fused2 = buf.submit_hands(_hands(1, 6, 10.6))
    assert fused2 is not None
    assert fused2.status is FusionStatus.MATCHED
    assert fused2.sequence == 6


def test_marker_n_with_hand_n_plus_1_rejected() -> None:
    direct = fuse_frame_results(_hands(1, 6, 10.6), _markers(1, 5, 10.5))
    assert direct.status is FusionStatus.INCONSISTENT_FRAME
    assert direct.is_uncertain is True
    assert direct.hand_result is None
    assert direct.marker_result is None

    buf = FrameFusionBuffer(initial_epoch=1)
    assert buf.submit_markers(_markers(1, 5, 10.5)) is None
    assert buf.submit_hands(_hands(1, 6, 10.6)) is None
    assert buf.pending_count() == 2


def test_wrong_dimensions_timestamp_and_convention_rejected() -> None:
    bad_dim = fuse_frame_results(_hands(1, 1, 1.0, 640, 480), _markers(1, 1, 1.0, 1280, 720))
    assert bad_dim.status is FusionStatus.INCONSISTENT_FRAME

    bad_ts = fuse_frame_results(_hands(1, 1, 1.0), _markers(1, 1, 1.05))
    assert bad_ts.status is FusionStatus.INCONSISTENT_FRAME

    bad_conv = fuse_frame_results(_hands(1, 1, 1.0), _markers(1, 1, 1.0), coordinate_convention="mirrored")
    assert bad_conv.status is FusionStatus.INCONSISTENT_FRAME


def test_missing_hand_or_marker_is_uncertain_and_not_inherited() -> None:
    no_hand = fuse_frame_results(_hands(1, 2, 2.0, non_empty=False), _markers(1, 2, 2.0, non_empty=True))
    assert no_hand.status is FusionStatus.MISSING_HAND
    assert no_hand.is_uncertain is True

    no_marker = fuse_frame_results(_hands(1, 2, 2.0, non_empty=True), _markers(1, 2, 2.0, non_empty=False))
    assert no_marker.status is FusionStatus.MISSING_MARKER
    assert no_marker.is_uncertain is True

    assert fuse_frame_results(None, _markers(1, 2, 2.0)).status is FusionStatus.MISSING_HAND
    assert fuse_frame_results(_hands(1, 2, 2.0), None).status is FusionStatus.MISSING_MARKER


def test_duplicate_delayed_epoch_restart_and_bounded_memory() -> None:
    buf = FrameFusionBuffer(initial_epoch=1, max_pending=4)

    # Duplicate arrival ignored.
    assert buf.submit_hands(_hands(1, 5, 5.0)) is None
    assert buf.submit_hands(_hands(1, 5, 5.0)) is None
    assert buf.counters().discarded_duplicate == 1

    # Emit frame 5; delayed callback for frame 3 must be discarded.
    fused = buf.submit_markers(_markers(1, 5, 5.0))
    assert fused is not None and fused.status is FusionStatus.MATCHED
    assert buf.submit_hands(_hands(1, 3, 3.0)) is None
    assert buf.counters().discarded_old_sequence == 1

    # Epoch restart rejects late epoch-1 callback.
    buf.reset_epoch(2)
    assert buf.submit_markers(_markers(1, 6, 6.0)) is None
    assert buf.counters().discarded_old_epoch == 1

    # Bounded pending memory: push 20 unpaired markers with max_pending=4.
    for seq in range(1, 21):
        assert buf.submit_markers(_markers(2, seq, float(seq))) is None
    assert buf.pending_count() == 4
    assert buf.counters().evicted_pending == 16
