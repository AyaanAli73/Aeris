"""Deterministic tests for AERIS Phase 8 Part 8.1: pointing & pinch recognition."""

from __future__ import annotations

import math
import sys

import pytest

from aeris.control.calibration import PinchThresholds
from aeris.control.filters import (
    DeadZoneFilter,
    ExponentialFilter,
    PinchHysteresis,
    PointerFilter,
)
from aeris.control.gestures import (
    GesturePose,
    PointPinchRecognizer,
    ProposalKind,
    classify_pointing_pose,
)
from aeris.vision.types import HandObservation, LandmarkPoint

FRAME_W = 1000.0
FRAME_H = 1000.0


def _make_hand(
    *,
    index_tip: tuple[float, float] = (0.40, 0.20),
    pinch_ratio: float = 0.50,
    middle_extended: bool = False,
    ring_extended: bool = False,
    pinky_extended: bool = False,
    nan_index: bool = False,
) -> HandObservation:
    """Build a synthetic 21-landmark hand with palm width = 0.20 (200 px)."""
    pts: list[LandmarkPoint] = [LandmarkPoint(0.50, 0.80, 0.0) for _ in range(21)]

    # Wrist (0)
    pts[0] = LandmarkPoint(0.50, 0.80, 0.0)
    # Palm base MCPs: index(5) at (0.40, 0.50), pinky(17) at (0.60, 0.50) => palm width = 0.20
    pts[5] = LandmarkPoint(0.40, 0.50, 0.0)
    pts[9] = LandmarkPoint(0.47, 0.49, 0.0)
    pts[13] = LandmarkPoint(0.54, 0.50, 0.0)
    pts[17] = LandmarkPoint(0.60, 0.52, 0.0)

    # Index finger extended (PIP closer to wrist than TIP).
    ix, iy = index_tip
    pts[6] = LandmarkPoint(ix, iy + 0.16, 0.0)
    pts[7] = LandmarkPoint(ix, iy + 0.08, 0.0)
    pts[8] = LandmarkPoint(math.nan if nan_index else ix, iy, 0.0)

    # Thumb positioned horizontally from index tip to realize exact pinch_ratio * palm_width.
    palm_w = math.hypot(pts[5].x - pts[17].x, pts[5].y - pts[17].y)
    thumb_dx = pinch_ratio * palm_w
    pts[1] = LandmarkPoint(0.42, 0.72, 0.0)
    pts[2] = LandmarkPoint(0.36, 0.62, 0.0)
    pts[3] = LandmarkPoint(ix - thumb_dx * 0.5, iy + 0.10, 0.0)
    pts[4] = LandmarkPoint(ix - thumb_dx, iy, 0.0)

    def _set_finger(mcp: int, pip: int, dip: int, tip: int, extended: bool) -> None:
        base = pts[mcp]
        if extended:
            pts[pip] = LandmarkPoint(base.x, base.y - 0.14, 0.0)
            pts[dip] = LandmarkPoint(base.x, base.y - 0.22, 0.0)
            pts[tip] = LandmarkPoint(base.x, base.y - 0.30, 0.0)
        else:
            # Curled: tip closer to wrist (0.50, 0.80) than PIP.
            pts[pip] = LandmarkPoint(base.x, base.y - 0.10, 0.0)
            pts[dip] = LandmarkPoint(base.x, base.y - 0.02, 0.0)
            pts[tip] = LandmarkPoint(base.x, base.y + 0.04, 0.0)

    _set_finger(9, 10, 11, 12, middle_extended)
    _set_finger(13, 14, 15, 16, ring_extended)
    _set_finger(17, 18, 19, 20, pinky_extended)

    return HandObservation(landmarks=tuple(pts))


def test_filters_smoothing_dead_zone_and_hysteresis() -> None:
    ema = ExponentialFilter(alpha=0.35)
    assert ema.update(10.0, 20.0) == (10.0, 20.0)
    x1, y1 = ema.update(20.0, 30.0)  # type: ignore[misc]
    assert x1 == pytest.approx(0.65 * 10.0 + 0.35 * 20.0)
    assert y1 == pytest.approx(0.65 * 20.0 + 0.35 * 30.0)
    ema.reset()
    assert ema.value is None

    dz = DeadZoneFilter(radius=0.05)
    assert dz.update(0.50, 0.50) == (0.50, 0.50)
    assert dz.update(0.52, 0.51) == (0.50, 0.50)  # inside dead zone
    assert dz.update(0.60, 0.50) == (0.60, 0.50)  # outside dead zone

    pf = PointerFilter(alpha=0.35, dead_zone_radius=0.0)
    assert pf.update(0.2, 0.3) == (0.2, 0.3)
    pf.reset()
    assert pf.value is None

    hy = PinchHysteresis(close_threshold=0.22, release_threshold=0.35)
    assert hy.update(0.40) == (False, "hold_open")
    assert hy.update(0.28) == (False, "hold_open")  # in band stays open
    assert hy.update(0.21) == (True, "enter")
    assert hy.update(0.30) == (True, "hold_pinched")  # in band stays pinched
    assert hy.update(0.34) == (True, "hold_pinched")
    assert hy.update(0.36) == (False, "exit")

    with pytest.raises(ValueError):
        PinchHysteresis(0.35, 0.22)


def test_deliberate_point_pinch_and_boundary_hovering_no_repeated_clicks() -> None:
    rec = PointPinchRecognizer(
        close_threshold=0.22,
        release_threshold=0.35,
        stable_point_frames=2,
        pointer_filter=PointerFilter(alpha=1.0),
    )

    # First pointing frame builds streak (no move yet until stable_point_frames=2).
    r1 = rec.update(_make_hand(index_tip=(0.40, 0.20), pinch_ratio=0.50), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=1, timestamp_s=1.0)
    assert r1.proposals == ()

    # Second stable pointing frame emits POINTER_MOVE.
    r2 = rec.update(_make_hand(index_tip=(0.42, 0.25), pinch_ratio=0.50), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=2, timestamp_s=1.033)
    assert [p.kind for p in r2.proposals] == [ProposalKind.POINTER_MOVE]
    assert r2.observation.pose is GesturePose.POINTING
    aimed = (r2.proposals[0].target_x, r2.proposals[0].target_y)

    # Half-open hovering while open produces ZERO pinch entries.
    seq = 3
    for ratio in (0.34, 0.28, 0.24, 0.30, 0.23, 0.33):
        step = rec.update(_make_hand(index_tip=(0.42, 0.25), pinch_ratio=ratio), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=seq, timestamp_s=1.0 + seq * 0.03)
        assert all(p.kind is not ProposalKind.PINCH_START for p in step.proposals)
        seq += 1

    # Close pinch -> exactly ONE PINCH_START, latching the aimed target.
    enter = rec.update(_make_hand(index_tip=(0.42, 0.25), pinch_ratio=0.18), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=seq, timestamp_s=2.0)
    seq += 1
    assert [p.kind for p in enter.proposals] == [ProposalKind.PINCH_START]
    assert (enter.proposals[0].target_x, enter.proposals[0].target_y) == aimed
    assert enter.observation.target_locked is True

    # Boundary hover while pinched + slight hand drift keeps target locked and tracks movement.
    entries = 1
    exits = 0
    for ratio, drift_x in ((0.25, 0.45), (0.30, 0.46), (0.34, 0.47), (0.23, 0.48), (0.28, 0.49), (0.33, 0.50)):
        step = rec.update(_make_hand(index_tip=(drift_x, 0.25), pinch_ratio=ratio), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=seq, timestamp_s=2.0 + seq * 0.03)
        seq += 1
        assert [p.kind for p in step.proposals] == [ProposalKind.PINCH_HOLD]
        assert (step.proposals[0].target_x, step.proposals[0].target_y) == aimed
        assert step.observation.movement_from_origin > 0.0
        entries += sum(1 for p in step.proposals if p.kind is ProposalKind.PINCH_START)
        exits += sum(1 for p in step.proposals if p.kind is ProposalKind.PINCH_END)

    # Open past release_threshold -> exactly ONE PINCH_END on the locked target.
    rel = rec.update(_make_hand(index_tip=(0.50, 0.25), pinch_ratio=0.40), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=seq, timestamp_s=3.0)
    assert [p.kind for p in rel.proposals] == [ProposalKind.PINCH_END]
    assert (rel.proposals[0].target_x, rel.proposals[0].target_y) == aimed
    assert rel.proposals[0].pinch_started_at_s == pytest.approx(2.0)
    assert rel.proposals[0].movement_from_origin == pytest.approx(0.08)
    exits += 1

    assert entries == 1
    assert exits == 1


def test_partial_pose_does_not_move_pointer() -> None:
    rec = PointPinchRecognizer(stable_point_frames=1, pointer_filter=PointerFilter(alpha=1.0))
    partial_hand = _make_hand(middle_extended=True, pinch_ratio=0.50)
    assert classify_pointing_pose(partial_hand, frame_width=FRAME_W, frame_height=FRAME_H)[0] is False

    res = rec.update(partial_hand, frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=1, timestamp_s=1.0)
    assert res.proposals == ()
    assert res.observation.is_pointing is False
    assert res.observation.pose is GesturePose.NEUTRAL


def test_nan_missing_landmarks_and_loss_while_pinched_cancel_cleanly() -> None:
    rec = PointPinchRecognizer(stable_point_frames=1)
    # Enter pinch first.
    rec.update(_make_hand(pinch_ratio=0.15), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=1, timestamp_s=1.0)
    assert rec.is_pinched is True

    # NaN landmark cancels active pinch (no click completion).
    nan_res = rec.update(_make_hand(nan_index=True, pinch_ratio=0.15), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=2, timestamp_s=1.05)
    assert [p.kind for p in nan_res.proposals] == [ProposalKind.PINCH_CANCEL]
    assert nan_res.observation.valid is False
    assert rec.is_pinched is False

    # Re-enter pinch, then drop tracking lock.
    rec.update(_make_hand(pinch_ratio=0.15), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=3, timestamp_s=1.10)
    assert rec.is_pinched is True
    loss_res = rec.update(_make_hand(pinch_ratio=0.15), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=4, timestamp_s=1.15, lock_valid=False)
    assert [p.kind for p in loss_res.proposals] == [ProposalKind.PINCH_CANCEL]
    assert loss_res.observation.reason == "lock_invalid"
    assert rec.latched_target is None


def test_new_epoch_with_held_pinch_produces_zero_entry_until_released() -> None:
    rec = PointPinchRecognizer(stable_point_frames=1, close_threshold=0.22, release_threshold=0.35)
    rec.update(_make_hand(pinch_ratio=0.50), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=1, timestamp_s=1.0)

    # Epoch jumps to 2 while fingers are already pinched closed.
    held1 = rec.update(_make_hand(pinch_ratio=0.15), frame_width=FRAME_W, frame_height=FRAME_H, epoch=2, sequence=1, timestamp_s=2.0)
    # An invalid/missing frame in the new epoch must NOT clear the held-pinch guard.
    missing = rec.update(None, frame_width=FRAME_W, frame_height=FRAME_H, epoch=2, sequence=2, timestamp_s=2.02)
    assert missing.observation.valid is False
    assert missing.proposals == ()
    held2 = rec.update(_make_hand(pinch_ratio=0.15), frame_width=FRAME_W, frame_height=FRAME_H, epoch=2, sequence=3, timestamp_s=2.05)
    assert held1.proposals == ()
    assert held2.proposals == ()
    assert held1.observation.reason == "held_pinch_suppressed_after_resume"
    assert held2.observation.reason == "held_pinch_suppressed_after_resume"
    assert rec.is_pinched is False

    # Open past release threshold arms pinch recognition again.
    opened = rec.update(_make_hand(pinch_ratio=0.42), frame_width=FRAME_W, frame_height=FRAME_H, epoch=2, sequence=4, timestamp_s=2.10)
    assert opened.observation.is_pinched is False

    # Subsequent deliberate pinch now fires cleanly once.
    reenter = rec.update(_make_hand(pinch_ratio=0.18), frame_width=FRAME_W, frame_height=FRAME_H, epoch=2, sequence=5, timestamp_s=2.20)
    assert [p.kind for p in reenter.proposals] == [ProposalKind.PINCH_START]


def test_profile_threshold_override_and_no_forbidden_imports() -> None:
    had_cv2 = "cv2" in sys.modules
    rec = PointPinchRecognizer(stable_point_frames=1)
    rec.apply_profile_thresholds(
        PinchThresholds(
            close_threshold=0.15,
            release_threshold=0.40,
            open_median=0.55,
            closed_median=0.08,
            sample_count_open=10,
            sample_count_closed=10,
        )
    )
    assert rec.close_threshold == pytest.approx(0.15)
    assert rec.release_threshold == pytest.approx(0.40)

    # 0.18 is below trial 0.22 but ABOVE profile 0.15 -> stays open.
    s1 = rec.update(_make_hand(pinch_ratio=0.18), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=1, timestamp_s=1.0)
    assert s1.observation.is_pinched is False
    # 0.12 enters pinch under profile threshold.
    s2 = rec.update(_make_hand(pinch_ratio=0.12), frame_width=FRAME_W, frame_height=FRAME_H, epoch=1, sequence=2, timestamp_s=1.05)
    assert [p.kind for p in s2.proposals] == [ProposalKind.PINCH_START]

    assert ("cv2" in sys.modules) == had_cv2
    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules
