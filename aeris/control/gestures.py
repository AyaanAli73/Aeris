"""Pointing and pinching recognition separated from execution (Phase 8 Part 8.1).

Design rules:
- Pure standard-library module (no Qt, OpenCV, MediaPipe, or OS input imports).
- Produces immutable ``GestureObservation`` and ``GestureProposal`` records only;
  never sends mouse or keyboard events.
- Pointer movement proposals are emitted **only** in a stable pointing pose
  (index extended, middle/ring/pinky curled for ``stable_point_frames`` frames).
- Pinch uses palm-width-normalized thumb(4)-to-index(8) distance with
  hysteresis (trial defaults ``0.22`` close / ``0.35`` release, tunable per
  profile via ``PinchThresholds``).
- At pinch entry, the pointer target is latched and stays locked until pinch
  exit or cancel; movement from origin and entry timestamp are tracked.
- Missing/NaN landmarks or invalid lock suppress movement/click proposals and
  emit ``PINCH_CANCEL`` if a pinch was active.
- Changing session epoch resets filter, streak, hysteresis, and latched target,
  and requires an open-hand reading before a held pinch can emit ``PINCH_START``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from aeris.control.calibration import (
    DEFAULT_MIN_PINCH_PALM_WIDTH_PX,
    DEFAULT_PINCH_CLOSE_THRESHOLD,
    DEFAULT_PINCH_RELEASE_THRESHOLD,
    INDEX_MCP_INDEX,
    INDEX_TIP_INDEX,
    PINKY_MCP_INDEX,
    THUMB_TIP_INDEX,
    PinchThresholds,
    compute_pinch_ratio,
    validate_pinch_thresholds,
)
from aeris.control.filters import PinchHysteresis, PointerFilter
from aeris.control.session import SessionMode

# MediaPipe 21-landmark indices.
WRIST_INDEX = 0
INDEX_PIP_INDEX = 6
MIDDLE_MCP_INDEX = 9
MIDDLE_PIP_INDEX = 10
MIDDLE_TIP_INDEX = 12
RING_MCP_INDEX = 13
RING_PIP_INDEX = 14
RING_TIP_INDEX = 16
PINKY_PIP_INDEX = 18
PINKY_TIP_INDEX = 20

DEFAULT_STABLE_POINT_FRAMES = 2
DEFAULT_EXTEND_MARGIN_RATIO = 1.08
DEFAULT_CURL_MARGIN_RATIO = 1.02


class GesturePose(str, Enum):
    """Classified single-frame hand pose."""

    NEUTRAL = "neutral"
    POINTING = "pointing"
    PINCHING = "pinching"
    PARTIAL = "partial"
    INVALID = "invalid"


class ProposalKind(str, Enum):
    """Abstract gesture proposal events emitted to downstream dispatchers."""

    POINTER_MOVE = "pointer_move"
    PINCH_START = "pinch_start"
    PINCH_HOLD = "pinch_hold"
    PINCH_END = "pinch_end"
    PINCH_CANCEL = "pinch_cancel"


@dataclass(frozen=True)
class GestureObservation:
    """Structured per-frame gesture state recorded independently of execution."""

    epoch: int
    sequence: int
    timestamp_s: float
    valid: bool
    pose: GesturePose
    is_pointing: bool
    is_pinched: bool
    pinch_ratio: float | None
    pointer_x: float | None
    pointer_y: float | None
    target_locked: bool
    latched_target: tuple[float, float] | None
    movement_from_origin: float
    reason: str


@dataclass(frozen=True)
class GestureProposal:
    """Side-effect-free proposal event for practice or future guarded adapters."""

    kind: ProposalKind
    epoch: int
    sequence: int
    timestamp_s: float
    target_x: float | None
    target_y: float | None
    pinch_started_at_s: float | None
    movement_from_origin: float
    reason: str


@dataclass(frozen=True)
class GestureStepResult:
    """Combined observation and proposal events for one source frame."""

    observation: GestureObservation
    proposals: tuple[GestureProposal, ...]


def validate_landmarks(hand: object | None) -> tuple[bool, str]:
    """Validate that ``hand`` contains exactly 21 finite (x, y) landmarks."""
    landmarks = getattr(hand, "landmarks", None)
    if hand is None or landmarks is None:
        return False, "missing_hand"
    if len(landmarks) != 21:
        return False, "invalid_landmark_count"
    for lm in landmarks:
        x = getattr(lm, "x", None)
        y = getattr(lm, "y", None)
        if (
            x is None
            or y is None
            or isinstance(x, bool)
            or isinstance(y, bool)
            or not (math.isfinite(x) and math.isfinite(y))
        ):
            return False, "non_finite_landmark"
    return True, "ok"


def _dist_px(
    landmarks: object,
    idx_a: int,
    idx_b: int,
    frame_width: float,
    frame_height: float,
) -> float:
    a = landmarks[idx_a]  # type: ignore[index]
    b = landmarks[idx_b]  # type: ignore[index]
    return math.hypot((a.x - b.x) * frame_width, (a.y - b.y) * frame_height)


def is_finger_extended(
    landmarks: object,
    mcp_idx: int,
    pip_idx: int,
    tip_idx: int,
    *,
    frame_width: float = 1.0,
    frame_height: float = 1.0,
    margin_ratio: float = DEFAULT_EXTEND_MARGIN_RATIO,
) -> bool:
    """True when fingertip is clearly farther from wrist than PIP and MCP."""
    d_mcp = _dist_px(landmarks, WRIST_INDEX, mcp_idx, frame_width, frame_height)
    d_pip = _dist_px(landmarks, WRIST_INDEX, pip_idx, frame_width, frame_height)
    d_tip = _dist_px(landmarks, WRIST_INDEX, tip_idx, frame_width, frame_height)
    return d_pip > d_mcp and d_tip > d_pip * margin_ratio


def is_finger_curled(
    landmarks: object,
    pip_idx: int,
    tip_idx: int,
    *,
    frame_width: float = 1.0,
    frame_height: float = 1.0,
    margin_ratio: float = DEFAULT_CURL_MARGIN_RATIO,
) -> bool:
    """True when fingertip is at or closer to the wrist than the PIP joint."""
    d_pip = _dist_px(landmarks, WRIST_INDEX, pip_idx, frame_width, frame_height)
    d_tip = _dist_px(landmarks, WRIST_INDEX, tip_idx, frame_width, frame_height)
    return d_tip <= d_pip * margin_ratio


def classify_pointing_pose(
    hand: object | None,
    *,
    frame_width: float = 1.0,
    frame_height: float = 1.0,
) -> tuple[bool, str]:
    """Return ``(True, "pointing")`` when index is extended and others curled."""
    ok, reason = validate_landmarks(hand)
    if not ok:
        return False, reason
    if (
        not (math.isfinite(frame_width) and math.isfinite(frame_height))
        or frame_width <= 0.0
        or frame_height <= 0.0
    ):
        return False, "invalid_frame_dimensions"

    landmarks = hand.landmarks  # type: ignore[union-attr]
    index_ext = is_finger_extended(
        landmarks,
        INDEX_MCP_INDEX,
        INDEX_PIP_INDEX,
        INDEX_TIP_INDEX,
        frame_width=frame_width,
        frame_height=frame_height,
    )
    middle_curled = is_finger_curled(
        landmarks, MIDDLE_PIP_INDEX, MIDDLE_TIP_INDEX, frame_width=frame_width, frame_height=frame_height
    )
    ring_curled = is_finger_curled(
        landmarks, RING_PIP_INDEX, RING_TIP_INDEX, frame_width=frame_width, frame_height=frame_height
    )
    pinky_curled = is_finger_curled(
        landmarks, PINKY_PIP_INDEX, PINKY_TIP_INDEX, frame_width=frame_width, frame_height=frame_height
    )
    if index_ext and middle_curled and ring_curled and pinky_curled:
        return True, "pointing"
    return False, "not_pointing_pose"


class PointPinchRecognizer:
    """Stateful pointing & pinch recognizer with target latch and epoch safety."""

    def __init__(
        self,
        *,
        close_threshold: float = DEFAULT_PINCH_CLOSE_THRESHOLD,
        release_threshold: float = DEFAULT_PINCH_RELEASE_THRESHOLD,
        stable_point_frames: int = DEFAULT_STABLE_POINT_FRAMES,
        min_palm_width_px: float = DEFAULT_MIN_PINCH_PALM_WIDTH_PX,
        pointer_filter: PointerFilter | None = None,
    ) -> None:
        validate_pinch_thresholds(close_threshold, release_threshold)
        if stable_point_frames < 1:
            raise ValueError("stable_point_frames must be >= 1.")
        self._hysteresis = PinchHysteresis(close_threshold, release_threshold)
        self.stable_point_frames = int(stable_point_frames)
        self.min_palm_width_px = float(min_palm_width_px)
        self.pointer_filter = pointer_filter if pointer_filter is not None else PointerFilter()

        self._active_epoch: int | None = None
        self._last_sequence: int | None = None
        self._point_streak = 0
        self._last_pointer: tuple[float, float] | None = None
        self._latched_target: tuple[float, float] | None = None
        self._pinch_origin: tuple[float, float] | None = None
        self._pinch_started_at_s: float | None = None

    @property
    def close_threshold(self) -> float:
        return self._hysteresis.close_threshold

    @property
    def release_threshold(self) -> float:
        return self._hysteresis.release_threshold

    @property
    def is_pinched(self) -> bool:
        return self._hysteresis.is_pinched

    @property
    def latched_target(self) -> tuple[float, float] | None:
        return self._latched_target

    def apply_profile_thresholds(self, thresholds: PinchThresholds) -> None:
        """Apply calibrated per-profile pinch hysteresis thresholds."""
        self._hysteresis.set_thresholds(thresholds.close_threshold, thresholds.release_threshold)

    def reset(
        self,
        *,
        new_epoch: int | None = None,
        require_open_before_pinch: bool = False,
    ) -> None:
        """Reset all filter, streak, hysteresis, and latched pinch history."""
        self._hysteresis.reset(require_open_before_entry=require_open_before_pinch)
        self.pointer_filter.reset()
        self._active_epoch = new_epoch
        self._last_sequence = None
        self._point_streak = 0
        self._last_pointer = None
        self._latched_target = None
        self._pinch_origin = None
        self._pinch_started_at_s = None

    def _cancel_pinch_if_active(
        self,
        *,
        epoch: int,
        sequence: int,
        timestamp_s: float,
        reason: str,
    ) -> tuple[GestureProposal, ...]:
        if not self._hysteresis.is_pinched:
            return ()
        latched = self._latched_target
        started = self._pinch_started_at_s
        proposal = GestureProposal(
            kind=ProposalKind.PINCH_CANCEL,
            epoch=epoch,
            sequence=sequence,
            timestamp_s=timestamp_s,
            target_x=latched[0] if latched is not None else None,
            target_y=latched[1] if latched is not None else None,
            pinch_started_at_s=started,
            movement_from_origin=0.0,
            reason=reason,
        )
        return (proposal,)

    def _invalid_result(
        self,
        *,
        epoch: int,
        sequence: int,
        timestamp_s: float,
        reason: str,
        cancel_if_pinched: bool = True,
    ) -> GestureStepResult:
        proposals: tuple[GestureProposal, ...] = ()
        if cancel_if_pinched:
            proposals = self._cancel_pinch_if_active(
                epoch=epoch,
                sequence=sequence,
                timestamp_s=timestamp_s,
                reason=reason,
            )
            self._hysteresis.reset(
                require_open_before_entry=self._hysteresis.awaiting_open_release
            )
            self.pointer_filter.reset()
            self._point_streak = 0
            self._last_pointer = None
            self._latched_target = None
            self._pinch_origin = None
            self._pinch_started_at_s = None

        obs = GestureObservation(
            epoch=epoch,
            sequence=sequence,
            timestamp_s=timestamp_s,
            valid=False,
            pose=GesturePose.INVALID,
            is_pointing=False,
            is_pinched=False,
            pinch_ratio=None,
            pointer_x=None,
            pointer_y=None,
            target_locked=False,
            latched_target=None,
            movement_from_origin=0.0,
            reason=reason,
        )
        return GestureStepResult(observation=obs, proposals=proposals)

    def update(
        self,
        hand: object | None,
        *,
        frame_width: float,
        frame_height: float,
        epoch: int,
        sequence: int,
        timestamp_s: float,
        lock_valid: bool = True,
        pointer_xy: tuple[float, float] | None = None,
    ) -> GestureStepResult:
        """Process one source frame and return structured observation + proposals."""
        if not math.isfinite(timestamp_s):
            return self._invalid_result(
                epoch=epoch,
                sequence=sequence,
                timestamp_s=0.0,
                reason="invalid_timestamp",
                cancel_if_pinched=True,
            )

        # Epoch boundary resets all histories and prevents a held pinch from clicking.
        if self._active_epoch is None:
            self._active_epoch = epoch
        elif epoch != self._active_epoch:
            self.reset(new_epoch=epoch, require_open_before_pinch=True)

        if self._last_sequence is not None and sequence <= self._last_sequence:
            obs = GestureObservation(
                epoch=epoch,
                sequence=sequence,
                timestamp_s=timestamp_s,
                valid=False,
                pose=GesturePose.INVALID,
                is_pointing=False,
                is_pinched=self._hysteresis.is_pinched,
                pinch_ratio=None,
                pointer_x=self._last_pointer[0] if self._last_pointer is not None else None,
                pointer_y=self._last_pointer[1] if self._last_pointer is not None else None,
                target_locked=self._latched_target is not None,
                latched_target=self._latched_target,
                movement_from_origin=0.0,
                reason="stale_sequence",
            )
            return GestureStepResult(observation=obs, proposals=())

        self._last_sequence = sequence

        if not lock_valid:
            return self._invalid_result(
                epoch=epoch,
                sequence=sequence,
                timestamp_s=timestamp_s,
                reason="lock_invalid",
                cancel_if_pinched=True,
            )

        lm_ok, lm_reason = validate_landmarks(hand)
        if not lm_ok:
            return self._invalid_result(
                epoch=epoch,
                sequence=sequence,
                timestamp_s=timestamp_s,
                reason=lm_reason,
                cancel_if_pinched=True,
            )

        ratio, ratio_reason = compute_pinch_ratio(
            hand,
            frame_width,
            frame_height,
            min_palm_width_px=self.min_palm_width_px,
        )
        if ratio is None:
            return self._invalid_result(
                epoch=epoch,
                sequence=sequence,
                timestamp_s=timestamp_s,
                reason=ratio_reason,
                cancel_if_pinched=True,
            )

        landmarks = hand.landmarks  # type: ignore[union-attr]
        raw_x, raw_y = (
            pointer_xy
            if pointer_xy is not None
            else (float(landmarks[INDEX_TIP_INDEX].x), float(landmarks[INDEX_TIP_INDEX].y))
        )
        if not (math.isfinite(raw_x) and math.isfinite(raw_y)):
            return self._invalid_result(
                epoch=epoch,
                sequence=sequence,
                timestamp_s=timestamp_s,
                reason="non_finite_pointer",
                cancel_if_pinched=True,
            )

        pointing_raw, _pose_reason = classify_pointing_pose(
            hand,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        if pointing_raw:
            self._point_streak += 1
        else:
            self._point_streak = 0
        stable_pointing = self._point_streak >= self.stable_point_frames

        is_pinched, tag = self._hysteresis.update(ratio)
        proposals: list[GestureProposal] = []
        movement = 0.0
        out_px: float | None = None
        out_py: float | None = None
        pose: GesturePose
        reason = tag

        if tag == "enter":
            # Latch the aimed target at pinch entry; keep pointer locked from here on.
            target = self._last_pointer if self._last_pointer is not None else (raw_x, raw_y)
            self._latched_target = target
            self._pinch_origin = (raw_x, raw_y)
            self._pinch_started_at_s = timestamp_s
            out_px, out_py = target
            pose = GesturePose.PINCHING
            proposals.append(
                GestureProposal(
                    kind=ProposalKind.PINCH_START,
                    epoch=epoch,
                    sequence=sequence,
                    timestamp_s=timestamp_s,
                    target_x=target[0],
                    target_y=target[1],
                    pinch_started_at_s=timestamp_s,
                    movement_from_origin=0.0,
                    reason="pinch_entry",
                )
            )
        elif tag == "hold_pinched":
            origin = self._pinch_origin if self._pinch_origin is not None else (raw_x, raw_y)
            movement = math.hypot(raw_x - origin[0], raw_y - origin[1])
            target = self._latched_target if self._latched_target is not None else (raw_x, raw_y)
            out_px, out_py = target
            pose = GesturePose.PINCHING
            proposals.append(
                GestureProposal(
                    kind=ProposalKind.PINCH_HOLD,
                    epoch=epoch,
                    sequence=sequence,
                    timestamp_s=timestamp_s,
                    target_x=target[0],
                    target_y=target[1],
                    pinch_started_at_s=self._pinch_started_at_s,
                    movement_from_origin=movement,
                    reason="pinch_hold_hysteresis",
                )
            )
        elif tag == "exit":
            origin = self._pinch_origin if self._pinch_origin is not None else (raw_x, raw_y)
            movement = math.hypot(raw_x - origin[0], raw_y - origin[1])
            target = self._latched_target if self._latched_target is not None else (raw_x, raw_y)
            started = self._pinch_started_at_s
            out_px, out_py = target
            pose = GesturePose.POINTING if stable_pointing else GesturePose.NEUTRAL
            proposals.append(
                GestureProposal(
                    kind=ProposalKind.PINCH_END,
                    epoch=epoch,
                    sequence=sequence,
                    timestamp_s=timestamp_s,
                    target_x=target[0],
                    target_y=target[1],
                    pinch_started_at_s=started,
                    movement_from_origin=movement,
                    reason="pinch_exit",
                )
            )
            self._latched_target = None
            self._pinch_origin = None
            self._pinch_started_at_s = None
        elif tag == "awaiting_open":
            pose = GesturePose.PARTIAL
            reason = "held_pinch_suppressed_after_resume"
        elif stable_pointing:
            filtered = self.pointer_filter.update(raw_x, raw_y)
            if filtered is not None:
                out_px, out_py = filtered
                self._last_pointer = filtered
                proposals.append(
                    GestureProposal(
                        kind=ProposalKind.POINTER_MOVE,
                        epoch=epoch,
                        sequence=sequence,
                        timestamp_s=timestamp_s,
                        target_x=filtered[0],
                        target_y=filtered[1],
                        pinch_started_at_s=None,
                        movement_from_origin=0.0,
                        reason="stable_pointing",
                    )
                )
            pose = GesturePose.POINTING
            reason = "stable_pointing"
        elif ratio >= self.release_threshold:
            pose = GesturePose.NEUTRAL
            reason = "neutral_open"
        else:
            pose = GesturePose.PARTIAL
            reason = "partial_pose"

        obs = GestureObservation(
            epoch=epoch,
            sequence=sequence,
            timestamp_s=timestamp_s,
            valid=True,
            pose=pose,
            is_pointing=stable_pointing,
            is_pinched=is_pinched,
            pinch_ratio=ratio,
            pointer_x=out_px,
            pointer_y=out_py,
            target_locked=self._latched_target is not None,
            latched_target=self._latched_target,
            movement_from_origin=movement,
            reason=reason,
        )
        return GestureStepResult(observation=obs, proposals=tuple(proposals))


# ---------------------------------------------------------------------------
# Separate Left (thumb-index) and Right (thumb-middle) click cycles (Part 8.2)
# ---------------------------------------------------------------------------

DEFAULT_MAX_CLICK_DURATION_S = 0.450  # trial drag threshold
DEFAULT_MAX_CLICK_DRIFT = 0.04  # normalized frame units
DEFAULT_DOUBLE_CLICK_WINDOW_S = 0.450  # trial window between two deliberate left cycles
MOUSE_CLICK_MODES: frozenset[SessionMode] = frozenset({SessionMode.PRACTICE, SessionMode.DESKTOP})


class ClickButton(str, Enum):
    """Logical mouse button identity emitted by click-cycle detection."""

    LEFT = "left"
    RIGHT = "right"


@dataclass(frozen=True)
class ClickProposal:
    """Side-effect-free click proposal frozen at pinch entry and committed on release."""

    event_id: str
    button: ClickButton
    origin_epoch: int
    release_epoch: int
    start_sequence: int
    release_sequence: int
    target_x: float
    target_y: float
    started_at_s: float
    released_at_s: float
    duration_s: float
    movement_from_origin: float
    is_double_click_second: bool
    reason: str


@dataclass(frozen=True)
class ClickCycleResult:
    """Per-frame outcome of separate left/right click-cycle recognition."""

    active_button: ClickButton | None
    proposal: ClickProposal | None
    cancelled: bool
    reason: str
    left_ratio: float | None
    right_ratio: float | None
    target_locked: bool
    latched_target: tuple[float, float] | None
    movement_from_origin: float


def compute_middle_pinch_ratio(
    hand: object | None,
    frame_width: float,
    frame_height: float,
    min_palm_width_px: float = DEFAULT_MIN_PINCH_PALM_WIDTH_PX,
) -> tuple[float | None, str]:
    """Compute palm-width-normalized thumb(4)-to-middle(12) distance."""
    ok, reason = validate_landmarks(hand)
    if not ok:
        return None, reason
    if (
        not (math.isfinite(frame_width) and math.isfinite(frame_height))
        or frame_width <= 0.0
        or frame_height <= 0.0
    ):
        return None, "invalid_frame_dimensions"

    landmarks = hand.landmarks  # type: ignore[union-attr]
    palm_w = _dist_px(landmarks, INDEX_MCP_INDEX, PINKY_MCP_INDEX, frame_width, frame_height)
    if not math.isfinite(palm_w) or palm_w <= 0.0 or palm_w < min_palm_width_px:
        return None, "palm_width_too_small"

    pinch_d = _dist_px(landmarks, THUMB_TIP_INDEX, MIDDLE_TIP_INDEX, frame_width, frame_height)
    return pinch_d / palm_w, "ok"


class ClickCycleDetector:
    """Separates short left (thumb-index) and right (thumb-middle) click cycles.

    Safety invariants:
    - Uses independent enter/exit hysteresis and eligibility flags per button.
    - Cancels immediately if both poses match/close simultaneously (ambiguous).
    - Commits a click **once** on release before ``max_click_duration_s`` only
      if target drift stayed within ``max_click_drift`` and epoch/mode match.
    - Modes that consume pinches (e.g. ``KEYBOARD``, ``DRAW``, ``SLIDES``)
      suppress mouse click proposals.
    - Double-click flags are set only after two deliberate completed left cycles.
    """

    def __init__(
        self,
        *,
        left_close_threshold: float = DEFAULT_PINCH_CLOSE_THRESHOLD,
        left_release_threshold: float = DEFAULT_PINCH_RELEASE_THRESHOLD,
        right_close_threshold: float = DEFAULT_PINCH_CLOSE_THRESHOLD,
        right_release_threshold: float = DEFAULT_PINCH_RELEASE_THRESHOLD,
        left_enabled: bool = True,
        right_enabled: bool = True,
        max_click_duration_s: float = DEFAULT_MAX_CLICK_DURATION_S,
        max_click_drift: float = DEFAULT_MAX_CLICK_DRIFT,
        double_click_window_s: float = DEFAULT_DOUBLE_CLICK_WINDOW_S,
        double_click_max_distance: float = DEFAULT_MAX_CLICK_DRIFT,
        min_palm_width_px: float = DEFAULT_MIN_PINCH_PALM_WIDTH_PX,
    ) -> None:
        self._left_hyst = PinchHysteresis(left_close_threshold, left_release_threshold)
        self._right_hyst = PinchHysteresis(right_close_threshold, right_release_threshold)
        self.left_enabled = bool(left_enabled)
        self.right_enabled = bool(right_enabled)
        self.max_click_duration_s = float(max_click_duration_s)
        self.max_click_drift = float(max_click_drift)
        self.double_click_window_s = float(double_click_window_s)
        self.double_click_max_distance = float(double_click_max_distance)
        self.min_palm_width_px = float(min_palm_width_px)

        self._active_epoch: int | None = None
        self._last_sequence: int | None = None
        self._active_button: ClickButton | None = None
        self._origin_epoch: int | None = None
        self._start_sequence: int | None = None
        self._started_at_s: float | None = None
        self._origin_xy: tuple[float, float] | None = None
        self._latched_target: tuple[float, float] | None = None
        self._invalidated_reason: str | None = None
        self._require_both_open = False
        self._last_completed_left: tuple[int, float, tuple[float, float]] | None = None
        self._emitted_event_ids: set[str] = set()

    def _clear_active(self) -> None:
        self._active_button = None
        self._origin_epoch = None
        self._start_sequence = None
        self._started_at_s = None
        self._origin_xy = None
        self._latched_target = None
        self._invalidated_reason = None

    def reset(
        self,
        *,
        new_epoch: int | None = None,
        require_both_open: bool = False,
    ) -> None:
        self._left_hyst.reset(require_open_before_entry=False)
        self._right_hyst.reset(require_open_before_entry=False)
        self._active_epoch = new_epoch
        self._last_sequence = None
        self._clear_active()
        self._require_both_open = bool(require_both_open)
        self._last_completed_left = None

    def cancel_active(self, reason: str = "cancelled") -> ClickCycleResult:
        """Cancel any active pinch so a later release can never commit a click."""
        was_active = self._active_button is not None
        self._clear_active()
        self._left_hyst.reset(require_open_before_entry=False)
        self._right_hyst.reset(require_open_before_entry=False)
        self._require_both_open = True
        self._last_completed_left = None
        return ClickCycleResult(
            active_button=None,
            proposal=None,
            cancelled=was_active,
            reason=reason,
            left_ratio=None,
            right_ratio=None,
            target_locked=False,
            latched_target=None,
            movement_from_origin=0.0,
        )

    def _is_both_open(self, left_ratio: float, right_ratio: float) -> bool:
        left_open = (not self.left_enabled) or left_ratio >= self._left_hyst.release_threshold
        right_open = (not self.right_enabled) or right_ratio >= self._right_hyst.release_threshold
        return left_open and right_open

    def update(
        self,
        hand: object | None,
        *,
        frame_width: float,
        frame_height: float,
        epoch: int,
        sequence: int,
        timestamp_s: float,
        mode: SessionMode = SessionMode.PRACTICE,
        lock_valid: bool = True,
        pointer_xy: tuple[float, float] | None = None,
    ) -> ClickCycleResult:
        """Advance left/right click cycle state for one unmirrored source frame."""
        if not math.isfinite(timestamp_s):
            return self.cancel_active("invalid_timestamp")

        if self._active_epoch is None:
            self._active_epoch = epoch
        elif epoch != self._active_epoch:
            self.reset(new_epoch=epoch, require_both_open=True)

        if self._last_sequence is not None and sequence <= self._last_sequence:
            return ClickCycleResult(
                active_button=self._active_button,
                proposal=None,
                cancelled=False,
                reason="stale_sequence",
                left_ratio=None,
                right_ratio=None,
                target_locked=self._latched_target is not None,
                latched_target=self._latched_target,
                movement_from_origin=0.0,
            )
        self._last_sequence = sequence

        if mode not in MOUSE_CLICK_MODES:
            return self.cancel_active("mode_consumes_pinch")

        if not lock_valid:
            return self.cancel_active("lock_invalid")

        left_ratio, left_reason = compute_pinch_ratio(
            hand, frame_width, frame_height, min_palm_width_px=self.min_palm_width_px
        )
        right_ratio, right_reason = compute_middle_pinch_ratio(
            hand, frame_width, frame_height, min_palm_width_px=self.min_palm_width_px
        )
        if left_ratio is None or right_ratio is None:
            return self.cancel_active(left_reason if left_ratio is None else right_reason)

        landmarks = hand.landmarks  # type: ignore[union-attr]
        raw_x, raw_y = (
            pointer_xy
            if pointer_xy is not None
            else (float(landmarks[INDEX_TIP_INDEX].x), float(landmarks[INDEX_TIP_INDEX].y))
        )
        if not (math.isfinite(raw_x) and math.isfinite(raw_y)):
            return self.cancel_active("non_finite_pointer")

        if self._require_both_open:
            if self._is_both_open(left_ratio, right_ratio):
                self._require_both_open = False
                return ClickCycleResult(
                    active_button=None,
                    proposal=None,
                    cancelled=False,
                    reason="armed_open",
                    left_ratio=left_ratio,
                    right_ratio=right_ratio,
                    target_locked=False,
                    latched_target=None,
                    movement_from_origin=0.0,
                )
            return ClickCycleResult(
                active_button=None,
                proposal=None,
                cancelled=False,
                reason="awaiting_both_open",
                left_ratio=left_ratio,
                right_ratio=right_ratio,
                target_locked=False,
                latched_target=None,
                movement_from_origin=0.0,
            )

        left_pinched, left_tag = (
            self._left_hyst.update(left_ratio) if self.left_enabled else (False, "disabled")
        )
        right_pinched, right_tag = (
            self._right_hyst.update(right_ratio) if self.right_enabled else (False, "disabled")
        )

        # Cancel immediately if both thumb-index and thumb-middle match/close.
        if left_pinched and right_pinched:
            res = self.cancel_active("ambiguous_competing_pinch")
            return ClickCycleResult(
                active_button=None,
                proposal=None,
                cancelled=True,
                reason=res.reason,
                left_ratio=left_ratio,
                right_ratio=right_ratio,
                target_locked=False,
                latched_target=None,
                movement_from_origin=0.0,
            )

        # Active pinch exit (release).
        if self._active_button is not None:
            active_btn = self._active_button
            active_tag = left_tag if active_btn is ClickButton.LEFT else right_tag
            origin_xy = self._origin_xy if self._origin_xy is not None else (raw_x, raw_y)
            latched = self._latched_target if self._latched_target is not None else (raw_x, raw_y)
            started_at = self._started_at_s if self._started_at_s is not None else timestamp_s
            origin_epoch = self._origin_epoch if self._origin_epoch is not None else epoch
            start_seq = self._start_sequence if self._start_sequence is not None else sequence
            movement = math.hypot(raw_x - origin_xy[0], raw_y - origin_xy[1])
            duration = max(0.0, timestamp_s - started_at)

            if active_tag == "exit":
                invalid_reason = self._invalidated_reason
                self._clear_active()
                if invalid_reason is not None:
                    return ClickCycleResult(
                        active_button=None,
                        proposal=None,
                        cancelled=True,
                        reason=invalid_reason,
                        left_ratio=left_ratio,
                        right_ratio=right_ratio,
                        target_locked=False,
                        latched_target=None,
                        movement_from_origin=movement,
                    )
                if origin_epoch != epoch:
                    return ClickCycleResult(
                        active_button=None,
                        proposal=None,
                        cancelled=True,
                        reason="stale_epoch",
                        left_ratio=left_ratio,
                        right_ratio=right_ratio,
                        target_locked=False,
                        latched_target=None,
                        movement_from_origin=movement,
                    )
                if movement > self.max_click_drift:
                    return ClickCycleResult(
                        active_button=None,
                        proposal=None,
                        cancelled=True,
                        reason="drift_exceeded_tolerance",
                        left_ratio=left_ratio,
                        right_ratio=right_ratio,
                        target_locked=False,
                        latched_target=None,
                        movement_from_origin=movement,
                    )
                if duration >= self.max_click_duration_s:
                    return ClickCycleResult(
                        active_button=None,
                        proposal=None,
                        cancelled=True,
                        reason="exceeded_drag_threshold",
                        left_ratio=left_ratio,
                        right_ratio=right_ratio,
                        target_locked=False,
                        latched_target=None,
                        movement_from_origin=movement,
                    )

                event_id = f"click-e{origin_epoch}-s{start_seq}-{active_btn.value}"
                if event_id in self._emitted_event_ids:
                    return ClickCycleResult(
                        active_button=None,
                        proposal=None,
                        cancelled=True,
                        reason="duplicate_release",
                        left_ratio=left_ratio,
                        right_ratio=right_ratio,
                        target_locked=False,
                        latched_target=None,
                        movement_from_origin=movement,
                    )

                is_double_second = False
                if active_btn is ClickButton.LEFT:
                    prev = self._last_completed_left
                    if (
                        prev is not None
                        and prev[0] == epoch
                        and 0.0 < (timestamp_s - prev[1]) <= self.double_click_window_s
                        and math.hypot(latched[0] - prev[2][0], latched[1] - prev[2][1])
                        <= self.double_click_max_distance
                    ):
                        is_double_second = True
                        self._last_completed_left = None
                    else:
                        self._last_completed_left = (epoch, timestamp_s, latched)
                else:
                    self._last_completed_left = None

                self._emitted_event_ids.add(event_id)
                proposal = ClickProposal(
                    event_id=event_id,
                    button=active_btn,
                    origin_epoch=origin_epoch,
                    release_epoch=epoch,
                    start_sequence=start_seq,
                    release_sequence=sequence,
                    target_x=latched[0],
                    target_y=latched[1],
                    started_at_s=started_at,
                    released_at_s=timestamp_s,
                    duration_s=duration,
                    movement_from_origin=movement,
                    is_double_click_second=is_double_second,
                    reason="click_committed",
                )
                return ClickCycleResult(
                    active_button=None,
                    proposal=proposal,
                    cancelled=False,
                    reason="click_committed",
                    left_ratio=left_ratio,
                    right_ratio=right_ratio,
                    target_locked=False,
                    latched_target=None,
                    movement_from_origin=movement,
                )

            # Still holding active pinch.
            if movement > self.max_click_drift and self._invalidated_reason is None:
                self._invalidated_reason = "drift_exceeded_tolerance"
                return ClickCycleResult(
                    active_button=active_btn,
                    proposal=None,
                    cancelled=True,
                    reason="drift_exceeded_tolerance",
                    left_ratio=left_ratio,
                    right_ratio=right_ratio,
                    target_locked=True,
                    latched_target=latched,
                    movement_from_origin=movement,
                )
            if duration >= self.max_click_duration_s and self._invalidated_reason is None:
                self._invalidated_reason = "exceeded_drag_threshold"
            return ClickCycleResult(
                active_button=active_btn,
                proposal=None,
                cancelled=self._invalidated_reason is not None,
                reason=self._invalidated_reason or "pinch_held",
                left_ratio=left_ratio,
                right_ratio=right_ratio,
                target_locked=True,
                latched_target=latched,
                movement_from_origin=movement,
            )

        # Idle: check single clean pinch entry.
        if left_tag == "enter" and not right_pinched:
            self._active_button = ClickButton.LEFT
            self._origin_epoch = epoch
            self._start_sequence = sequence
            self._started_at_s = timestamp_s
            self._origin_xy = (raw_x, raw_y)
            self._latched_target = (raw_x, raw_y)
            self._invalidated_reason = None
            return ClickCycleResult(
                active_button=ClickButton.LEFT,
                proposal=None,
                cancelled=False,
                reason="left_pinch_started",
                left_ratio=left_ratio,
                right_ratio=right_ratio,
                target_locked=True,
                latched_target=self._latched_target,
                movement_from_origin=0.0,
            )

        if right_tag == "enter" and not left_pinched:
            self._active_button = ClickButton.RIGHT
            self._origin_epoch = epoch
            self._start_sequence = sequence
            self._started_at_s = timestamp_s
            self._origin_xy = (raw_x, raw_y)
            self._latched_target = (raw_x, raw_y)
            self._invalidated_reason = None
            return ClickCycleResult(
                active_button=ClickButton.RIGHT,
                proposal=None,
                cancelled=False,
                reason="right_pinch_started",
                left_ratio=left_ratio,
                right_ratio=right_ratio,
                target_locked=True,
                latched_target=self._latched_target,
                movement_from_origin=0.0,
            )

        return ClickCycleResult(
            active_button=None,
            proposal=None,
            cancelled=False,
            reason="idle",
            left_ratio=left_ratio,
            right_ratio=right_ratio,
            target_locked=False,
            latched_target=None,
            movement_from_origin=0.0,
        )
