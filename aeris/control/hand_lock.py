"""Wrist-to-marker scoring in unmirrored source analysis pixels (Part 5.2).

Calibration hypotheses (starting trial values only — not universal constants):
- ``DEFAULT_MIN_PALM_WIDTH_PX = 18.0``: minimum distance between landmarks
  5 (index MCP) and 17 (pinky MCP) required for a reliable ratio estimate.
- ``DEFAULT_MAX_WRIST_SCORE = 1.15``: maximum accepted ``distance / palm_width``
  ratio before a candidate wrist is rejected as too far from the marker.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from aeris.control.session import SessionState
from aeris.vision.coordinates import (
    AnalysisPixel,
    normalized_to_analysis_pixel,
    pixel_distance,
)
from aeris.vision.types import (
    LANDMARKS_PER_HAND,
    HandObservation,
    MarkerObservation,
)

WRIST_LANDMARK_INDEX = 0
INDEX_MCP_INDEX = 5
PINKY_MCP_INDEX = 17

PRIMARY_CONTROL_MARKER_ID = 7
SECONDARY_CONTROL_MARKER_ID = 23

DEFAULT_MIN_PALM_WIDTH_PX = 18.0
DEFAULT_MAX_WRIST_SCORE = 1.15
DEFAULT_MIN_SCORE_MARGIN = 0.20
DEFAULT_CONTINUITY_WEIGHT = 0.25
DEFAULT_SLEEVE_BONUS_MAX = 0.15
DEFAULT_MAX_CONTINUITY_JUMP_RATIO = 1.50
DEFAULT_ACQUIRE_HOLD_S = 0.400
DEFAULT_LOCK_STALE_TIMEOUT_S = 0.500


@dataclass(frozen=True)
class WristScoreResult:
    """Immutable wrist-to-marker association score for one hand candidate."""

    accepted: bool
    score: float | None
    distance_px: float | None
    palm_width_px: float | None
    reason: str


def _in_frame(pt: AnalysisPixel, width: float, height: float) -> bool:
    return 0.0 <= pt.x <= width and 0.0 <= pt.y <= height


def score_wrist_to_marker(
    hand: HandObservation | None,
    marker: MarkerObservation | None,
    frame_width: float,
    frame_height: float,
    min_palm_width_px: float = DEFAULT_MIN_PALM_WIDTH_PX,
    max_score: float = DEFAULT_MAX_WRIST_SCORE,
) -> WristScoreResult:
    """Score Euclidean distance(marker_center, wrist_0) / distance(lm_5, lm_17).

    Operates strictly in unmirrored source analysis pixel space and rejects
    missing, non-finite, out-of-frame, zero/tiny palm-width, and implausible
    candidates.
    """
    if marker is None:
        return WristScoreResult(False, None, None, None, reason="missing_marker")
    if hand is None or len(hand.landmarks) != LANDMARKS_PER_HAND:
        return WristScoreResult(False, None, None, None, reason="missing_hand")

    if (
        not isinstance(frame_width, (int, float))
        or not isinstance(frame_height, (int, float))
        or not math.isfinite(frame_width)
        or not math.isfinite(frame_height)
        or frame_width <= 0.0
        or frame_height <= 0.0
    ):
        return WristScoreResult(False, None, None, None, reason="invalid_frame_dimensions")

    fw = float(frame_width)
    fh = float(frame_height)

    try:
        wrist_px = normalized_to_analysis_pixel(
            hand.landmarks[WRIST_LANDMARK_INDEX].x,
            hand.landmarks[WRIST_LANDMARK_INDEX].y,
            fw,
            fh,
        )
        index_mcp_px = normalized_to_analysis_pixel(
            hand.landmarks[INDEX_MCP_INDEX].x,
            hand.landmarks[INDEX_MCP_INDEX].y,
            fw,
            fh,
        )
        pinky_mcp_px = normalized_to_analysis_pixel(
            hand.landmarks[PINKY_MCP_INDEX].x,
            hand.landmarks[PINKY_MCP_INDEX].y,
            fw,
            fh,
        )
    except ValueError:
        return WristScoreResult(False, None, None, None, reason="non_finite_point")

    if not (math.isfinite(marker.center_x) and math.isfinite(marker.center_y)):
        return WristScoreResult(False, None, None, None, reason="non_finite_point")

    marker_px = AnalysisPixel(float(marker.center_x), float(marker.center_y))
    if not (_in_frame(wrist_px, fw, fh) and _in_frame(marker_px, fw, fh)):
        return WristScoreResult(False, None, None, None, reason="out_of_frame")

    palm_width_px = pixel_distance(index_mcp_px, pinky_mcp_px)
    if not math.isfinite(palm_width_px) or palm_width_px <= 0.0 or palm_width_px < min_palm_width_px:
        return WristScoreResult(
            False,
            None,
            None,
            palm_width_px if math.isfinite(palm_width_px) else None,
            reason="palm_width_too_small",
        )

    distance_px = pixel_distance(marker_px, wrist_px)
    score = distance_px / palm_width_px
    if score > max_score:
        return WristScoreResult(
            False,
            score,
            distance_px,
            palm_width_px,
            reason="score_above_threshold",
        )

    return WristScoreResult(True, score, distance_px, palm_width_px, reason="ok")


def score_hands_against_marker(
    hands: Sequence[HandObservation],
    marker: MarkerObservation | None,
    frame_width: float,
    frame_height: float,
    min_palm_width_px: float = DEFAULT_MIN_PALM_WIDTH_PX,
    max_score: float = DEFAULT_MAX_WRIST_SCORE,
) -> tuple[WristScoreResult, ...]:
    """Deterministically score each hand candidate against ``marker``."""
    return tuple(
        score_wrist_to_marker(
            hand=hand,
            marker=marker,
            frame_width=frame_width,
            frame_height=frame_height,
            min_palm_width_px=min_palm_width_px,
            max_score=max_score,
        )
        for hand in hands
    )


class AssociationStatus(str, Enum):
    """Explicit outcome of single-hand ID 07 marker-to-hand association."""

    MATCHED = "matched"
    NO_MARKER = "no_marker"
    DUPLICATE_MARKER = "duplicate_marker"
    NO_CANDIDATE = "no_candidate"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True)
class CandidateEvaluation:
    """Detailed score breakdown for one hand candidate (lower combined_score wins)."""

    hand_index: int
    wrist_score: WristScoreResult
    continuity_cost: float
    sleeve_bonus: float
    combined_score: float | None


@dataclass(frozen=True)
class AssociationResult:
    """Fail-closed association result with explicit reason codes for preview."""

    status: AssociationStatus
    selected_hand: HandObservation | None
    selected_index: int | None
    marker: MarkerObservation | None
    candidates: tuple[CandidateEvaluation, ...]
    margin: float | None
    reason: str
    allow_action: bool


def select_control_hand(
    hands: Sequence[HandObservation],
    markers: Sequence[MarkerObservation],
    frame_width: float,
    frame_height: float,
    *,
    target_marker_id: int = PRIMARY_CONTROL_MARKER_ID,
    previous_wrist_px: AnalysisPixel | None = None,
    sleeve_scores: Sequence[float] | None = None,
    min_palm_width_px: float = DEFAULT_MIN_PALM_WIDTH_PX,
    max_wrist_score: float = DEFAULT_MAX_WRIST_SCORE,
    min_margin: float = DEFAULT_MIN_SCORE_MARGIN,
    continuity_weight: float = DEFAULT_CONTINUITY_WEIGHT,
    sleeve_bonus_max: float = DEFAULT_SLEEVE_BONUS_MAX,
    max_continuity_jump_ratio: float = DEFAULT_MAX_CONTINUITY_JUMP_RATIO,
) -> AssociationResult:
    """Select exactly one hand matching ``target_marker_id`` (fail-closed).

    Never breaks ties by list index, never lets sleeve colour substitute for
    the wrist tag, and rejects ambiguous margins or continuity jumps.
    """
    matching_markers = [m for m in markers if m.marker_id == target_marker_id]
    if len(matching_markers) == 0:
        return AssociationResult(
            status=AssociationStatus.NO_MARKER,
            selected_hand=None,
            selected_index=None,
            marker=None,
            candidates=(),
            margin=None,
            reason=f"marker_id_{target_marker_id}_missing",
            allow_action=False,
        )
    if len(matching_markers) > 1:
        return AssociationResult(
            status=AssociationStatus.DUPLICATE_MARKER,
            selected_hand=None,
            selected_index=None,
            marker=None,
            candidates=(),
            margin=None,
            reason=f"duplicate_marker_id_{target_marker_id}",
            allow_action=False,
        )

    target_marker = matching_markers[0]
    evaluations: list[CandidateEvaluation] = []
    valid: list[CandidateEvaluation] = []

    for idx, hand in enumerate(hands):
        ws = score_wrist_to_marker(
            hand=hand,
            marker=target_marker,
            frame_width=frame_width,
            frame_height=frame_height,
            min_palm_width_px=min_palm_width_px,
            max_score=max_wrist_score,
        )
        if not ws.accepted or ws.score is None or ws.palm_width_px is None:
            evaluations.append(
                CandidateEvaluation(
                    hand_index=idx,
                    wrist_score=ws,
                    continuity_cost=0.0,
                    sleeve_bonus=0.0,
                    combined_score=None,
                )
            )
            continue

        cont_cost = 0.0
        if previous_wrist_px is not None:
            wrist_px = normalized_to_analysis_pixel(
                hand.landmarks[WRIST_LANDMARK_INDEX].x,
                hand.landmarks[WRIST_LANDMARK_INDEX].y,
                frame_width,
                frame_height,
            )
            cont_cost = pixel_distance(wrist_px, previous_wrist_px) / ws.palm_width_px

        bonus = 0.0
        if sleeve_scores is not None and idx < len(sleeve_scores):
            raw_s = float(sleeve_scores[idx])
            if math.isfinite(raw_s):
                bonus = min(sleeve_bonus_max, max(0.0, raw_s) * sleeve_bonus_max)

        combined = max(0.0, ws.score + continuity_weight * cont_cost - bonus)
        ev = CandidateEvaluation(
            hand_index=idx,
            wrist_score=ws,
            continuity_cost=cont_cost,
            sleeve_bonus=bonus,
            combined_score=combined,
        )
        evaluations.append(ev)
        valid.append(ev)

    if not valid:
        return AssociationResult(
            status=AssociationStatus.NO_CANDIDATE,
            selected_hand=None,
            selected_index=None,
            marker=target_marker,
            candidates=tuple(evaluations),
            margin=None,
            reason="no_valid_hand_near_marker",
            allow_action=False,
        )

    valid.sort(key=lambda item: item.combined_score if item.combined_score is not None else float("inf"))
    best = valid[0]
    margin: float | None = None
    if len(valid) >= 2:
        second = valid[1]
        assert best.combined_score is not None and second.combined_score is not None
        margin = second.combined_score - best.combined_score
        if margin < min_margin:
            return AssociationResult(
                status=AssociationStatus.AMBIGUOUS,
                selected_hand=None,
                selected_index=None,
                marker=target_marker,
                candidates=tuple(evaluations),
                margin=margin,
                reason="insufficient_margin",
                allow_action=False,
            )

    if previous_wrist_px is not None and best.continuity_cost > max_continuity_jump_ratio:
        return AssociationResult(
            status=AssociationStatus.AMBIGUOUS,
            selected_hand=None,
            selected_index=None,
            marker=target_marker,
            candidates=tuple(evaluations),
            margin=margin,
            reason="continuity_conflict",
            allow_action=False,
        )

    return AssociationResult(
        status=AssociationStatus.MATCHED,
        selected_hand=hands[best.hand_index],
        selected_index=best.hand_index,
        marker=target_marker,
        candidates=tuple(evaluations),
        margin=margin,
        reason="ok",
        allow_action=True,
    )


@dataclass(frozen=True)
class LockSnapshot:
    """Immutable snapshot of the temporal control-hand lock state."""

    state: SessionState
    epoch: int
    selected_hand: HandObservation | None
    selected_wrist_px: AnalysisPixel | None
    marker_id: int | None
    pending_gesture_reset: bool
    reason: str


class HandLockTracker:
    """Temporal stability tracker requiring uninterrupted match before Ready.

    Never transitions directly to ``ACTIVE`` on acquisition or recovery.
    Clears the selected hand and resets pending gestures immediately on any
    lost, ambiguous, duplicate, or stale frame.
    """

    def __init__(
        self,
        initial_epoch: int = 0,
        acquire_hold_s: float = DEFAULT_ACQUIRE_HOLD_S,
        stale_timeout_s: float = DEFAULT_LOCK_STALE_TIMEOUT_S,
    ) -> None:
        if acquire_hold_s < 0.0:
            raise ValueError("acquire_hold_s must be non-negative.")
        if stale_timeout_s <= 0.0:
            raise ValueError("stale_timeout_s must be positive.")
        self.acquire_hold_s = float(acquire_hold_s)
        self.stale_timeout_s = float(stale_timeout_s)

        self._epoch = initial_epoch
        self._state: SessionState = SessionState.PAUSED
        self._acquire_started_s: float | None = None
        self._last_seen_s: float | None = None
        self._last_sequence: int | None = None
        self._last_wrist_px: AnalysisPixel | None = None
        self._selected_hand: HandObservation | None = None
        self._marker_id: int | None = None
        self._pending_gesture_reset = False
        self._reason = "paused"
        self.transitions: list[SessionState] = [SessionState.PAUSED]

    @property
    def last_wrist_px(self) -> AnalysisPixel | None:
        return self._last_wrist_px

    @property
    def epoch(self) -> int:
        return self._epoch

    def _set_state(self, new_state: SessionState) -> None:
        if new_state is not self._state:
            self._state = new_state
            self.transitions.append(new_state)

    def _snapshot(self) -> LockSnapshot:
        return LockSnapshot(
            state=self._state,
            epoch=self._epoch,
            selected_hand=self._selected_hand,
            selected_wrist_px=self._last_wrist_px,
            marker_id=self._marker_id,
            pending_gesture_reset=self._pending_gesture_reset,
            reason=self._reason,
        )

    def begin_searching(self, epoch: int | None = None) -> LockSnapshot:
        """Deliberately move from Paused to Searching and clear history."""
        if epoch is not None:
            self._epoch = epoch
        self._acquire_started_s = None
        self._last_seen_s = None
        self._last_sequence = None
        self._last_wrist_px = None
        self._selected_hand = None
        self._marker_id = None
        self._pending_gesture_reset = True
        self._reason = "searching"
        self._set_state(SessionState.SEARCHING)
        return self._snapshot()

    def reset(self, epoch: int | None = None, paused: bool = True) -> LockSnapshot:
        """Reset all lock history on epoch, mode, or profile change."""
        if epoch is not None:
            self._epoch = epoch
        self._acquire_started_s = None
        self._last_seen_s = None
        self._last_sequence = None
        self._last_wrist_px = None
        self._selected_hand = None
        self._marker_id = None
        self._pending_gesture_reset = True
        if paused:
            self._reason = "reset_paused"
            self._set_state(SessionState.PAUSED)
        else:
            self._reason = "reset_searching"
            self._set_state(SessionState.SEARCHING)
        return self._snapshot()

    def _invalidate(self, reason: str) -> LockSnapshot:
        was_ready = self._state is SessionState.READY
        self._acquire_started_s = None
        self._last_wrist_px = None
        self._selected_hand = None
        self._marker_id = None
        self._pending_gesture_reset = True
        self._reason = reason
        self._set_state(SessionState.LOST if was_ready else SessionState.SEARCHING)
        return self._snapshot()

    def update(
        self,
        association: AssociationResult,
        epoch: int,
        sequence: int,
        timestamp_s: float,
        frame_width: float,
        frame_height: float,
    ) -> LockSnapshot:
        """Advance temporal lock state from one matched-frame association."""
        if epoch != self._epoch:
            return self._snapshot()
        if self._state is SessionState.PAUSED:
            return self._snapshot()
        if self._last_sequence is not None and sequence <= self._last_sequence:
            return self._snapshot()

        if (
            self._last_seen_s is not None
            and (timestamp_s - self._last_seen_s) > self.stale_timeout_s
        ):
            self._last_sequence = sequence
            self._last_seen_s = timestamp_s
            return self._invalidate("stale_frame")

        self._last_sequence = sequence
        self._last_seen_s = timestamp_s

        if (
            association.status is not AssociationStatus.MATCHED
            or association.selected_hand is None
            or association.marker is None
        ):
            return self._invalidate(association.reason)

        wrist_lm = association.selected_hand.landmarks[WRIST_LANDMARK_INDEX]
        wrist_px = normalized_to_analysis_pixel(
            wrist_lm.x, wrist_lm.y, frame_width, frame_height
        )

        # If recovering from Lost, require a fresh acquisition hold in Searching first.
        if self._state is SessionState.LOST:
            self._set_state(SessionState.SEARCHING)
            self._acquire_started_s = timestamp_s
            self._last_wrist_px = wrist_px
            self._selected_hand = None
            self._marker_id = None
            self._pending_gesture_reset = True
            self._reason = "acquiring"
            return self._snapshot()

        if self._acquire_started_s is None:
            self._acquire_started_s = timestamp_s
            self._last_wrist_px = wrist_px
            self._selected_hand = None
            self._marker_id = None
            self._pending_gesture_reset = False
            self._reason = "acquiring"
            return self._snapshot()

        self._last_wrist_px = wrist_px
        elapsed = timestamp_s - self._acquire_started_s
        if elapsed + 1e-9 >= self.acquire_hold_s:
            self._selected_hand = association.selected_hand
            self._marker_id = association.marker.marker_id
            self._pending_gesture_reset = False
            self._reason = "ready_locked"
            self._set_state(SessionState.READY)
        else:
            self._selected_hand = None
            self._marker_id = None
            self._pending_gesture_reset = False
            self._reason = "acquiring"

        return self._snapshot()


@dataclass(frozen=True)
class TwoHandAssociationResult:
    """Simultaneous unambiguous association for markers ID 07 and ID 23."""

    accepted: bool
    primary: AssociationResult
    secondary: AssociationResult
    wrist_07_px: AnalysisPixel | None
    wrist_23_px: AnalysisPixel | None
    distance_px: float | None
    reason: str


def select_two_control_hands(
    hands: Sequence[HandObservation],
    markers: Sequence[MarkerObservation],
    frame_width: float,
    frame_height: float,
    *,
    primary_marker_id: int = PRIMARY_CONTROL_MARKER_ID,
    secondary_marker_id: int = SECONDARY_CONTROL_MARKER_ID,
    min_palm_width_px: float = DEFAULT_MIN_PALM_WIDTH_PX,
    max_wrist_score: float = DEFAULT_MAX_WRIST_SCORE,
    min_margin: float = DEFAULT_MIN_SCORE_MARGIN,
) -> TwoHandAssociationResult:
    """Match ID 07 and ID 23 unambiguously to two DISTINCT valid wrists."""
    res_p = select_control_hand(
        hands,
        markers,
        frame_width,
        frame_height,
        target_marker_id=primary_marker_id,
        min_palm_width_px=min_palm_width_px,
        max_wrist_score=max_wrist_score,
        min_margin=min_margin,
    )
    res_s = select_control_hand(
        hands,
        markers,
        frame_width,
        frame_height,
        target_marker_id=secondary_marker_id,
        min_palm_width_px=min_palm_width_px,
        max_wrist_score=max_wrist_score,
        min_margin=min_margin,
    )
    if res_p.status is not AssociationStatus.MATCHED or res_p.selected_index is None or res_p.selected_hand is None:
        return TwoHandAssociationResult(False, res_p, res_s, None, None, None, res_p.reason)
    if res_s.status is not AssociationStatus.MATCHED or res_s.selected_index is None or res_s.selected_hand is None:
        return TwoHandAssociationResult(False, res_p, res_s, None, None, None, res_s.reason)

    if res_p.selected_index == res_s.selected_index:
        return TwoHandAssociationResult(
            False, res_p, res_s, None, None, None, "same_wrist_for_both_markers"
        )

    w_p = normalized_to_analysis_pixel(
        res_p.selected_hand.landmarks[WRIST_LANDMARK_INDEX].x,
        res_p.selected_hand.landmarks[WRIST_LANDMARK_INDEX].y,
        frame_width,
        frame_height,
    )
    w_s = normalized_to_analysis_pixel(
        res_s.selected_hand.landmarks[WRIST_LANDMARK_INDEX].x,
        res_s.selected_hand.landmarks[WRIST_LANDMARK_INDEX].y,
        frame_width,
        frame_height,
    )
    dist = pixel_distance(w_p, w_s)
    if not math.isfinite(dist):
        return TwoHandAssociationResult(False, res_p, res_s, None, None, None, "non_finite_distance")
    return TwoHandAssociationResult(True, res_p, res_s, w_p, w_s, dist, "ok")
