"""Deterministic nearest-neighbour static-pose matcher & dwell gate (Part 12.4).

Design rules:
- Pure Python + NumPy module (no Qt, OpenCV, MediaPipe, or OS-input imports).
- Uses ``aeris_pose_v1`` scale-invariant features from ``pose_features.py``.
- Rejects weak matches (``distance > distance_threshold``), ambiguous matches
  (``runner_up_distance - nearest_distance < ambiguity_margin``), negative
  poses (``rest``, ``neutral``, etc.), invalid/mismatched features, and
  reserved poses (**pointing**, **two-finger scroll**, **open-palm pause**).
- Never presents distances or margins as calibrated probabilities
  (``score_is_probability = False``).
- ``CustomPoseDetector`` enforces active state, lock validity, allowed modes,
  matching epoch, non-training mode, stable dwell, and neutral rearm so a
  continuous held pose cannot fire repeated commands.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from aeris.control.gestures import classify_pointing_pose
from aeris.control.pose_features import (
    FEATURE_DIM,
    FEATURE_SCHEMA_VERSION,
    PoseFeatureVector,
    extract_pose_features,
)
from aeris.control.scroll_pause import (
    classify_open_palm_pose,
    classify_two_finger_scroll_pose,
)
from aeris.control.session import SessionMode, SessionState
from aeris.services.gesture_bindings import GestureBindingRegistry

NO_GESTURE_LABEL = "no_gesture"

# Starting trial thresholds in palm-width-normalized 80-dim feature space.
DEFAULT_DISTANCE_THRESHOLD = 1.20
DEFAULT_AMBIGUITY_MARGIN = 0.25
DEFAULT_CUSTOM_DWELL_S = 0.35
DEFAULT_REARM_NEUTRAL_S = 0.15


@dataclass(frozen=True)
class TrainedPoseModel:
    """Immutable nearest-neighbour reference model trained on train sessions only."""

    profile_id: str
    schema_version: str
    mirror_x: bool
    train_sessions: tuple[str, ...]
    vectors: tuple[tuple[float, ...], ...]
    labels: tuple[str, ...]
    positive_labels: frozenset[str]
    negative_labels: frozenset[str]
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD
    ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN
    score_is_probability: bool = False  # explicitly uncalibrated distance metric

    def matrix(self) -> np.ndarray:
        if not self.vectors:
            return np.empty((0, FEATURE_DIM), dtype=np.float64)
        return np.asarray(self.vectors, dtype=np.float64)


@dataclass(frozen=True)
class CustomPoseMatch:
    """Single-frame classification result (never a calibrated probability)."""

    label: str
    accepted: bool
    nearest_label: str | None
    nearest_distance: float | None
    runner_up_label: str | None
    runner_up_distance: float | None
    margin: float | None
    reason: str
    score_is_probability: bool = False


@dataclass(frozen=True)
class CustomPoseStepResult:
    """Stateful dwell + rearm step output for one source frame."""

    match: CustomPoseMatch
    triggered: bool
    triggered_label: str | None
    triggered_action_id: str | None
    dwell_progress: float
    armed: bool
    reason: str


def check_reserved_pose(
    hand: object | None,
    *,
    frame_width: float = 1.0,
    frame_height: float = 1.0,
) -> str | None:
    """Return reserved pose name if hand matches a protected core gesture."""
    is_point, _ = classify_pointing_pose(
        hand, frame_width=frame_width, frame_height=frame_height
    )
    if is_point:
        return "pointing"
    is_scroll, _ = classify_two_finger_scroll_pose(
        hand, frame_width=frame_width, frame_height=frame_height
    )
    if is_scroll:
        return "two_finger_scroll"
    is_palm, _ = classify_open_palm_pose(
        hand, frame_width=frame_width, frame_height=frame_height
    )
    if is_palm:
        return "open_palm_pause"
    return None


def _reject(
    reason: str,
    *,
    nearest_label: str | None = None,
    nearest_distance: float | None = None,
    runner_up_label: str | None = None,
    runner_up_distance: float | None = None,
    margin: float | None = None,
) -> CustomPoseMatch:
    return CustomPoseMatch(
        label=NO_GESTURE_LABEL,
        accepted=False,
        nearest_label=nearest_label,
        nearest_distance=nearest_distance,
        runner_up_label=runner_up_label,
        runner_up_distance=runner_up_distance,
        margin=margin,
        reason=reason,
        score_is_probability=False,
    )


def match_pose_vector(
    model: TrainedPoseModel,
    features: PoseFeatureVector | None,
) -> CustomPoseMatch:
    """Classify one ``PoseFeatureVector`` via nearest-neighbour L2 distance."""
    if features is None:
        return _reject("invalid_features")
    if features.schema_version != model.schema_version or features.schema_version != FEATURE_SCHEMA_VERSION:
        return _reject("schema_mismatch")
    if features.mirror_x != model.mirror_x:
        return _reject("mirror_mismatch")
    if features.dim != FEATURE_DIM:
        return _reject("invalid_feature_dim")

    mat = model.matrix()
    if mat.shape[0] == 0:
        return _reject("empty_model")

    query = features.to_numpy()
    if query.shape != (FEATURE_DIM,) or not bool(np.all(np.isfinite(query))):
        return _reject("invalid_features")

    # Compute Euclidean distances and track nearest distance per distinct label.
    dists = np.linalg.norm(mat - query[None, :], axis=1)
    if not bool(np.all(np.isfinite(dists))):
        return _reject("non_finite_distance")

    best_by_label: dict[str, float] = {}
    for lbl, d_raw in zip(model.labels, dists.tolist()):
        d = float(d_raw)
        if lbl not in best_by_label or d < best_by_label[lbl]:
            best_by_label[lbl] = d

    ranked = sorted(best_by_label.items(), key=lambda item: (item[1], item[0]))
    nearest_lbl, nearest_dist = ranked[0]
    runner_lbl: str | None = None
    runner_dist: float | None = None
    margin: float | None = None
    if len(ranked) >= 2:
        runner_lbl, runner_dist = ranked[1]
        margin = float(runner_dist - nearest_dist)

    if nearest_dist > model.distance_threshold:
        return _reject(
            "distance_too_large",
            nearest_label=nearest_lbl,
            nearest_distance=nearest_dist,
            runner_up_label=runner_lbl,
            runner_up_distance=runner_dist,
            margin=margin,
        )

    if margin is not None and margin < model.ambiguity_margin:
        return _reject(
            "ambiguous_margin",
            nearest_label=nearest_lbl,
            nearest_distance=nearest_dist,
            runner_up_label=runner_lbl,
            runner_up_distance=runner_dist,
            margin=margin,
        )

    if nearest_lbl.lower() in model.negative_labels:
        return _reject(
            "negative_pose_match",
            nearest_label=nearest_lbl,
            nearest_distance=nearest_dist,
            runner_up_label=runner_lbl,
            runner_up_distance=runner_dist,
            margin=margin,
        )

    return CustomPoseMatch(
        label=nearest_lbl,
        accepted=True,
        nearest_label=nearest_lbl,
        nearest_distance=nearest_dist,
        runner_up_label=runner_lbl,
        runner_up_distance=runner_dist,
        margin=margin,
        reason="matched",
        score_is_probability=False,
    )


def match_pose_hand(
    model: TrainedPoseModel,
    hand: object | None,
    *,
    frame_width: float = 1.0,
    frame_height: float = 1.0,
) -> CustomPoseMatch:
    """Protect reserved poses first, then extract features and match."""
    if hand is None:
        return _reject("invalid_features")

    reserved = check_reserved_pose(
        hand, frame_width=frame_width, frame_height=frame_height
    )
    if reserved is not None:
        return _reject(f"reserved_pose:{reserved}")

    features, reason = extract_pose_features(hand, mirror_x=model.mirror_x)
    if features is None:
        return _reject(f"invalid_features:{reason}")

    return match_pose_vector(model, features)


class CustomPoseDetector:
    """Stateful custom-pose gate enforcing dwell, neutral rearm, mode, and lock."""

    def __init__(
        self,
        model: TrainedPoseModel,
        *,
        registry: GestureBindingRegistry | None = None,
        label_to_binding_id: dict[str, str] | None = None,
        allowed_modes: frozenset[SessionMode] = frozenset(
            {SessionMode.PRACTICE, SessionMode.SLIDES, SessionMode.DRAW}
        ),
        dwell_s: float = DEFAULT_CUSTOM_DWELL_S,
        rearm_neutral_s: float = DEFAULT_REARM_NEUTRAL_S,
    ) -> None:
        if dwell_s < 0.0 or not math.isfinite(dwell_s):
            raise ValueError("dwell_s must be finite and non-negative.")
        if rearm_neutral_s < 0.0 or not math.isfinite(rearm_neutral_s):
            raise ValueError("rearm_neutral_s must be finite and non-negative.")
        self.model = model
        self.registry = registry
        self.label_to_binding_id = dict(label_to_binding_id or {})
        self.allowed_modes = frozenset(allowed_modes)
        self.dwell_s = float(dwell_s)
        self.rearm_neutral_s = float(rearm_neutral_s)

        self._active_epoch: int | None = None
        self._candidate_label: str | None = None
        self._candidate_started_s: float | None = None
        self._neutral_started_s: float | None = None
        self._armed = True

    def reset(self) -> None:
        """Clear dwell progress and wait for neutral rearm before firing again."""
        self._candidate_label = None
        self._candidate_started_s = None
        self._neutral_started_s = None
        self._armed = False

    def _reset_for_epoch(self, epoch: int) -> None:
        self._active_epoch = epoch
        self._candidate_label = None
        self._candidate_started_s = None
        self._neutral_started_s = None
        # Require neutral observation after an epoch change before firing.
        self._armed = False

    def _resolve_binding(self, label: str, mode: SessionMode) -> tuple[bool, str | None, str]:
        if self.registry is None:
            return True, None, "no_registry_direct"
        if not self.registry.can_execute_actions():
            return False, None, "training_mode_blocks_execution"
        bid = self.label_to_binding_id.get(label)
        if not bid:
            return False, None, "unbound_label"
        binding = self.registry.get(bid)
        if binding is None:
            return False, None, "binding_not_found"
        if not binding.validated or not binding.enabled:
            return False, None, "binding_disabled_or_unvalidated"
        if binding.mode is not mode:
            return False, None, "binding_wrong_mode"
        return True, binding.action_id, "ok"

    def step(
        self,
        hand: object | None,
        *,
        timestamp_s: float,
        epoch: int,
        session_state: SessionState,
        mode: SessionMode,
        lock_valid: bool,
        frame_width: float = 1.0,
        frame_height: float = 1.0,
    ) -> CustomPoseStepResult:
        if self._active_epoch is None:
            self._active_epoch = epoch
        elif epoch != self._active_epoch:
            self._reset_for_epoch(epoch)

        if not math.isfinite(timestamp_s):
            self.reset()
            return CustomPoseStepResult(
                _reject("invalid_timestamp"),
                False,
                None,
                None,
                0.0,
                self._armed,
                "invalid_timestamp",
            )

        if session_state is not SessionState.ACTIVE or not lock_valid:
            self.reset()
            return CustomPoseStepResult(
                _reject("session_inactive_or_unlocked"),
                False,
                None,
                None,
                0.0,
                self._armed,
                "session_inactive_or_unlocked",
            )

        if mode not in self.allowed_modes:
            self.reset()
            return CustomPoseStepResult(
                _reject("mode_not_allowed"),
                False,
                None,
                None,
                0.0,
                self._armed,
                "mode_not_allowed",
            )

        if self.registry is not None and not self.registry.can_execute_actions():
            self.reset()
            return CustomPoseStepResult(
                _reject("training_mode_blocks_execution"),
                False,
                None,
                None,
                0.0,
                self._armed,
                "training_mode_blocks_execution",
            )

        match = match_pose_hand(
            self.model,
            hand,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        return self._advance_state(match, timestamp_s=timestamp_s, mode=mode)

    def _advance_state(
        self,
        match: CustomPoseMatch,
        *,
        timestamp_s: float,
        mode: SessionMode,
    ) -> CustomPoseStepResult:
        if not match.accepted:
            self._candidate_label = None
            self._candidate_started_s = None
            if not self._armed:
                if self._neutral_started_s is None:
                    self._neutral_started_s = timestamp_s
                neutral_elapsed = timestamp_s - self._neutral_started_s
                if neutral_elapsed + 1e-12 >= self.rearm_neutral_s:
                    self._armed = True
                    self._neutral_started_s = None
            return CustomPoseStepResult(
                match, False, None, None, 0.0, self._armed, match.reason
            )

        # Positive pose matched.
        self._neutral_started_s = None
        if not self._armed:
            # Continuous held pose after trigger cannot fire repeatedly.
            return CustomPoseStepResult(
                match, False, None, None, 0.0, False, "waiting_neutral_rearm"
            )

        if self._candidate_label != match.label or self._candidate_started_s is None:
            self._candidate_label = match.label
            self._candidate_started_s = timestamp_s

        elapsed = max(0.0, timestamp_s - self._candidate_started_s)
        progress = 1.0 if self.dwell_s == 0.0 else min(1.0, elapsed / self.dwell_s)
        if elapsed + 1e-12 < self.dwell_s:
            return CustomPoseStepResult(
                match, False, None, None, progress, True, "dwelling"
            )

        ok, action_id, bind_reason = self._resolve_binding(match.label, mode)
        if not ok:
            return CustomPoseStepResult(
                match, False, None, None, progress, True, bind_reason
            )

        # Disarm immediately until hand returns to neutral/no-gesture.
        self._armed = False
        self._candidate_label = None
        self._candidate_started_s = None
        self._neutral_started_s = None
        return CustomPoseStepResult(
            match,
            True,
            match.label,
            action_id,
            1.0,
            False,
            "triggered",
        )
