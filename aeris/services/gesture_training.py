"""Session-isolated nearest-neighbour training & held-out evaluation (Part 12.4).

Design rules:
- Uses pure NumPy (no ``scikit-learn`` dependency required in ``.venv``).
- Trains **only** on designated ``train_samples`` from a disjoint
  ``SessionSplit``; ``test_samples`` are never added to the reference set.
- Extracts ``aeris_pose_v1`` features using a single recorded ``mirror_x``
  preference and skips/counts any invalid or degenerate samples honestly.
- Reports actual held-out confusion counts (never fabricated accuracy).
- Threshold tuning uses provided calibration samples only, leaving held-out
  test splits untouched.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from aeris.control.custom_pose import (
    DEFAULT_AMBIGUITY_MARGIN,
    DEFAULT_DISTANCE_THRESHOLD,
    NO_GESTURE_LABEL,
    TrainedPoseModel,
    match_pose_vector,
)
from aeris.control.pose_features import (
    FEATURE_SCHEMA_VERSION,
    PoseFeatureVector,
    extract_pose_features,
)
from aeris.services.sample_capture import (
    NEGATIVE_LABELS,
    LandmarkSample,
    SessionSplit,
)


@dataclass(frozen=True)
class TrainingReport:
    """Honest summary of reference-model construction."""

    ok: bool
    model: TrainedPoseModel | None
    reason: str
    accepted_train: int
    skipped_invalid_train: int
    positive_labels: tuple[str, ...]
    negative_labels_present: tuple[str, ...]


@dataclass(frozen=True)
class EvaluationReport:
    """Actual held-out confusion counts and rejection breakdown."""

    total_test: int
    skipped_invalid_test: int
    correct_positive: int
    correct_negative_rejected: int
    ambiguous_rejected: int
    distance_rejected: int
    false_positives: int
    false_negatives: int
    confusion_counts: dict[tuple[str, str], int]
    score_is_probability: bool = False


def train_nearest_neighbour_model(
    split: SessionSplit,
    *,
    mirror_x: bool = False,
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD,
    ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN,
    extra_negative_labels: frozenset[str] = frozenset(),
) -> TrainingReport:
    """Build a ``TrainedPoseModel`` strictly from ``split.train_samples``."""
    if not split.train_sessions or not split.test_sessions:
        return TrainingReport(False, None, "missing_train_or_test_sessions", 0, 0, (), ())
    if set(split.train_sessions) & set(split.test_sessions):
        return TrainingReport(False, None, "overlapping_sessions", 0, 0, (), ())
    if distance_threshold <= 0.0 or not math.isfinite(distance_threshold):
        return TrainingReport(False, None, "invalid_distance_threshold", 0, 0, (), ())
    if ambiguity_margin < 0.0 or not math.isfinite(ambiguity_margin):
        return TrainingReport(False, None, "invalid_ambiguity_margin", 0, 0, (), ())

    neg_vocab = frozenset(lbl.lower() for lbl in (NEGATIVE_LABELS | extra_negative_labels))
    vectors: list[tuple[float, ...]] = []
    labels: list[str] = []
    pos_set: set[str] = set()
    neg_seen: set[str] = set()
    skipped = 0

    for sample in split.train_samples:
        if sample.profile_id != split.profile_id or sample.session_id not in split.train_sessions:
            return TrainingReport(False, None, "session_or_profile_leakage", 0, skipped, (), ())
        feat, _reason = extract_pose_features(sample.landmarks, mirror_x=mirror_x)
        if feat is None:
            skipped += 1
            continue
        vectors.append(feat.values)
        labels.append(sample.label)
        if sample.label.lower() in neg_vocab:
            neg_seen.add(sample.label)
        else:
            pos_set.add(sample.label)

    if not vectors:
        return TrainingReport(False, None, "no_valid_train_samples", 0, skipped, (), ())

    model = TrainedPoseModel(
        profile_id=split.profile_id,
        schema_version=FEATURE_SCHEMA_VERSION,
        mirror_x=bool(mirror_x),
        train_sessions=tuple(split.train_sessions),
        vectors=tuple(vectors),
        labels=tuple(labels),
        positive_labels=frozenset(pos_set),
        negative_labels=neg_vocab,
        distance_threshold=float(distance_threshold),
        ambiguity_margin=float(ambiguity_margin),
        score_is_probability=False,
    )
    return TrainingReport(
        ok=True,
        model=model,
        reason="ok",
        accepted_train=len(vectors),
        skipped_invalid_train=skipped,
        positive_labels=tuple(sorted(pos_set)),
        negative_labels_present=tuple(sorted(neg_seen)),
    )


def tune_thresholds_from_calibration(
    model: TrainedPoseModel,
    calibration_samples: tuple[LandmarkSample, ...],
    *,
    distance_quantile: float = 0.95,
    slack_factor: float = 1.15,
    min_ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN,
) -> tuple[TrainedPoseModel, dict[str, float | int]]:
    """Suggest distance threshold and margin using calibration samples only.

    Uses positive calibration distances to the matching class (never test data).
    """
    if not (0.0 < distance_quantile <= 1.0):
        raise ValueError("distance_quantile must be in (0, 1].")
    if slack_factor < 1.0 or not math.isfinite(slack_factor):
        raise ValueError("slack_factor must be finite and >= 1.0.")

    pos_dists: list[float] = []
    pos_margins: list[float] = []
    skipped = 0
    for sample in calibration_samples:
        if sample.label.lower() in model.negative_labels:
            continue
        feat, _ = extract_pose_features(sample.landmarks, mirror_x=model.mirror_x)
        if feat is None:
            skipped += 1
            continue
        match = match_pose_vector(
            replace(model, distance_threshold=float("inf"), ambiguity_margin=0.0),
            feat,
        )
        if match.nearest_label == sample.label and match.nearest_distance is not None:
            pos_dists.append(match.nearest_distance)
            if match.margin is not None:
                pos_margins.append(match.margin)

    if not pos_dists:
        return model, {"calibration_positives": 0, "skipped_invalid": skipped}

    raw_q = float(np.quantile(np.asarray(pos_dists, dtype=np.float64), distance_quantile))
    tuned_dist = max(0.20, raw_q * slack_factor)
    tuned_margin = float(min_ambiguity_margin)
    if pos_margins:
        # Keep margin conservative relative to observed positive separations.
        q10_margin = float(np.quantile(np.asarray(pos_margins, dtype=np.float64), 0.10))
        tuned_margin = max(0.05, min(float(min_ambiguity_margin), q10_margin * 0.5))

    tuned = replace(
        model,
        distance_threshold=tuned_dist,
        ambiguity_margin=tuned_margin,
    )
    return tuned, {
        "calibration_positives": len(pos_dists),
        "skipped_invalid": skipped,
        "distance_threshold": tuned_dist,
        "ambiguity_margin": tuned_margin,
    }


def evaluate_held_out(
    model: TrainedPoseModel,
    test_samples: tuple[LandmarkSample, ...],
) -> EvaluationReport:
    """Evaluate ``model`` on held-out test samples returning raw confusion counts."""
    confusion: dict[tuple[str, str], int] = {}
    skipped = 0
    correct_pos = 0
    correct_neg = 0
    ambiguous = 0
    dist_rej = 0
    false_pos = 0
    false_neg = 0

    for sample in test_samples:
        feat: PoseFeatureVector | None
        feat, _ = extract_pose_features(sample.landmarks, mirror_x=model.mirror_x)
        if feat is None:
            skipped += 1
            key = (sample.label, NO_GESTURE_LABEL)
            confusion[key] = confusion.get(key, 0) + 1
            continue

        result = match_pose_vector(model, feat)
        predicted = result.label
        key = (sample.label, predicted)
        confusion[key] = confusion.get(key, 0) + 1

        if result.reason == "ambiguous_margin":
            ambiguous += 1
        elif result.reason == "distance_too_large":
            dist_rej += 1

        is_true_neg = sample.label.lower() in model.negative_labels
        if is_true_neg:
            if not result.accepted:
                correct_neg += 1
            else:
                false_pos += 1
        else:
            if result.accepted and predicted == sample.label:
                correct_pos += 1
            elif not result.accepted:
                false_neg += 1
            else:
                false_pos += 1

    return EvaluationReport(
        total_test=len(test_samples),
        skipped_invalid_test=skipped,
        correct_positive=correct_pos,
        correct_negative_rejected=correct_neg,
        ambiguous_rejected=ambiguous,
        distance_rejected=dist_rej,
        false_positives=false_pos,
        false_negatives=false_neg,
        confusion_counts=confusion,
        score_is_probability=False,
    )
