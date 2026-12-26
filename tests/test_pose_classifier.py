"""Deterministic tests for AERIS Phase 12 Part 12.4: pose classifier & matcher."""

from __future__ import annotations

import math
import sys

import numpy as np

from aeris.control.custom_pose import (
    NO_GESTURE_LABEL,
    CustomPoseDetector,
    TrainedPoseModel,
    match_pose_hand,
    match_pose_vector,
)
from aeris.control.pose_features import FEATURE_DIM, FEATURE_SCHEMA_VERSION, PoseFeatureVector
from aeris.control.session import SessionMode, SessionState
from aeris.services.gesture_bindings import GestureBindingRegistry
from aeris.services.gesture_training import (
    evaluate_held_out,
    train_nearest_neighbour_model,
    tune_thresholds_from_calibration,
)
from aeris.services.sample_capture import SampleDatasetStore
from aeris.vision.types import HandObservation, LandmarkPoint


def _pose_three_finger(*, jitter_x: float = 0.0, jitter_y: float = 0.0, scale: float = 1.0) -> HandObservation:
    """Index + middle + ring extended, pinky curled (distinct custom pose)."""
    raw = [
        (0.50, 0.80, 0.00),  # wrist
        (0.43, 0.72, -0.01), (0.39, 0.63, -0.02), (0.36, 0.56, -0.02), (0.34, 0.50, -0.03),  # thumb
        (0.40, 0.52, 0.00), (0.39, 0.40, 0.00), (0.39, 0.30, 0.00), (0.39 + jitter_x, 0.21 + jitter_y, 0.00),  # index ext
        (0.47, 0.50, 0.00), (0.47, 0.37, 0.00), (0.47, 0.26, 0.00), (0.47, 0.17, 0.00),  # middle ext
        (0.54, 0.52, 0.00), (0.55, 0.40, 0.00), (0.55, 0.30, 0.00), (0.55, 0.22, 0.00),  # ring ext
        (0.61, 0.55, 0.00), (0.61, 0.49, 0.01), (0.60, 0.54, 0.02), (0.59, 0.60, 0.02),  # pinky curled
    ]
    return HandObservation(landmarks=tuple(LandmarkPoint(x * scale, y * scale, z * scale) for x, y, z in raw))


def _pose_rock(*, jitter_x: float = 0.0) -> HandObservation:
    """Index + pinky extended, middle + ring curled (distinct second custom pose)."""
    raw = [
        (0.50, 0.80, 0.00),
        (0.43, 0.72, -0.01), (0.39, 0.63, -0.02), (0.37, 0.57, -0.02), (0.36, 0.52, -0.03),
        (0.40, 0.52, 0.00), (0.39, 0.40, 0.00), (0.39, 0.30, 0.00), (0.39 + jitter_x, 0.21, 0.00),  # index ext
        (0.47, 0.52, 0.00), (0.47, 0.48, 0.01), (0.47, 0.55, 0.02), (0.47, 0.62, 0.02),  # middle curled
        (0.54, 0.54, 0.00), (0.54, 0.49, 0.01), (0.54, 0.56, 0.02), (0.54, 0.63, 0.02),  # ring curled
        (0.61, 0.55, 0.00), (0.62, 0.43, 0.00), (0.63, 0.33, 0.00), (0.64, 0.24, 0.00),  # pinky ext
    ]
    return HandObservation(landmarks=tuple(LandmarkPoint(x, y, z) for x, y, z in raw))


def _pose_pointing() -> HandObservation:
    """Ordinary reserved pointing pose: index extended, middle/ring/pinky curled."""
    raw = [
        (0.50, 0.80, 0.00),
        (0.43, 0.72, -0.01), (0.39, 0.64, -0.02), (0.37, 0.59, -0.02), (0.36, 0.55, -0.03),
        (0.40, 0.52, 0.00), (0.39, 0.40, 0.00), (0.39, 0.30, 0.00), (0.39, 0.21, 0.00),  # index ext
        (0.47, 0.52, 0.00), (0.47, 0.48, 0.01), (0.47, 0.55, 0.02), (0.47, 0.62, 0.02),  # middle curled
        (0.54, 0.54, 0.00), (0.54, 0.49, 0.01), (0.54, 0.56, 0.02), (0.54, 0.63, 0.02),  # ring curled
        (0.61, 0.56, 0.00), (0.61, 0.51, 0.01), (0.60, 0.58, 0.02), (0.59, 0.65, 0.02),  # pinky curled
    ]
    return HandObservation(landmarks=tuple(LandmarkPoint(x, y, z) for x, y, z in raw))


def _pose_rest_fist() -> HandObservation:
    """Closed fist / rest negative pose."""
    raw = [
        (0.50, 0.80, 0.00),
        (0.43, 0.73, -0.01), (0.41, 0.66, -0.01), (0.44, 0.61, -0.01), (0.47, 0.58, -0.01),
        (0.40, 0.56, 0.00), (0.40, 0.52, 0.01), (0.41, 0.58, 0.02), (0.42, 0.64, 0.02),
        (0.47, 0.55, 0.00), (0.47, 0.50, 0.01), (0.47, 0.57, 0.02), (0.47, 0.64, 0.02),
        (0.54, 0.56, 0.00), (0.54, 0.51, 0.01), (0.54, 0.58, 0.02), (0.54, 0.65, 0.02),
        (0.61, 0.58, 0.00), (0.61, 0.53, 0.01), (0.60, 0.60, 0.02), (0.59, 0.66, 0.02),
    ]
    return HandObservation(landmarks=tuple(LandmarkPoint(x, y, z) for x, y, z in raw))


def _pose_open_palm() -> HandObservation:
    """Reserved open-palm pause pose (all 4 fingers extended)."""
    raw = [
        (0.50, 0.80, 0.00),
        (0.42, 0.72, -0.01), (0.37, 0.63, -0.02), (0.33, 0.55, -0.02), (0.29, 0.47, -0.03),
        (0.40, 0.52, 0.00), (0.39, 0.40, 0.00), (0.39, 0.30, 0.00), (0.39, 0.21, 0.00),
        (0.47, 0.50, 0.00), (0.47, 0.37, 0.00), (0.47, 0.26, 0.00), (0.47, 0.17, 0.00),
        (0.54, 0.52, 0.00), (0.55, 0.40, 0.00), (0.55, 0.30, 0.00), (0.55, 0.22, 0.00),
        (0.61, 0.55, 0.00), (0.62, 0.43, 0.00), (0.63, 0.33, 0.00), (0.64, 0.24, 0.00),
    ]
    return HandObservation(landmarks=tuple(LandmarkPoint(x, y, z) for x, y, z in raw))


def _pose_two_finger_scroll() -> HandObservation:
    """Reserved two-finger scroll pose (index + middle extended, ring + pinky curled)."""
    raw = [
        (0.50, 0.80, 0.00),
        (0.43, 0.72, -0.01), (0.39, 0.64, -0.02), (0.37, 0.59, -0.02), (0.36, 0.55, -0.03),
        (0.40, 0.52, 0.00), (0.39, 0.40, 0.00), (0.39, 0.30, 0.00), (0.39, 0.21, 0.00),
        (0.47, 0.50, 0.00), (0.47, 0.37, 0.00), (0.47, 0.26, 0.00), (0.47, 0.17, 0.00),
        (0.54, 0.54, 0.00), (0.54, 0.49, 0.01), (0.54, 0.56, 0.02), (0.54, 0.63, 0.02),
        (0.61, 0.56, 0.00), (0.61, 0.51, 0.01), (0.60, 0.58, 0.02), (0.59, 0.65, 0.02),
    ]
    return HandObservation(landmarks=tuple(LandmarkPoint(x, y, z) for x, y, z in raw))


def _build_split() -> tuple[SampleDatasetStore, object]:
    store = SampleDatasetStore(min_sample_interval_s=0.10)
    # Train sessions
    store.start_session("p1", "tr_three", "open_canvas_pose", "ID 07", split_role="train")
    store.record_sample(_pose_three_finger(jitter_x=0.000), timestamp_s=1.0, lock_valid=True, selected_hand="ID 07")
    store.record_sample(_pose_three_finger(jitter_x=0.004, scale=0.8), timestamp_s=1.2, lock_valid=True, selected_hand="ID 07")
    store.finish_session()

    store.start_session("p1", "tr_rock", "rock_pose", "ID 07", split_role="train")
    store.record_sample(_pose_rock(jitter_x=0.0), timestamp_s=2.0, lock_valid=True, selected_hand="ID 07")
    store.finish_session()

    store.start_session("p1", "tr_rest", "rest", "ID 07", split_role="train")
    store.record_sample(_pose_rest_fist(), timestamp_s=3.0, lock_valid=True, selected_hand="ID 07")
    store.finish_session()

    # Disjoint held-out test sessions
    store.start_session("p1", "te_three", "open_canvas_pose", "ID 07", split_role="test")
    store.record_sample(_pose_three_finger(jitter_y=0.005, scale=1.3), timestamp_s=10.0, lock_valid=True, selected_hand="ID 07")
    store.finish_session()

    store.start_session("p1", "te_rock", "rock_pose", "ID 07", split_role="test")
    store.record_sample(_pose_rock(jitter_x=0.003), timestamp_s=11.0, lock_valid=True, selected_hand="ID 07")
    store.finish_session()

    store.start_session("p1", "te_rest", "rest", "ID 07", split_role="test")
    store.record_sample(_pose_rest_fist(), timestamp_s=12.0, lock_valid=True, selected_hand="ID 07")
    store.finish_session()

    split, reason = store.build_session_split(
        "p1",
        train_session_ids=("tr_three", "tr_rock", "tr_rest"),
        test_session_ids=("te_three", "te_rock", "te_rest"),
    )
    assert reason == "ok" and split is not None
    return store, split


def test_train_evaluate_held_out_and_no_probability_claim() -> None:
    had_cv2 = "cv2" in sys.modules
    _store, split = _build_split()

    report = train_nearest_neighbour_model(split, mirror_x=False)
    assert report.ok and report.model is not None
    assert report.model.score_is_probability is False
    assert report.accepted_train == 4
    assert report.skipped_invalid_train == 0
    assert report.positive_labels == ("open_canvas_pose", "rock_pose")
    assert report.negative_labels_present == ("rest",)

    eval_rep = evaluate_held_out(report.model, split.test_samples)
    assert eval_rep.score_is_probability is False
    assert eval_rep.total_test == 3
    assert eval_rep.correct_positive == 2
    assert eval_rep.correct_negative_rejected == 1
    assert eval_rep.false_positives == 0
    assert eval_rep.false_negatives == 0
    assert eval_rep.confusion_counts == {
        ("open_canvas_pose", "open_canvas_pose"): 1,
        ("rock_pose", "rock_pose"): 1,
        ("rest", NO_GESTURE_LABEL): 1,
    }
    assert ("cv2" in sys.modules) == had_cv2


def test_overlapping_ambiguous_weak_and_invalid_features_rejected() -> None:
    # Construct two nearly identical pose vectors so margin fails.
    base = np.zeros(FEATURE_DIM, dtype=np.float64)
    other = np.zeros(FEATURE_DIM, dtype=np.float64)
    other[0] = 0.10
    model = TrainedPoseModel(
        profile_id="p1",
        schema_version=FEATURE_SCHEMA_VERSION,
        mirror_x=False,
        train_sessions=("s1",),
        vectors=(tuple(base.tolist()), tuple(other.tolist())),
        labels=("pose_a", "pose_b"),
        positive_labels=frozenset({"pose_a", "pose_b"}),
        negative_labels=frozenset({"rest"}),
        distance_threshold=1.0,
        ambiguity_margin=0.25,
    )

    mid = base.copy()
    mid[0] = 0.05
    res_amb = match_pose_vector(model, PoseFeatureVector(FEATURE_SCHEMA_VERSION, tuple(mid.tolist()), 0.2, False))
    assert not res_amb.accepted
    assert res_amb.label == NO_GESTURE_LABEL
    assert res_amb.reason == "ambiguous_margin"

    far = np.full(FEATURE_DIM, 1.0, dtype=np.float64)
    res_far = match_pose_vector(model, PoseFeatureVector(FEATURE_SCHEMA_VERSION, tuple(far.tolist()), 0.2, False))
    assert not res_far.accepted
    assert res_far.label == NO_GESTURE_LABEL
    assert res_far.reason == "distance_too_large"

    # Mirror / schema / NaN / None rejected safely.
    assert match_pose_vector(model, None).reason == "invalid_features"
    assert match_pose_vector(model, PoseFeatureVector("wrong_v0", tuple(base.tolist()), 0.2, False)).reason == "schema_mismatch"
    assert match_pose_vector(model, PoseFeatureVector(FEATURE_SCHEMA_VERSION, tuple(base.tolist()), 0.2, True)).reason == "mirror_mismatch"
    bad_nan = base.copy()
    bad_nan[3] = math.nan
    assert match_pose_vector(model, PoseFeatureVector(FEATURE_SCHEMA_VERSION, tuple(bad_nan.tolist()), 0.2, False)).reason == "invalid_features"


def test_reserved_poses_never_trigger_even_if_recorded_in_model() -> None:
    # Even if a user mistakenly recorded pointing in the model, reserved guard rejects first.
    _store, split = _build_split()
    store = SampleDatasetStore(min_sample_interval_s=0.10)
    store.start_session("p1", "tr_bad_pt", "accidental_point", "ID 07", split_role="train")
    store.record_sample(_pose_pointing(), timestamp_s=1.0, lock_valid=True, selected_hand="ID 07")
    store.finish_session()
    store.start_session("p1", "te_bad_pt", "accidental_point", "ID 07", split_role="test")
    store.record_sample(_pose_pointing(), timestamp_s=2.0, lock_valid=True, selected_hand="ID 07")
    store.finish_session()
    bad_split, _ = store.build_session_split("p1", train_session_ids=("tr_bad_pt",), test_session_ids=("te_bad_pt",))
    assert bad_split is not None
    rep = train_nearest_neighbour_model(bad_split)
    assert rep.ok and rep.model is not None

    # Ordinary pointing must NOT match.
    r_pt = match_pose_hand(rep.model, _pose_pointing())
    assert not r_pt.accepted and r_pt.label == NO_GESTURE_LABEL
    assert r_pt.reason == "reserved_pose:pointing"

    # Scroll and open-palm pause must NOT match either.
    assert match_pose_hand(rep.model, _pose_two_finger_scroll()).reason == "reserved_pose:two_finger_scroll"
    assert match_pose_hand(rep.model, _pose_open_palm()).reason == "reserved_pose:open_palm_pause"

    # On the legitimate model, pointing/scroll/palm/rest are all rejected.
    legit_rep = train_nearest_neighbour_model(split)
    assert legit_rep.ok and legit_rep.model is not None
    assert match_pose_hand(legit_rep.model, _pose_pointing()).reason == "reserved_pose:pointing"
    assert match_pose_hand(legit_rep.model, _pose_rest_fist()).reason == "negative_pose_match"


def test_dwell_neutral_rearm_no_repeat_and_binding_guards() -> None:
    _store, split = _build_split()
    rep = train_nearest_neighbour_model(split)
    assert rep.ok and rep.model is not None

    tuned, stats = tune_thresholds_from_calibration(rep.model, split.train_samples)
    assert stats["calibration_positives"] == 3
    assert tuned.distance_threshold > 0.0

    registry = GestureBindingRegistry()
    add_res = registry.add_binding("Three Finger Canvas", SessionMode.PRACTICE, "open_canvas")
    assert add_res.ok and add_res.binding is not None
    bid = add_res.binding.binding_id

    det = CustomPoseDetector(
        tuned,
        registry=registry,
        label_to_binding_id={"open_canvas_pose": bid},
        dwell_s=0.30,
        rearm_neutral_s=0.15,
    )

    # 1. Training mode blocks execution.
    r_train = det.step(
        _pose_three_finger(),
        timestamp_s=1.0,
        epoch=1,
        session_state=SessionState.ACTIVE,
        mode=SessionMode.PRACTICE,
        lock_valid=True,
    )
    assert not r_train.triggered and r_train.reason == "training_mode_blocks_execution"

    # 2. Unvalidated / disabled binding blocks execution.
    registry.training_mode = False
    r_unval = det.step(
        _pose_three_finger(),
        timestamp_s=1.5,
        epoch=1,
        session_state=SessionState.ACTIVE,
        mode=SessionMode.PRACTICE,
        lock_valid=True,
    )
    # Needs neutral rearm after reset during training_mode block.
    assert not r_unval.triggered

    # Validate and enable binding, then rearm via neutral rest pose.
    assert registry.mark_validated(bid, 3).ok
    assert registry.set_enabled(bid, True).ok
    det.step(_pose_rest_fist(), timestamp_s=2.0, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.PRACTICE, lock_valid=True)
    det.step(_pose_rest_fist(), timestamp_s=2.2, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.PRACTICE, lock_valid=True)

    # 3. Ordinary pointing never triggers.
    r_pt = det.step(_pose_pointing(), timestamp_s=2.5, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.PRACTICE, lock_valid=True)
    assert not r_pt.triggered and r_pt.reason == "reserved_pose:pointing"

    # 4. Dwell before 0.30 s does not trigger; hitting 0.30 s fires ONCE.
    r_d0 = det.step(_pose_three_finger(), timestamp_s=3.00, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.PRACTICE, lock_valid=True)
    assert not r_d0.triggered and r_d0.reason == "dwelling"
    r_d1 = det.step(_pose_three_finger(), timestamp_s=3.20, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.PRACTICE, lock_valid=True)
    assert not r_d1.triggered and r_d1.reason == "dwelling"
    r_fire = det.step(_pose_three_finger(), timestamp_s=3.30, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.PRACTICE, lock_valid=True)
    assert r_fire.triggered
    assert r_fire.triggered_label == "open_canvas_pose"
    assert r_fire.triggered_action_id == "open_canvas"

    # 5. Continuing to hold the same pose CANNOT fire a second command.
    for t in (3.5, 4.0, 5.0):
        r_hold = det.step(_pose_three_finger(), timestamp_s=t, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.PRACTICE, lock_valid=True)
        assert not r_hold.triggered and r_hold.reason == "waiting_neutral_rearm"

    # 6. Return to neutral re-arms; epoch change disarms again until neutral.
    det.step(_pose_rest_fist(), timestamp_s=5.1, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.PRACTICE, lock_valid=True)
    det.step(_pose_rest_fist(), timestamp_s=5.3, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.PRACTICE, lock_valid=True)
    r_ep = det.step(_pose_three_finger(), timestamp_s=6.0, epoch=2, session_state=SessionState.ACTIVE, mode=SessionMode.PRACTICE, lock_valid=True)
    assert not r_ep.triggered and r_ep.reason == "waiting_neutral_rearm"
