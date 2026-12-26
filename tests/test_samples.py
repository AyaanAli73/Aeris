"""Deterministic tests for AERIS Phase 12 Part 12.2: sample capture sessions."""

from __future__ import annotations

import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from aeris.services.sample_capture import SampleDatasetStore
from aeris.ui.gesture_editor import GestureEditorPanel
from aeris.vision.types import HandObservation, LandmarkPoint


def _valid_hand(dx: float = 0.0, *, nan_idx: int | None = None) -> HandObservation:
    pts = [
        LandmarkPoint(
            math.nan if nan_idx == i else (0.1 + dx + i * 0.01),
            0.2 + i * 0.01,
            0.0,
        )
        for i in range(21)
    ]
    return HandObservation(landmarks=tuple(pts))


def test_two_separate_sessions_quality_rate_cap_and_no_crossing() -> None:
    store = SampleDatasetStore(max_samples_per_session=3, min_sample_interval_s=0.100)

    # Session 1 (train): three-finger pose + negatives.
    assert store.start_session("alice", "s_train_1", "three_finger_canvas", "ID 07", split_role="train")[0] is True
    assert store.record_sample(_valid_hand(0.0), timestamp_s=1.00, lock_valid=True, selected_hand="ID 07", angle_tag="front").accepted is True
    # Too soon (duplicate frame) rejected.
    assert store.record_sample(_valid_hand(0.01), timestamp_s=1.05, lock_valid=True, selected_hand="ID 07").reason == "too_soon_duplicate_frame"
    # Unlocked / wrong hand / NaN rejected.
    assert store.record_sample(_valid_hand(0.02), timestamp_s=1.20, lock_valid=False, selected_hand="ID 07").reason == "lock_invalid_or_wrong_hand"
    assert store.record_sample(_valid_hand(0.02), timestamp_s=1.20, lock_valid=True, selected_hand="ID 23").reason == "lock_invalid_or_wrong_hand"
    assert store.record_sample(_valid_hand(0.02, nan_idx=8), timestamp_s=1.20, lock_valid=True, selected_hand="ID 07").reason == "incomplete_or_non_finite_landmarks"
    # Accept remaining 2 samples -> hits cap of 3.
    assert store.record_sample(_valid_hand(0.03), timestamp_s=1.20, lock_valid=True, selected_hand="ID 07", angle_tag="left_tilt").accepted is True
    assert store.record_sample(_valid_hand(0.05), timestamp_s=1.40, lock_valid=True, selected_hand="ID 07", angle_tag="far").accepted is True
    assert store.record_sample(_valid_hand(0.07), timestamp_s=1.60, lock_valid=True, selected_hand="ID 07").reason == "session_sample_cap_reached"
    assert store.finish_session() == 3

    # Record negative "rest" pose for alice.
    store.start_session("alice", "s_neg_1", "rest", "ID 07", split_role="train")
    store.record_sample(_valid_hand(0.10), timestamp_s=2.00, lock_valid=True, selected_hand="ID 07")
    store.finish_session()
    assert store.has_negatives("alice") is True

    # Session 2 (test): completely separate session for alice.
    store.start_session("alice", "s_test_1", "three_finger_canvas", "ID 07", split_role="test")
    store.record_sample(_valid_hand(0.02), timestamp_s=3.00, lock_valid=True, selected_hand="ID 07", angle_tag="right_tilt")
    store.finish_session()

    # Other profile "bob" session must NOT leak into alice's partition.
    store.start_session("bob", "s_bob_1", "three_finger_canvas", "ID 07", split_role="test")
    store.record_sample(_valid_hand(0.04), timestamp_s=4.00, lock_valid=True, selected_hand="ID 07")
    store.finish_session()

    # Overlapping session rejected.
    bad_overlap, r_ov = store.build_session_split("alice", train_session_ids=("s_train_1",), test_session_ids=("s_train_1",))
    assert bad_overlap is None and r_ov == "overlapping_sessions"

    # Cross-profile session rejected.
    bad_prof, r_pr = store.build_session_split("alice", train_session_ids=("s_train_1",), test_session_ids=("s_bob_1",))
    assert bad_prof is None and r_pr == "session_not_found_in_profile"

    # Valid disjoint split for alice contains zero photos / raw frames.
    split, ok_r = store.build_session_split("alice", train_session_ids=("s_train_1", "s_neg_1"), test_session_ids=("s_test_1",))
    assert ok_r == "ok" and split is not None
    assert len(split.train_samples) == 4
    assert len(split.test_samples) == 1
    assert not set(split.train_sessions) & set(split.test_sessions)
    for s in (*split.train_samples, *split.test_samples):
        assert len(s.landmarks) == 21
        assert s.profile_id == "alice"
        assert not hasattr(s, "image") and not hasattr(s, "bgr")


def test_cancel_delete_and_editor_negative_prompt() -> None:
    had_cv2 = "cv2" in sys.modules
    app = QApplication.instance() or QApplication([])
    panel = GestureEditorPanel()
    panel.show()
    app.processEvents()

    # Cancel discards uncommitted session cleanly.
    panel.sample_store.start_session("alice", "s_cancel", "three_finger_canvas", "ID 07")
    panel.sample_store.record_sample(_valid_hand(), timestamp_s=1.0, lock_valid=True, selected_hand="ID 07")
    assert panel.sample_store.cancel_session() == 1
    assert panel.sample_store.list_sessions("alice") == ()

    # Finish then refresh shows warning to record negatives.
    panel.sample_store.start_session("alice", "s_pos", "three_finger_canvas", "ID 07")
    panel.sample_store.record_sample(_valid_hand(), timestamp_s=2.0, lock_valid=True, selected_hand="ID 07")
    panel.sample_store.finish_session()
    panel.refresh_sessions("alice")
    assert "negative" in panel.session_summary_label.text().lower()
    assert "no photos" in panel.session_hint_label.text().lower()

    # Delete removes session samples.
    assert panel.sample_store.delete_session("alice", "s_pos") == 1
    assert panel.sample_store.list_sessions("alice") == ()

    assert ("cv2" in sys.modules) == had_cv2
    panel.close()
