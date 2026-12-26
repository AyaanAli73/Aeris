"""Deterministic & offscreen Qt tests for Phase 12 Part 12.5: persistence & preview."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from aeris.config import AerisSettings
from aeris.control.custom_pose import CustomPoseDetector, match_pose_hand
from aeris.control.session import ControlStateMachine, SessionMode, SessionState, create_session
from aeris.services.gesture_bindings import (
    CUSTOM_BUNDLE_SCHEMA,
    GestureBindingRegistry,
    load_profile_bundle,
    save_profile_bundle,
)
from aeris.services.gesture_training import (
    EvaluationReport,
    evaluate_held_out,
    train_nearest_neighbour_model,
)
from aeris.services.sample_capture import SampleDatasetStore
from aeris.ui.gesture_editor import GestureEditorPanel
from aeris.vision.types import HandObservation, LandmarkPoint


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def _pose_three_finger(*, scale: float = 1.0, jitter_y: float = 0.0) -> HandObservation:
    raw = [
        (0.50, 0.80, 0.00),
        (0.43, 0.72, -0.01), (0.39, 0.63, -0.02), (0.36, 0.56, -0.02), (0.34, 0.50, -0.03),
        (0.40, 0.52, 0.00), (0.39, 0.40, 0.00), (0.39, 0.30, 0.00), (0.39, 0.21 + jitter_y, 0.00),
        (0.47, 0.50, 0.00), (0.47, 0.37, 0.00), (0.47, 0.26, 0.00), (0.47, 0.17, 0.00),
        (0.54, 0.52, 0.00), (0.55, 0.40, 0.00), (0.55, 0.30, 0.00), (0.55, 0.22, 0.00),
        (0.61, 0.55, 0.00), (0.61, 0.49, 0.01), (0.60, 0.54, 0.02), (0.59, 0.60, 0.02),
    ]
    return HandObservation(landmarks=tuple(LandmarkPoint(x * scale, y * scale, z * scale) for x, y, z in raw))


def _pose_scroll() -> HandObservation:
    raw = [
        (0.50, 0.80, 0.00),
        (0.43, 0.72, -0.01), (0.39, 0.64, -0.02), (0.37, 0.59, -0.02), (0.36, 0.55, -0.03),
        (0.40, 0.52, 0.00), (0.39, 0.40, 0.00), (0.39, 0.30, 0.00), (0.39, 0.21, 0.00),
        (0.47, 0.50, 0.00), (0.47, 0.37, 0.00), (0.47, 0.26, 0.00), (0.47, 0.17, 0.00),
        (0.54, 0.54, 0.00), (0.54, 0.49, 0.01), (0.54, 0.56, 0.02), (0.54, 0.63, 0.02),
        (0.61, 0.56, 0.00), (0.61, 0.51, 0.01), (0.60, 0.58, 0.02), (0.59, 0.65, 0.02),
    ]
    return HandObservation(landmarks=tuple(LandmarkPoint(x, y, z) for x, y, z in raw))


def _pose_rest() -> HandObservation:
    raw = [
        (0.50, 0.80, 0.00),
        (0.43, 0.73, -0.01), (0.41, 0.66, -0.01), (0.44, 0.61, -0.01), (0.47, 0.58, -0.01),
        (0.40, 0.56, 0.00), (0.40, 0.52, 0.01), (0.41, 0.58, 0.02), (0.42, 0.64, 0.02),
        (0.47, 0.55, 0.00), (0.47, 0.50, 0.01), (0.47, 0.57, 0.02), (0.47, 0.64, 0.02),
        (0.54, 0.56, 0.00), (0.54, 0.51, 0.01), (0.54, 0.58, 0.02), (0.54, 0.65, 0.02),
        (0.61, 0.58, 0.00), (0.61, 0.53, 0.01), (0.60, 0.60, 0.02), (0.59, 0.66, 0.02),
    ]
    return HandObservation(landmarks=tuple(LandmarkPoint(x, y, z) for x, y, z in raw))


def _train_model(profile_id: str = "prof_a"):
    store = SampleDatasetStore(min_sample_interval_s=0.10)
    store.start_session(profile_id, "tr_3", "open_canvas_pose", "ID 07", split_role="train")
    store.record_sample(_pose_three_finger(), timestamp_s=1.0, lock_valid=True, selected_hand="ID 07")
    store.finish_session()
    store.start_session(profile_id, "tr_rest", "rest", "ID 07", split_role="train")
    store.record_sample(_pose_rest(), timestamp_s=2.0, lock_valid=True, selected_hand="ID 07")
    store.finish_session()
    store.start_session(profile_id, "te_3", "open_canvas_pose", "ID 07", split_role="test")
    store.record_sample(_pose_three_finger(scale=1.25, jitter_y=0.004), timestamp_s=5.0, lock_valid=True, selected_hand="ID 07")
    store.finish_session()
    split, _ = store.build_session_split(profile_id, train_session_ids=("tr_3", "tr_rest"), test_session_ids=("te_3",))
    assert split is not None
    rep = train_nearest_neighbour_model(split)
    assert rep.ok and rep.model is not None
    return rep.model, split


def test_survives_restart_paused_and_separates_three_scroll_rest(tmp_path: Path) -> None:
    had_cv2 = "cv2" in sys.modules
    model, split = _train_model("prof_a")
    reg = GestureBindingRegistry()
    add = reg.add_binding("Three-Finger Canvas", SessionMode.PRACTICE, "open_canvas")
    assert add.ok and add.binding is not None
    reg.mark_validated(add.binding.binding_id, len(model.vectors))
    reg.set_enabled(add.binding.binding_id, True)

    bundle_path = tmp_path / "prof_a_custom.json"
    saved, reason = save_profile_bundle(bundle_path, reg, "prof_a", model=model)
    assert saved and reason == "saved"
    assert "pickle" not in bundle_path.read_text(encoding="utf-8").lower()

    # Simulate fresh application restart: new registry & fresh PAUSED control machine.
    restarted_reg = GestureBindingRegistry()
    csm = ControlStateMachine(create_session(AerisSettings()))
    assert csm.session.state is SessionState.PAUSED

    loaded = load_profile_bundle(bundle_path, restarted_reg, "prof_a")
    assert loaded.ok is True
    assert loaded.session_state is SessionState.PAUSED
    assert loaded.loaded_count == 1
    assert loaded.rejected_count == 0
    assert restarted_reg.training_mode is True
    assert loaded.model is not None

    # No gesture fires while control remains Paused.
    restored_bid = restarted_reg.list_bindings()[0].binding_id
    det = CustomPoseDetector(
        loaded.model,
        registry=restarted_reg,
        label_to_binding_id={"open_canvas_pose": restored_bid},
        dwell_s=0.0,
        rearm_neutral_s=0.0,
    )
    paused_res = det.step(
        _pose_three_finger(),
        timestamp_s=1.0,
        epoch=csm.session.epoch,
        session_state=csm.session.state,
        mode=SessionMode.PRACTICE,
        lock_valid=True,
    )
    assert not paused_res.triggered and paused_res.reason == "session_inactive_or_unlocked"

    # Phase 12 completion check: three-finger, scroll, and rest tested separately.
    assert match_pose_hand(loaded.model, _pose_three_finger()).accepted is True
    assert match_pose_hand(loaded.model, _pose_scroll()).reason == "reserved_pose:two_finger_scroll"
    assert match_pose_hand(loaded.model, _pose_rest()).reason == "negative_pose_match"

    # Verify held-out test set evaluates cleanly on restored model.
    eval_rep = evaluate_held_out(loaded.model, split.test_samples)
    assert eval_rep.correct_positive == 1 and eval_rep.false_positives == 0

    # Profile isolation: another profile cannot load prof_a's bundle.
    other_reg = GestureBindingRegistry()
    wrong_prof = load_profile_bundle(bundle_path, other_reg, "prof_b")
    assert not wrong_prof.ok and wrong_prof.reason == "profile_mismatch"
    assert other_reg.list_bindings() == ()
    assert ("cv2" in sys.modules) == had_cv2


def test_incompatible_version_invalid_model_duplicates_and_reserved_rejected(tmp_path: Path) -> None:
    model, _split = _train_model("prof_a")
    reg = GestureBindingRegistry()
    bundle_path = tmp_path / "bundle.json"
    assert save_profile_bundle(bundle_path, reg, "prof_a", model=model)[0]

    # 1. Incompatible feature version rejected.
    bad_ver = json.loads(bundle_path.read_text(encoding="utf-8"))
    bad_ver["feature_schema_version"] = "aeris_pose_v0"
    p_ver = tmp_path / "bad_ver.json"
    p_ver.write_text(json.dumps(bad_ver), encoding="utf-8")
    assert load_profile_bundle(p_ver, GestureBindingRegistry(), "prof_a").reason == "incompatible_feature_version"

    # 2. Invalid model vector dimension rejected.
    bad_mod = json.loads(bundle_path.read_text(encoding="utf-8"))
    bad_mod["model"]["vectors"][0] = [0.1, 0.2]
    p_mod = tmp_path / "bad_mod.json"
    p_mod.write_text(json.dumps(bad_mod), encoding="utf-8")
    assert load_profile_bundle(p_mod, GestureBindingRegistry(), "prof_a").reason == "invalid_vector_dim"

    # 3. Corrupt non-JSON / executable-looking file rejected safely.
    p_corrupt = tmp_path / "corrupt.pkl"
    p_corrupt.write_bytes(b"\x80\x04\x95not_json_pickle")
    assert load_profile_bundle(p_corrupt, GestureBindingRegistry(), "prof_a").reason == "invalid_json"

    # 4. Duplicate binding & reserved safety action rejected on restore.
    dup = {
        "bundle_schema": CUSTOM_BUNDLE_SCHEMA,
        "profile_id": "prof_a",
        "feature_schema_version": "aeris_pose_v1",
        "model": None,
        "bindings": [
            {"name": "Canvas One", "mode": "practice", "action_id": "open_canvas", "enabled": True, "validated": True},
            {"name": "Canvas Two", "mode": "practice", "action_id": "open_canvas", "enabled": True, "validated": True},
            {"name": "Danger", "mode": "practice", "action_id": "emergency_stop", "enabled": True, "validated": True},
        ],
    }
    p_dup = tmp_path / "dup.json"
    p_dup.write_text(json.dumps(dup), encoding="utf-8")
    dup_reg = GestureBindingRegistry()
    dup_out = load_profile_bundle(p_dup, dup_reg, "prof_a")
    assert dup_out.ok is True
    assert dup_out.loaded_count == 1
    assert dup_out.rejected_count == 2
    # Missing model forces restored binding to stay disabled.
    assert dup_reg.list_bindings()[0].enabled is False
    assert dup_reg.list_bindings()[0].validated is False


def test_gesture_editor_preview_accept_retry_disable_delete_revert(tmp_path: Path) -> None:
    app = _ensure_app()
    model, split = _train_model("prof_a")
    panel = GestureEditorPanel()
    panel.resize(920, 620)
    panel.show()
    app.processEvents()

    for btn in (panel.accept_btn, panel.retry_btn, panel.disable_btn, panel.revert_btn):
        assert btn.focusPolicy() == Qt.FocusPolicy.StrongFocus
        assert bool(btn.accessibleName())

    # Switch to Practice mode and add binding.
    idx = panel.mode_combo.findData(SessionMode.PRACTICE)
    panel.mode_combo.setCurrentIndex(idx)
    panel.name_edit.setText("Three-Finger Canvas")
    panel.add_btn.click()
    panel.binding_list.setCurrentRow(0)

    # Preview shows prediction with ZERO dispatched action.
    match = panel.preview_pose_prediction(model, _pose_three_finger())
    assert match.accepted is True
    assert panel.last_dispatched_action is None
    assert "no action dispatched" in panel.preview_label.text().lower()

    # Unreliable evaluation blocks Accept and leaves binding disabled.
    bad_eval = EvaluationReport(2, 0, 1, 0, 0, 0, 1, 0, {("rest", "open_canvas_pose"): 1})
    panel.record_held_out_evaluation(bad_eval, confusing_poses=("half-open rest",))
    assert panel.accept_selected_binding() is False
    assert panel.registry.list_bindings()[0].enabled is False

    # Clean held-out evaluation allows Accept while keeping control Paused.
    clean_eval = evaluate_held_out(model, split.test_samples)
    panel.record_held_out_evaluation(clean_eval)
    assert panel.accept_selected_binding() is True
    assert panel.registry.list_bindings()[0].enabled is True
    assert panel.registry.training_mode is True

    # Save & reload via panel helper.
    save_path = str(tmp_path / "ui_bundle.json")
    assert panel.save_to_profile(save_path, "prof_a")[0] is True
    panel.revert_btn.click()
    assert panel.binding_list.count() == 0
    reloaded = panel.load_from_profile(save_path, "prof_a")
    assert reloaded.ok and reloaded.loaded_count == 1
    assert panel.binding_list.count() == 1

    # Disable, Retry, Delete.
    panel.binding_list.setCurrentRow(0)
    panel.disable_btn.click()
    assert panel.registry.list_bindings()[0].enabled is False
    panel.retry_btn.click()
    assert "reset" in panel.eval_summary_label.text().lower()
    panel.delete_btn.click()
    assert panel.binding_list.count() == 0

    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules
    gb_src = Path("aeris/services/gesture_bindings.py").read_text(encoding="utf-8")
    assert "import pickle" not in gb_src and "pickle.load" not in gb_src
    panel.close()
