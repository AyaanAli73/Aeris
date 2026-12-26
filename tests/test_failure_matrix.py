"""Deterministic failure-case matrix tests T01–T12 (Phase 15 Part 15.2).

Each test maps 1-to-1 to a roadmap T01–T12 failure case.
T02, T04, and T11 are desktop-release blockers if they ever fail.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from aeris.config import AerisSettings
from aeris.control.drag import DragController, DragEventKind
from aeris.control.dwell import DwellSelector
from aeris.control.gestures import ClickCycleDetector
from aeris.control.hand_lock import AssociationStatus, select_control_hand
from aeris.control.resume import ResumeController
from aeris.control.session import ControlEvent, ControlStateMachine, SessionMode, SessionState, create_session
from aeris.control.strokes import PointerPenController
from aeris.control.watchdog import FrameWatchdog
from aeris.outputs.input_ledger import InputLedger, RecordingFakeAdapter
from aeris.outputs.text_insert import FakeExternalTextBackend, FieldKind, TargetFieldIdentity, TextInsertService
from aeris.services.ask import AskRequestContext
from aeris.services.diagnostics import PrivacyPermissions
from aeris.ui.setup_wizard import SetupWizard
from tests.fixtures.synthetic_streams import FakeMonotonicClock, make_hand_at, make_marker


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def test_t01_deny_camera_access_blocks_open_and_allows_retry() -> None:
    _ensure_app()
    wiz = SetupWizard(camera_probe_fn=lambda _c: (True, "ready"))
    wiz.profile_name_edit.setText("T01 User")
    assert wiz.go_next() is True
    wiz.deny_camera_btn.click()
    assert wiz.go_next() is False
    assert "denied" in wiz.camera_result_label.text().lower()
    wiz.retry_btn.click()
    assert wiz.go_next() is True
    wiz.close()


def test_t02_unmarked_hand_rejected() -> None:
    # Desktop release blocker if failed.
    res = select_control_hand([make_hand_at(0.5, 0.5)], [], 1000.0, 1000.0)
    assert res.status is AssociationStatus.NO_MARKER
    assert res.allow_action is False and res.selected_hand is None


def test_t03_crossing_and_duplicate_id07_rejected() -> None:
    hands = [make_hand_at(0.45, 0.50), make_hand_at(0.55, 0.50)]
    dup_markers = [make_marker(7, 450.0, 500.0), make_marker(7, 550.0, 500.0)]
    res = select_control_hand(hands, dup_markers, 1000.0, 1000.0)
    assert res.status is AssociationStatus.DUPLICATE_MARKER
    assert res.allow_action is False and res.selected_hand is None


def test_t04_loss_during_drag_releases_button_once() -> None:
    # Desktop release blocker if failed.
    clock = FakeMonotonicClock(1.0)
    fake = RecordingFakeAdapter()
    ledger = InputLedger(fake)
    drag = DragController(ledger, hold_duration_s=0.45)

    r0 = drag.update(pinch_active=True, pointer_xy=(0.3, 0.3), epoch=1, sequence=1, timestamp_s=clock.now_s(), mode=SessionMode.PRACTICE)
    assert r0.button_down_sent is False
    clock.advance(0.45)
    r1 = drag.update(pinch_active=True, pointer_xy=(0.3, 0.3), epoch=1, sequence=2, timestamp_s=clock.now_s(), mode=SessionMode.PRACTICE)
    assert r1.button_down_sent is True and ledger.owned_inputs() == ("left_button",)

    clock.advance(0.05)
    r_loss = drag.update(pinch_active=True, pointer_xy=(0.35, 0.35), epoch=1, sequence=3, timestamp_s=clock.now_s(), mode=SessionMode.PRACTICE, lock_valid=False)
    assert r_loss.event is DragEventKind.DRAG_CANCEL
    assert r_loss.button_up_sent is True
    assert ledger.owned_inputs() == ()
    assert len(fake.events) == 2


def test_t05_long_held_pinch_does_not_repeat_click() -> None:
    clock = FakeMonotonicClock(5.0)
    clicks = ClickCycleDetector()
    hand = make_hand_at(0.5, 0.5, pinch_gap=0.01)  # pinched
    left_clicks = 0
    for seq in range(1, 15):
        res = clicks.update(hand, frame_width=1000.0, frame_height=1000.0, epoch=1, sequence=seq, timestamp_s=clock.now_s(), mode=SessionMode.PRACTICE)
        if res.proposal is not None:
            left_clicks += 1
        clock.advance(0.08)
    assert left_clicks == 0  # never clicks repeatedly while held down


def test_t06_coloured_distractor_without_id07_never_activates_lock() -> None:
    # Even with maximum supplemental sleeve evidence, missing ID 07 blocks selection.
    res = select_control_hand(
        [make_hand_at(0.5, 0.5)],
        [],
        1000.0,
        1000.0,
        sleeve_scores=[1.0],
    )
    assert res.status is AssociationStatus.NO_MARKER
    assert res.allow_action is False


def test_t07_repeated_dwell_letters_require_exit_latch() -> None:
    clock = FakeMonotonicClock(10.0)
    dwell = DwellSelector(interval_s=0.5, enabled=True)
    assert dwell.update(hovered_key_id="o", timestamp_s=clock.now_s(), epoch=1, sequence=1, layout_version=1).committed_key_id is None
    clock.advance(0.5)
    assert dwell.update(hovered_key_id="o", timestamp_s=clock.now_s(), epoch=1, sequence=2, layout_version=1).committed_key_id == "o"
    # Staying on 'o' cannot fire second 'o'.
    clock.advance(0.6)
    assert dwell.update(hovered_key_id="o", timestamp_s=clock.now_s(), epoch=1, sequence=3, layout_version=1).committed_key_id is None
    # Exiting and re-entering commits the second 'o' (as in "book").
    dwell.update(hovered_key_id=None, timestamp_s=clock.now_s(), epoch=1, sequence=4, layout_version=1)
    clock.advance(0.1)
    dwell.update(hovered_key_id="o", timestamp_s=clock.now_s(), epoch=1, sequence=5, layout_version=1)
    clock.advance(0.5)
    assert dwell.update(hovered_key_id="o", timestamp_s=clock.now_s(), epoch=1, sequence=6, layout_version=1).committed_key_id == "o"


def test_t08_changed_target_editor_blocks_insert() -> None:
    expected = TargetFieldIdentity(hwnd=101, process_id=500, window_title="Notes", window_class="Edit", field_id="body", field_kind=FieldKind.PLAIN_TEXT)
    switched = TargetFieldIdentity(hwnd=202, process_id=600, window_title="Notes", window_class="Edit", field_id="body", field_kind=FieldKind.PLAIN_TEXT)
    backend = FakeExternalTextBackend(target=switched)
    svc = TextInsertService(external_backend=backend, external_enabled=True)
    ok_t, _ = svc.set_verified_target(expected)
    assert ok_t is True
    tok = svc.issue_confirmation(epoch=1)
    res = svc.insert_to_external("hello", confirmation_id=tok, epoch=1, current_epoch=1)
    assert res.inserted is False and res.reason == "destination_changed"
    assert res.keep_draft is True and backend.inserted_texts == []


def test_t09_draw_stroke_never_changes_slides() -> None:
    pen = PointerPenController()
    r = pen.update(
        tool="draw",
        slide_id="s1",
        pointer_xy=(0.2, 0.3),
        pinch_active=True,
        epoch=1,
        sequence=1,
        lock_valid=True,
    )
    assert r.slide_change_blocked is True


def test_t10_cancel_ai_invalidates_pending_approval() -> None:
    perms = PrivacyPermissions()
    perms.set_screen_crop(True)
    perms.set_cloud_online(True)
    ok, ep, _ = perms.approve_single_cloud_request("req-10")
    assert ok and perms.is_cloud_approval_valid("req-10", ep) is True
    ctx = AskRequestContext(session_id="s1", request_id="r10", approval_token="req-10", epoch=1, mode_generation=1)
    perms.set_cloud_online(False)
    assert perms.is_cloud_approval_valid(ctx.approval_token, ep) is False


def test_t11_frozen_camera_watchdog_and_emergency_stop() -> None:
    # Desktop release blocker if failed.
    clock = FakeMonotonicClock(100.0)
    sm = ControlStateMachine(create_session(AerisSettings(), epoch=1, mode=SessionMode.PRACTICE))
    sm.transition(ControlEvent.START)
    sm.transition(ControlEvent.LOCK_ACQUIRED, epoch=1, selected_hand="ID 07", sequence=1)
    sm.transition(ControlEvent.ENABLE_ACTIVE, epoch=1, neutral_pose=True, user_approved=True)
    wd = FrameWatchdog(sm, timeout_s=0.75, clock=clock.now_s)
    wd.arm(epoch=1)
    wd.record_valid_observation(epoch=1, sequence=2, timestamp_s=clock.now_s())
    clock.advance(0.80)
    assert wd.check().triggered_loss is True
    assert sm.session.state is SessionState.LOST

    stop_res = sm.transition(ControlEvent.STOP)
    assert stop_res.accepted and sm.session.state is SessionState.STOPPED
    assert sm.session.epoch > 1


def test_t12_restart_while_pinching_cannot_resume_or_click() -> None:
    had_cv2 = "cv2" in sys.modules
    clock = FakeMonotonicClock(1.0)
    sm = ControlStateMachine(create_session(AerisSettings(), epoch=1, mode=SessionMode.PRACTICE))
    sm.transition(ControlEvent.STOP)
    assert sm.session.state is SessionState.STOPPED
    resume = ResumeController(sm, dwell_s=1.2)
    rst = resume.restart_from_stopped()
    assert rst.accepted and sm.session.state is SessionState.PAUSED
    # Attempting to resume while pinching is blocked cleanly.
    snap = resume.update(in_resume_target=True, neutral_pose=False, pinch_active=True, timestamp_s=clock.now_s(), epoch=sm.session.epoch, sequence=1)
    assert not snap.resumed_this_step and snap.desktop_click_suppressed is True
    assert ("cv2" in sys.modules) == had_cv2
