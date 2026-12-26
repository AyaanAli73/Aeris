"""Deterministic fake-clock and offscreen Qt tests for Phase 7 Part 7.5."""

from __future__ import annotations

import os
import sys

import pytest

from aeris.config import DEFAULT_SETTINGS
from aeris.control.actions import ActionCategory, ActionCoordinator, ActionRequest, authorize_action
from aeris.control.resume import (
    DEFAULT_RESUME_DWELL_S,
    LOST_GUIDANCE_MESSAGE,
    STOPPED_GUIDANCE_MESSAGE,
    ResumeController,
    ResumeStatus,
)
from aeris.control.session import (
    ControlEvent,
    ControlStateMachine,
    SessionMode,
    SessionState,
    create_session,
)
from aeris.outputs.input_ledger import InputKind, InputLedger, RecordingFakeAdapter


class FakeClock:
    def __init__(self, start: float = 10.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, delta_s: float) -> float:
        self.now += float(delta_s)
        return self.now


def _make_lost_setup() -> tuple[ControlStateMachine, FakeClock, list[str], RecordingFakeAdapter, InputLedger, ResumeController]:
    sm = ControlStateMachine(create_session(DEFAULT_SETTINGS, epoch=1))
    sm.transition(ControlEvent.START)
    sm.transition(ControlEvent.LOCK_ACQUIRED, selected_hand="ID 07")
    sm.transition(ControlEvent.ENABLE_ACTIVE, neutral_pose=True, user_approved=True)
    sm.transition(ControlEvent.TRACKING_LOST)
    assert sm.session.state is SessionState.LOST

    clock = FakeClock(100.0)
    resets: list[str] = []
    adapter = RecordingFakeAdapter()
    ledger = InputLedger(adapter)
    ctrl = ResumeController(
        sm,
        dwell_s=DEFAULT_RESUME_DWELL_S,
        clock=clock,
        on_reset_history=lambda: resets.append("reset"),
        ledger=ledger,
    )
    return sm, clock, resets, adapter, ledger, ctrl


def test_pinch_in_progress_cannot_resume_or_click() -> None:
    sm, clock, resets, adapter, _ledger, ctrl = _make_lost_setup()

    # Clear match returns only to READY, never directly to ACTIVE.
    s1 = ctrl.update(
        in_resume_target=True,
        neutral_pose=True,
        pinch_active=True,
        epoch=1,
        sequence=1,
        lock_ready=True,
        selected_hand="ID 07",
    )
    assert sm.session.state is SessionState.READY
    assert s1.status is ResumeStatus.WAITING_NEUTRAL
    assert s1.resumed_this_step is False
    assert s1.desktop_click_suppressed is True
    assert ctrl.is_gesture_allowed(pinch_active=True) is False

    # Holding inside Resume target with pinch still closed cannot start dwell or resume.
    clock.advance(2.0)
    s2 = ctrl.update(
        in_resume_target=True,
        neutral_pose=True,
        pinch_active=True,
        epoch=1,
        sequence=2,
    )
    assert s2.status is ResumeStatus.WAITING_NEUTRAL
    assert s2.dwell_progress == 0.0
    assert s2.reason == "pinch_active_blocks_resume"
    assert sm.session.state is SessionState.READY

    # Manual Resume button is also blocked while a pinch is active.
    m1 = ctrl.confirm_manual_resume(neutral_pose=True, pinch_active=True, epoch=1)
    assert m1.resumed_this_step is False
    assert m1.reason == "pinch_active_blocks_resume"

    # Zero synthetic desktop clicks emitted.
    assert adapter.events == []
    assert resets == []


def test_target_exit_resets_dwell_and_full_dwell_resets_history_and_epoch() -> None:
    sm, clock, resets, adapter, _ledger, ctrl = _make_lost_setup()

    # Recover to READY with open neutral hand.
    r0 = ctrl.update(
        in_resume_target=False,
        neutral_pose=True,
        pinch_active=False,
        epoch=1,
        sequence=10,
        lock_ready=True,
        selected_hand="ID 07",
    )
    assert r0.status is ResumeStatus.READY_TO_RESUME
    assert sm.session.state is SessionState.READY

    # Enter target and hold for 1.1 s (< 1.2 s).
    d0 = ctrl.update(in_resume_target=True, neutral_pose=True, pinch_active=False, epoch=1, sequence=11)
    assert d0.status is ResumeStatus.DWELLING
    assert d0.dwell_progress == 0.0
    clock.advance(1.1)
    d1 = ctrl.update(in_resume_target=True, neutral_pose=True, pinch_active=False, epoch=1, sequence=12)
    assert d1.status is ResumeStatus.DWELLING
    assert d1.dwell_progress == pytest.approx(1.1 / 1.2)
    assert d1.resumed_this_step is False
    assert sm.session.state is SessionState.READY

    # Leaving the Resume target resets progress to 0%.
    clock.advance(0.05)
    left = ctrl.update(in_resume_target=False, neutral_pose=True, pinch_active=False, epoch=1, sequence=13)
    assert left.status is ResumeStatus.READY_TO_RESUME
    assert left.dwell_progress == 0.0

    # Restart full uninterrupted 1.2 s dwell.
    clock.advance(0.1)
    ctrl.update(in_resume_target=True, neutral_pose=True, pinch_active=False, epoch=1, sequence=14)
    clock.advance(1.2)
    done = ctrl.update(in_resume_target=True, neutral_pose=True, pinch_active=False, epoch=1, sequence=15)
    assert done.status is ResumeStatus.ACTIVE
    assert done.resumed_this_step is True
    assert done.desktop_click_suppressed is True
    assert done.gesture_rearmed is False
    assert sm.session.state is SessionState.ACTIVE
    assert sm.session.epoch == 2  # fresh epoch assigned on reactivation
    assert sm.session.last_accepted_sequence == -1
    assert resets == ["reset"]
    assert adapter.events == []

    # Old epoch event after reactivation is rejected.
    stale = ctrl.update(in_resume_target=False, neutral_pose=True, pinch_active=False, epoch=1, sequence=16)
    assert stale.reason == "stale_epoch"

    # A pinch arriving on the very first post-resume frame cannot click.
    pinched_post = ctrl.update(in_resume_target=False, neutral_pose=False, pinch_active=True, epoch=2, sequence=1)
    assert pinched_post.reason == "awaiting_pinch_release"
    assert pinched_post.gesture_rearmed is False
    assert pinched_post.desktop_click_suppressed is True
    assert ctrl.is_gesture_allowed(pinch_active=True) is False

    # Clean unpinched frame re-arms gestures cleanly.
    clean = ctrl.update(in_resume_target=False, neutral_pose=True, pinch_active=False, epoch=2, sequence=2)
    assert clean.gesture_rearmed is True
    assert clean.reason == "gestures_rearmed"
    assert ctrl.is_gesture_allowed(pinch_active=True) is True


def test_manual_resume_repeated_call_is_idempotent_and_stale_sequences_ignored() -> None:
    sm, clock, resets, _adapter, _ledger, ctrl = _make_lost_setup()
    ctrl.update(
        in_resume_target=False,
        neutral_pose=True,
        pinch_active=False,
        epoch=1,
        sequence=5,
        lock_ready=True,
        selected_hand="ID 07",
    )
    # Duplicate sequence rejected without changing state.
    dup = ctrl.update(in_resume_target=True, neutral_pose=True, pinch_active=False, epoch=1, sequence=5)
    assert dup.reason == "stale_sequence"
    assert dup.dwell_progress == 0.0

    # First manual Resume succeeds and bumps epoch.
    first = ctrl.confirm_manual_resume(neutral_pose=True, pinch_active=False, epoch=1)
    assert first.resumed_this_step is True
    assert sm.session.epoch == 2
    assert len(resets) == 1

    # Repeated manual Resume is ignored without bumping epoch or resetting again.
    second = ctrl.confirm_manual_resume(neutral_pose=True, pinch_active=False, epoch=2)
    assert second.resumed_this_step is False
    assert second.reason == "already_active"
    assert sm.session.epoch == 2
    assert len(resets) == 1
    clock.advance(0.1)


def test_stopped_requires_manual_restart_and_blocks_dwell_resume() -> None:
    sm, clock, _resets, _adapter, _ledger, ctrl = _make_lost_setup()
    sm.transition(ControlEvent.STOP)
    stopped_epoch = sm.session.epoch
    assert sm.session.state is SessionState.STOPPED

    # Dwell / vision resume cannot exit STOPPED.
    blocked = ctrl.update(
        in_resume_target=True,
        neutral_pose=True,
        pinch_active=False,
        epoch=stopped_epoch,
        sequence=1,
        lock_ready=True,
        selected_hand="ID 07",
    )
    assert blocked.status is ResumeStatus.STOPPED
    assert blocked.guidance == STOPPED_GUIDANCE_MESSAGE
    assert blocked.can_resume is False
    assert blocked.resumed_this_step is False

    # Manual restart moves back to PAUSED on a fresh epoch.
    re = ctrl.restart_from_stopped()
    assert re.accepted is True
    assert sm.session.state is SessionState.PAUSED
    assert sm.session.epoch == stopped_epoch + 1
    clock.advance(0.1)


def test_missing_release_keeps_resume_and_desktop_output_disabled() -> None:
    sm, _clock, _resets, adapter, ledger, ctrl = _make_lost_setup()
    # Simulate a held input whose release fails and latches desktop disabled.
    assert ledger.press_owned("d1", "left_button", InputKind.MOUSE_BUTTON, epoch=1) is True
    adapter.raise_on_release_ids.add("left_button")
    coord = ActionCoordinator(sm, ledger)
    report = coord.halt_and_release(ControlEvent.TRACKING_LOST)
    assert report.desktop_latched_disabled is True

    sm.transition(ControlEvent.LOCK_ACQUIRED, selected_hand="ID 07")
    blocked = ctrl.update(
        in_resume_target=True,
        neutral_pose=True,
        pinch_active=False,
        epoch=sm.session.epoch,
        sequence=2,
    )
    assert blocked.can_resume is False
    assert blocked.reason == "release_failure_latched"

    ok, reason = ctrl.can_enable_desktop()
    assert ok is False
    assert reason == "release_failure_latched"

    # Authorization gate also refuses desktop adapter while latched.
    req = ActionRequest(
        "a1",
        ActionCategory.MOUSE_CLICK,
        sm.session.epoch,
        3,
        SessionMode.PRACTICE,
        True,
        adapter="windows_sendinput",
    )
    dec = authorize_action(
        req,
        sm.session,
        allow_desktop_output=True,
        desktop_release_latched=ledger.desktop_latched_disabled,
    )
    assert dec.allowed is False
    assert dec.reason == "release_failure_latched"


def test_resume_overlay_offscreen_qt_states_and_messages() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    had_cv2 = "cv2" in sys.modules
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from aeris.ui.overlay import ResumeOverlay

    app = QApplication.instance() or QApplication([])
    overlay = ResumeOverlay()
    overlay.show()
    app.processEvents()

    sm, clock, _resets, _adapter, _ledger, ctrl = _make_lost_setup()
    # Lost state displays exact guidance text and disables Resume button.
    lost_snap = ctrl.update(
        in_resume_target=False,
        neutral_pose=False,
        pinch_active=False,
        epoch=1,
        sequence=1,
    )
    overlay.apply_snapshot(lost_snap, mode=SessionMode.PRACTICE)
    assert "Lost" in overlay.state_label.text()
    assert overlay.guidance_label.text() == LOST_GUIDANCE_MESSAGE
    assert overlay.resume_target.isEnabled() is False
    assert overlay.resume_target.focusPolicy() == Qt.FocusPolicy.StrongFocus

    # Dwell shows progress percentage and enables target.
    ctrl.update(
        in_resume_target=False,
        neutral_pose=True,
        pinch_active=False,
        epoch=1,
        sequence=2,
        lock_ready=True,
        selected_hand="ID 07",
    )
    ctrl.update(in_resume_target=True, neutral_pose=True, pinch_active=False, epoch=1, sequence=3)
    clock.advance(0.6)
    dwell_snap = ctrl.update(in_resume_target=True, neutral_pose=True, pinch_active=False, epoch=1, sequence=4)
    overlay.apply_snapshot(dwell_snap, mode=SessionMode.PRACTICE)
    assert overlay.dwell_progress_bar.value() == 50
    assert overlay.resume_target.isEnabled() is True

    # Stopped disables Resume target and requests manual restart.
    sm.transition(ControlEvent.STOP)
    stopped_snap = ctrl.update(
        in_resume_target=True,
        neutral_pose=True,
        pinch_active=False,
        epoch=sm.session.epoch,
        sequence=1,
    )
    overlay.apply_snapshot(stopped_snap, mode=SessionMode.PRACTICE)
    assert "Stopped" in overlay.state_label.text()
    assert overlay.guidance_label.text() == STOPPED_GUIDANCE_MESSAGE
    assert overlay.resume_target.isEnabled() is False

    # Desktop warning displays clearly when release fails.
    overlay.set_desktop_warning("release_failure_latched")
    assert overlay.desktop_warning_label.isHidden() is False
    assert "release_failure_latched" in overlay.desktop_warning_label.text()

    # Importing and using ResumeOverlay must never pull cv2 into sys.modules.
    assert ("cv2" in sys.modules) == had_cv2
    overlay.close()
