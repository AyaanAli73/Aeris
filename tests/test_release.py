"""Deterministic tests for AERIS Phase 7 Part 7.4: held-input release ledger."""

from __future__ import annotations

from aeris.config import DEFAULT_SETTINGS
from aeris.control.actions import (
    ActionCategory,
    ActionCoordinator,
    ActionRequest,
    QueuedAction,
    authorize_action,
)
from aeris.control.session import (
    ControlEvent,
    ControlStateMachine,
    SessionMode,
    SessionState,
    create_session,
)
from aeris.outputs.input_ledger import InputKind, InputLedger, RecordingFakeAdapter


def _active_coordinator(adapter: RecordingFakeAdapter) -> ActionCoordinator:
    sm = ControlStateMachine(create_session(DEFAULT_SETTINGS, epoch=1))
    sm.transition(ControlEvent.START)
    sm.transition(ControlEvent.LOCK_ACQUIRED, selected_hand="ID 07")
    sm.transition(ControlEvent.ENABLE_ACTIVE, neutral_pose=True, user_approved=True)
    ledger = InputLedger(adapter)
    return ActionCoordinator(sm, ledger)


def test_down_loss_produces_single_release_and_cancels_queues() -> None:
    adapter = RecordingFakeAdapter()
    coord = _active_coordinator(adapter)

    assert coord.ledger.press_owned("d1", "left_button", InputKind.MOUSE_BUTTON, epoch=1) is True
    # Duplicate down ignored.
    assert coord.ledger.press_owned("d1", "left_button", InputKind.MOUSE_BUTTON, epoch=1) is False
    assert coord.ledger.owned_inputs() == ("left_button",)

    # Queue click, swipe, and voice actions.
    assert coord.enqueue(QueuedAction("q1", "click", 1, 2, "old click")) is True
    assert coord.enqueue(QueuedAction("q2", "swipe", 1, 3, "old swipe")) is True
    assert coord.enqueue(QueuedAction("q3", "voice", 1, 4, "old voice")) is True
    assert coord.pending_count() == 3

    # Tracking loss releases owned button exactly once and cancels all queues.
    report = coord.halt_and_release(ControlEvent.TRACKING_LOST)
    assert coord.state_machine.session.state is SessionState.LOST
    assert report.released == ("left_button",)
    assert report.failed == ()
    assert report.cancelled_pending_actions == 3
    assert report.desktop_latched_disabled is False
    assert coord.ledger.owned_inputs() == ()
    assert coord.pending_count() == 0
    assert adapter.events == [
        ("down", "left_button", "mouse_button"),
        ("up", "left_button", "mouse_button"),
    ]


def test_two_stops_and_user_owned_input_never_double_release() -> None:
    adapter = RecordingFakeAdapter()
    coord = _active_coordinator(adapter)

    coord.ledger.press_owned("d1", "left_button", InputKind.MOUSE_BUTTON, epoch=1)
    # User-owned key must never be released by AERIS.
    assert coord.ledger.release_owned("u_user", "user_shift") is False

    r1 = coord.halt_and_release(ControlEvent.STOP)
    r2 = coord.halt_and_release(ControlEvent.STOP)
    assert r1.released == ("left_button",)
    assert r2.released == ()
    assert adapter.events == [
        ("down", "left_button", "mouse_button"),
        ("up", "left_button", "mouse_button"),
    ]


def test_partial_dispatch_failure_does_not_record_ownership() -> None:
    adapter = RecordingFakeAdapter(fail_press_ids={"left_button"})
    coord = _active_coordinator(adapter)

    assert coord.ledger.press_owned("d1", "left_button", InputKind.MOUSE_BUTTON, epoch=1) is False
    assert coord.ledger.owned_inputs() == ()
    report = coord.halt_and_release(ControlEvent.MODE_SWITCH, new_mode=SessionMode.SLIDES)
    assert report.released == ()
    assert adapter.events == []


def test_release_exception_while_dragging_latches_desktop_disabled() -> None:
    adapter = RecordingFakeAdapter(raise_on_release_ids={"left_button"})
    coord = _active_coordinator(adapter)

    assert coord.ledger.press_owned("d1", "left_button", InputKind.MOUSE_BUTTON, epoch=1) is True
    # Simulated exception triggers emergency halt_and_release.
    report = coord.halt_and_release(ControlEvent.STOP, reason="drag_exception")
    assert len(report.failed) == 1
    assert report.failed[0][0] == "left_button"
    assert report.desktop_latched_disabled is True
    assert coord.ledger.desktop_latched_disabled is True

    # Even if desktop output flag were True, latched failure blocks desktop adapter.
    req = ActionRequest(
        "a1",
        ActionCategory.MOUSE_CLICK,
        coord.state_machine.session.epoch,
        10,
        SessionMode.PRACTICE,
        True,
        adapter="windows_sendinput",
    )
    dec = authorize_action(
        req,
        coord.state_machine.session,
        allow_desktop_output=True,
        desktop_release_latched=coord.ledger.desktop_latched_disabled,
    )
    assert dec.allowed is False
    assert dec.reason == "release_failure_latched"
