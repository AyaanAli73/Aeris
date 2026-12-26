"""Parameterized tests for AERIS Phase 7 Part 7.1: control state machine."""

from __future__ import annotations

import pytest

from aeris.config import DEFAULT_SETTINGS
from aeris.control.actions import ActionCategory, ActionRequest, authorize_action
from aeris.control.session import (
    ControlEvent,
    ControlStateMachine,
    SessionMode,
    SessionState,
    create_session,
)


def _make_active_machine() -> ControlStateMachine:
    sm = ControlStateMachine(create_session(DEFAULT_SETTINGS, epoch=0))
    assert sm.transition(ControlEvent.START).accepted
    assert sm.transition(ControlEvent.LOCK_ACQUIRED, selected_hand="ID 07").accepted
    assert sm.transition(
        ControlEvent.ENABLE_ACTIVE,
        neutral_pose=True,
        user_approved=True,
    ).accepted
    assert sm.session.state is SessionState.ACTIVE
    return sm


def test_happy_path_requires_neutral_pose_and_approval() -> None:
    sm = ControlStateMachine(create_session(DEFAULT_SETTINGS))
    assert sm.session.state is SessionState.PAUSED

    assert sm.transition(ControlEvent.START).session.state is SessionState.SEARCHING
    assert sm.transition(ControlEvent.LOCK_ACQUIRED, selected_hand="ID 07").session.state is SessionState.READY

    # Missing neutral pose or user approval blocks ACTIVE.
    assert sm.transition(ControlEvent.ENABLE_ACTIVE, neutral_pose=False, user_approved=True).accepted is False
    assert sm.transition(ControlEvent.ENABLE_ACTIVE, neutral_pose=True, user_approved=False).accepted is False
    assert sm.session.state is SessionState.READY

    ok = sm.transition(ControlEvent.ENABLE_ACTIVE, neutral_pose=True, user_approved=True)
    assert ok.accepted is True
    assert ok.session.state is SessionState.ACTIVE


@pytest.mark.parametrize(
    ("start_state", "event", "expected_accepted"),
    [
        (SessionState.PAUSED, ControlEvent.LOCK_ACQUIRED, False),
        (SessionState.PAUSED, ControlEvent.ENABLE_ACTIVE, False),
        (SessionState.PAUSED, ControlEvent.PAUSE, False),
        (SessionState.PAUSED, ControlEvent.RESTART, False),
        (SessionState.SEARCHING, ControlEvent.START, False),
        (SessionState.SEARCHING, ControlEvent.ENABLE_ACTIVE, False),
        (SessionState.READY, ControlEvent.START, False),
        (SessionState.READY, ControlEvent.LOCK_ACQUIRED, False),
        (SessionState.ACTIVE, ControlEvent.START, False),
        (SessionState.ACTIVE, ControlEvent.LOCK_ACQUIRED, False),
        (SessionState.STOPPED, ControlEvent.START, False),
        (SessionState.STOPPED, ControlEvent.LOCK_ACQUIRED, False),
        (SessionState.STOPPED, ControlEvent.ENABLE_ACTIVE, False),
        (SessionState.STOPPED, ControlEvent.MODE_SWITCH, False),
        (SessionState.STOPPED, ControlEvent.RESTART, True),
    ],
)
def test_invalid_and_valid_state_transitions(
    start_state: SessionState,
    event: ControlEvent,
    expected_accepted: bool,
) -> None:
    sm = ControlStateMachine(create_session(DEFAULT_SETTINGS))
    if start_state is SessionState.SEARCHING:
        sm.transition(ControlEvent.START)
    elif start_state is SessionState.READY:
        sm.transition(ControlEvent.START)
        sm.transition(ControlEvent.LOCK_ACQUIRED, selected_hand="ID 07")
    elif start_state is SessionState.ACTIVE:
        sm = _make_active_machine()
    elif start_state is SessionState.STOPPED:
        sm.transition(ControlEvent.STOP)

    res = sm.transition(
        event,
        selected_hand="ID 07",
        neutral_pose=True,
        user_approved=True,
        new_mode=SessionMode.KEYBOARD,
    )
    assert res.accepted is expected_accepted


def test_stop_precedence_repeated_stop_old_epoch_and_mode_switch() -> None:
    sm = _make_active_machine()
    sm.set_held_inputs(("left_button",))
    initial_epoch = sm.session.epoch

    # Stale epoch rejected for ordinary events.
    stale = sm.transition(ControlEvent.TRACKING_LOST, epoch=initial_epoch + 99)
    assert stale.accepted is False
    assert stale.reason == "stale_epoch"

    # Mode switch drops to PAUSED, releases held inputs, increments epoch.
    sw = sm.transition(ControlEvent.MODE_SWITCH, new_mode=SessionMode.SLIDES)
    assert sw.accepted is True
    assert sw.session.state is SessionState.PAUSED
    assert sw.session.mode is SessionMode.SLIDES
    assert sw.released_inputs == ("left_button",)
    assert sw.cancel_queued is True
    assert sw.session.epoch == initial_epoch + 1

    # STOP from any state increments epoch and cancels queued work.
    s1 = sm.transition(ControlEvent.STOP)
    assert s1.accepted is True
    assert s1.session.state is SessionState.STOPPED
    assert s1.session.epoch == initial_epoch + 2
    assert s1.cancel_queued is True

    # Repeated STOP stays STOPPED and bumps epoch cleanly.
    s2 = sm.transition(ControlEvent.STOP)
    assert s2.accepted is True
    assert s2.session.state is SessionState.STOPPED
    assert s2.session.epoch == initial_epoch + 3

    # Vision callback can NEVER resume a STOPPED session.
    assert sm.transition(ControlEvent.LOCK_ACQUIRED, selected_hand="ID 07").accepted is False
    assert sm.session.state is SessionState.STOPPED

    # Manual restart returns to PAUSED on a bumped epoch.
    re = sm.transition(ControlEvent.RESTART)
    assert re.accepted is True
    assert re.session.state is SessionState.PAUSED
    assert re.session.epoch == initial_epoch + 4


@pytest.mark.parametrize(
    "state",
    [
        SessionState.PAUSED,
        SessionState.SEARCHING,
        SessionState.READY,
        SessionState.LOST,
        SessionState.STOPPED,
    ],
)
def test_pinch_outside_active_causes_no_action(state: SessionState) -> None:
    sm = ControlStateMachine(create_session(DEFAULT_SETTINGS))
    if state is SessionState.SEARCHING:
        sm.transition(ControlEvent.START)
    elif state is SessionState.READY:
        sm.transition(ControlEvent.START)
        sm.transition(ControlEvent.LOCK_ACQUIRED, selected_hand="ID 07")
    elif state is SessionState.LOST:
        sm.transition(ControlEvent.START)
        sm.transition(ControlEvent.TRACKING_LOST)
    elif state is SessionState.STOPPED:
        sm.transition(ControlEvent.STOP)

    req = ActionRequest(
        action_id="a1",
        category=ActionCategory.MOUSE_CLICK,
        epoch=sm.session.epoch,
        sequence=1,
        mode=sm.session.mode,
        target_verified=True,
    )
    decision = authorize_action(req, sm.session)
    assert decision.allowed is False
    assert "state_not_active" in decision.reason

    # Internal UI controls stay allowed in Paused/Ready.
    ui_req = ActionRequest(
        action_id="ui1",
        category=ActionCategory.UI_INTERNAL,
        epoch=sm.session.epoch,
        sequence=2,
        mode=sm.session.mode,
        target_verified=True,
    )
    assert authorize_action(ui_req, sm.session).allowed is True


def test_only_active_with_matching_lock_mode_target_and_desktop_flag_allows() -> None:
    sm = _make_active_machine()
    base = ActionRequest(
        action_id="c1",
        category=ActionCategory.MOUSE_CLICK,
        epoch=sm.session.epoch,
        sequence=1,
        mode=SessionMode.PRACTICE,
        target_verified=True,
        adapter="practice",
    )
    assert authorize_action(base, sm.session).allowed is True

    # Desktop adapter blocked while disabled.
    desktop_req = ActionRequest(
        action_id="c2",
        category=ActionCategory.MOUSE_CLICK,
        epoch=sm.session.epoch,
        sequence=2,
        mode=SessionMode.PRACTICE,
        target_verified=True,
        adapter="windows_sendinput",
    )
    assert authorize_action(desktop_req, sm.session, allow_desktop_output=False).reason == "desktop_output_disabled"

    # Unverified target rejected.
    unverified = ActionRequest("c3", ActionCategory.MOUSE_CLICK, sm.session.epoch, 3, SessionMode.PRACTICE, False)
    assert authorize_action(unverified, sm.session).reason == "target_not_verified"

    # Mode mismatch rejected.
    wrong_mode = ActionRequest("c4", ActionCategory.MOUSE_CLICK, sm.session.epoch, 4, SessionMode.KEYBOARD, True)
    assert authorize_action(wrong_mode, sm.session).reason == "mode_mismatch"

    # Duplicate sequence rejected.
    sm.record_accepted_sequence(5)
    dup = ActionRequest("c5", ActionCategory.MOUSE_CLICK, sm.session.epoch, 5, SessionMode.PRACTICE, True)
    assert authorize_action(dup, sm.session).reason == "duplicate_or_old_sequence"
