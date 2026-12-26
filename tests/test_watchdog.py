"""Deterministic tests for AERIS Phase 7 Part 7.3: frozen-camera watchdog."""

from __future__ import annotations

import threading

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
from aeris.control.watchdog import FrameWatchdog, WatchdogTimer


class _FakeClock:
    def __init__(self, now: float = 10.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _active_sm() -> ControlStateMachine:
    sm = ControlStateMachine(create_session(DEFAULT_SETTINGS, epoch=1))
    sm.transition(ControlEvent.START)
    sm.transition(ControlEvent.LOCK_ACQUIRED, selected_hand="ID 07")
    sm.transition(ControlEvent.ENABLE_ACTIVE, neutral_pose=True, user_approved=True)
    sm.set_held_inputs(("left_button",))
    return sm


def test_before_at_and_after_timeout_triggers_single_loss_event() -> None:
    clock = _FakeClock(10.0)
    sm = _active_sm()
    losses: list[str] = []
    wd = FrameWatchdog(sm, timeout_s=0.75, clock=clock, on_loss=losses.append)
    wd.arm(epoch=1)

    assert wd.record_valid_observation(epoch=1, sequence=1, timestamp_s=10.0) is True

    # Before limit
    clock.now = 10.50
    r_before = wd.check()
    assert r_before.expired is False
    assert sm.session.state is SessionState.ACTIVE

    # Exactly at limit
    clock.now = 10.75
    r_at = wd.check()
    assert r_at.expired is False
    assert sm.session.state is SessionState.ACTIVE

    # Past limit -> LOST, held inputs cleared, single loss event
    clock.now = 10.76
    r_after = wd.check()
    assert r_after.expired is True
    assert r_after.triggered_loss is True
    assert sm.session.state is SessionState.LOST
    assert sm.session.held_inputs == ()
    assert losses == ["watchdog_timeout"]

    # Repeated check must NOT emit a second loss event.
    clock.now = 12.0
    r_repeat = wd.check()
    assert r_repeat.expired is True
    assert r_repeat.triggered_loss is False
    assert len(losses) == 1

    # Ordinary action blocked after loss.
    req = ActionRequest("a1", ActionCategory.MOUSE_CLICK, 1, 2, SessionMode.PRACTICE, True)
    assert authorize_action(req, sm.session).allowed is False


def test_delayed_old_epoch_and_regressed_timestamp_cannot_reset_watchdog() -> None:
    clock = _FakeClock(20.0)
    sm = _active_sm()
    wd = FrameWatchdog(sm, timeout_s=0.5, clock=clock)
    wd.arm(epoch=1)
    assert wd.record_valid_observation(epoch=1, sequence=5, timestamp_s=20.0) is True

    # Old epoch rejected.
    assert wd.record_valid_observation(epoch=0, sequence=6, timestamp_s=20.1) is False
    # Duplicate/reordered sequence rejected.
    assert wd.record_valid_observation(epoch=1, sequence=5, timestamp_s=20.1) is False
    # Timestamp regression rejected.
    assert wd.record_valid_observation(epoch=1, sequence=6, timestamp_s=19.9) is False
    # Delayed valid-looking frame older than timeout rejected.
    clock.now = 20.6
    assert wd.record_valid_observation(epoch=1, sequence=7, timestamp_s=20.05) is False

    # Watchdog still expires on schedule.
    res = wd.check()
    assert res.expired is True
    assert sm.session.state is SessionState.LOST

    # Late frame after loss cannot reset watchdog.
    assert wd.record_valid_observation(epoch=1, sequence=8, timestamp_s=20.6) is False


def test_camera_disconnect_triggers_single_loss_event() -> None:
    sm = _active_sm()
    losses: list[str] = []
    wd = FrameWatchdog(sm, timeout_s=1.0, on_loss=losses.append)
    wd.arm(epoch=1)

    res1 = wd.notify_disconnected()
    assert res1.expired is True and res1.triggered_loss is True
    assert sm.session.state is SessionState.LOST
    assert losses == ["camera_disconnected"]

    res2 = wd.notify_disconnected()
    assert res2.triggered_loss is False
    assert len(losses) == 1


def test_independent_watchdog_timer_fires_without_new_frames() -> None:
    sm = _active_sm()
    lost_event = threading.Event()
    wd = FrameWatchdog(sm, timeout_s=0.05, on_loss=lambda _r: lost_event.set())
    wd.arm(epoch=1)
    timer = WatchdogTimer(wd, interval_s=0.01)
    timer.start()
    try:
        assert lost_event.wait(timeout=1.0)
        assert sm.session.state is SessionState.LOST
    finally:
        assert timer.stop(timeout_s=1.0) is True
