"""Deterministic tests for AERIS Phase 11 Part 11.2: offline voice commands."""

from __future__ import annotations

import sys

from aeris.config import DEFAULT_SETTINGS
from aeris.control.dispatcher import ControlDispatcher
from aeris.control.session import (
    ControlEvent,
    ControlStateMachine,
    SessionMode,
    SessionState,
    create_session,
)
from aeris.control.voice_commands import LocalVoiceCommand, parse_local_voice_command
from aeris.outputs.input_ledger import InputKind, InputLedger, RecordingFakeAdapter


def _active_dispatcher(mode: SessionMode = SessionMode.SLIDES) -> tuple[ControlStateMachine, RecordingFakeAdapter, InputLedger, ControlDispatcher]:
    sm = ControlStateMachine(create_session(DEFAULT_SETTINGS, epoch=1, mode=mode))
    sm.transition(ControlEvent.START)
    sm.transition(ControlEvent.LOCK_ACQUIRED, selected_hand="ID 07")
    sm.transition(ControlEvent.ENABLE_ACTIVE, neutral_pose=True, user_approved=True)
    adapter = RecordingFakeAdapter()
    ledger = InputLedger(adapter)
    disp = ControlDispatcher(sm, ledger)
    return sm, adapter, ledger, disp


def test_exact_english_and_hinglish_slide_command_works_offline_once() -> None:
    had_cv2 = "cv2" in sys.modules
    _sm, _adapter, _ledger, disp = _active_dispatcher(SessionMode.SLIDES)
    executed: list[LocalVoiceCommand] = []

    p1 = parse_local_voice_command("  Next Slide! ", event_id="v1", epoch=1, sequence=1, mode=SessionMode.SLIDES)
    assert p1.command is LocalVoiceCommand.NEXT_SLIDE and p1.needs_review is False
    d1 = disp.dispatch_voice_command(p1, on_execute=executed.append)
    assert d1.dispatched is True

    # Repeated command produces ZERO second advance.
    d_dup = disp.dispatch_voice_command(p1, on_execute=executed.append)
    assert d_dup.dispatched is False and d_dup.reason == "duplicate_event_id"

    # Hindi / Hinglish equivalent.
    p_hi = parse_local_voice_command("Agli slide.", event_id="v2", epoch=1, sequence=2, mode=SessionMode.SLIDES)
    assert p_hi.command is LocalVoiceCommand.NEXT_SLIDE
    assert disp.dispatch_voice_command(p_hi, on_execute=executed.append).dispatched is True

    p_prev = parse_local_voice_command("Pichli slide", event_id="v3", epoch=1, sequence=3, mode=SessionMode.SLIDES)
    assert p_prev.command is LocalVoiceCommand.PREV_SLIDE
    assert disp.dispatch_voice_command(p_prev, on_execute=executed.append).dispatched is True

    assert executed == [
        LocalVoiceCommand.NEXT_SLIDE,
        LocalVoiceCommand.NEXT_SLIDE,
        LocalVoiceCommand.PREV_SLIDE,
    ]
    assert ("cv2" in sys.modules) == had_cv2
    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules


def test_negation_similar_words_unknown_intents_and_wrong_mode() -> None:
    _sm, _adapter, _ledger, disp = _active_dispatcher(SessionMode.SLIDES)
    executed: list[LocalVoiceCommand] = []

    # Negations must always be flagged for review and do nothing.
    for idx, phrase in enumerate(("do not next slide", "don't pause", "next slide mat karo", "no undo"), start=1):
        prop = parse_local_voice_command(phrase, event_id=f"neg-{idx}", epoch=1, sequence=idx, mode=SessionMode.SLIDES)
        assert prop.command is LocalVoiceCommand.NONE
        assert prop.needs_review is True
        assert prop.reason == "negated_command"
        assert disp.dispatch_voice_command(prop, on_execute=executed.append).dispatched is False

    # Similar words & unknown intents do nothing.
    for idx, phrase in enumerate(
        ("text slide", "next glide", "paws", "which day had the most visits?", "next slide open cmd"),
        start=10,
    ):
        prop = parse_local_voice_command(phrase, event_id=f"unk-{idx}", epoch=1, sequence=idx, mode=SessionMode.SLIDES)
        assert prop.command is LocalVoiceCommand.NONE
        assert prop.needs_review is True
        assert disp.dispatch_voice_command(prop, on_execute=executed.append).dispatched is False

    # Wrong mode: "next slide" rejected in DESKTOP and DRAW.
    for bad_mode in (SessionMode.DESKTOP, SessionMode.DRAW):
        p_wrong = parse_local_voice_command("next slide", event_id=f"wm-{bad_mode.value}", epoch=1, sequence=20, mode=bad_mode)
        assert p_wrong.needs_review is True and p_wrong.reason == "command_not_allowed_for_mode"

    # Outdated transcript (stale epoch) rejected.
    p_old = parse_local_voice_command("next slide", event_id="old-ep", epoch=0, sequence=30, mode=SessionMode.SLIDES)
    assert disp.dispatch_voice_command(p_old, on_execute=executed.append).reason == "stale_epoch"

    assert executed == []


def test_voice_pause_releases_owned_inputs_without_replacing_stop() -> None:
    sm, adapter, ledger, disp = _active_dispatcher(SessionMode.SLIDES)
    assert ledger.press_owned("drag-1", "left_button", InputKind.MOUSE_BUTTON, epoch=1) is True

    p_pause = parse_local_voice_command("ruko!", event_id="vp-1", epoch=1, sequence=1, mode=SessionMode.SLIDES)
    assert p_pause.command is LocalVoiceCommand.PAUSE and p_pause.needs_review is False

    dec = disp.dispatch_voice_command(p_pause)
    assert dec.dispatched is True and dec.reason == "voice_paused"
    assert sm.session.state is SessionState.PAUSED  # never substitutes for STOPPED
    assert ledger.owned_inputs() == ()
    assert adapter.events == [
        ("down", "left_button", "mouse_button"),
        ("up", "left_button", "mouse_button"),
    ]
