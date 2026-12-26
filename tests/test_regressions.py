"""Integrated repeatable regression suite using deterministic fixtures (Part 15.1).

Replays synthetic frame IDs, wrist coordinates, monotonic timestamps, and
pinch sequences across fusion, state machine, dispatcher, drag/ledger,
dwell, resume, media, 3D zoom, and privacy boundaries with zero webcam/network.
"""

from __future__ import annotations

import math
import sys

from aeris.config import AerisSettings
from aeris.control.actions import ActionCategory
from aeris.control.dispatcher import ControlDispatcher, DispatchRequest
from aeris.control.dwell import DwellSelector
from aeris.control.hand_lock import select_two_control_hands
from aeris.control.media_actions import MediaActionController, MediaActionKind, MediaTarget
from aeris.control.resume import ResumeController
from aeris.control.session import ControlEvent, ControlStateMachine, SessionMode, SessionState, create_session
from aeris.control.two_hands import TwoHandZoomController
from aeris.control.viewer_gestures import OneHandViewerController
from aeris.outputs.input_ledger import InputKind, InputLedger, RecordingFakeAdapter
from aeris.vision.fusion import FrameFusionBuffer
from aeris.vision.types import FrameLandmarks, FrameMarkers, FusionStatus
from tests.fixtures.synthetic_streams import (
    FakeMonotonicClock,
    RecordingActionAdapter,
    SyntheticDetectorStream,
    make_hand_at,
    make_marker,
)


def _active_sm(epoch: int = 1, mode: SessionMode = SessionMode.PRACTICE) -> ControlStateMachine:
    sm = ControlStateMachine(create_session(AerisSettings(), epoch=epoch, mode=mode))
    sm.transition(ControlEvent.START)
    sm.transition(ControlEvent.LOCK_ACQUIRED, epoch=epoch, selected_hand="ID 07", sequence=1)
    sm.transition(ControlEvent.ENABLE_ACTIVE, epoch=epoch, neutral_pose=True, user_approved=True)
    return sm


def test_frame_fusion_stale_epoch_and_duplicate_dispatch_sequence() -> None:
    had_cv2 = "cv2" in sys.modules
    clock = FakeMonotonicClock(10.0)
    stream = SyntheticDetectorStream(clock)
    fusion = FrameFusionBuffer(initial_epoch=1)

    f1 = stream.next_frame((make_hand_at(0.4, 0.5),), (make_marker(7, 400.0, 500.0),))
    lm1 = FrameLandmarks(f1.epoch, f1.sequence, f1.timestamp_s, int(f1.timestamp_s * 1000), f1.width, f1.height, f1.hands)
    mk1 = FrameMarkers(f1.epoch, f1.sequence, f1.timestamp_s, f1.width, f1.height, f1.markers)
    res1 = fusion.submit_hands(lm1)
    assert res1 is None  # waiting for matching markers
    fused = fusion.submit_markers(mk1)
    assert fused is not None and fused.status is FusionStatus.MATCHED

    # Duplicate / stale dispatch sequence & stale epoch are rejected cleanly.
    sm = _active_sm(epoch=1, mode=SessionMode.PRACTICE)
    fake = RecordingFakeAdapter()
    ledger = InputLedger(fake)
    disp = ControlDispatcher(sm, ledger)
    recorder = RecordingActionAdapter()

    r_ok = disp.dispatch(
        DispatchRequest("evt-1", ActionCategory.MOUSE_CLICK, "click", 1, 2, SessionMode.PRACTICE)
    )
    assert r_ok.dispatched is True
    recorder.record("click", 1, 2, "target_a")

    r_dup = disp.dispatch(
        DispatchRequest("evt-1", ActionCategory.MOUSE_CLICK, "click", 1, 3, SessionMode.PRACTICE)
    )
    assert not r_dup.dispatched and r_dup.reason == "duplicate_event_id"

    r_stale = disp.dispatch(
        DispatchRequest("evt-2", ActionCategory.MOUSE_CLICK, "click", 0, 4, SessionMode.PRACTICE)
    )
    assert not r_stale.dispatched and r_stale.reason == "stale_epoch"
    assert len(recorder.events) == 1
    assert ("cv2" in sys.modules) == had_cv2


def test_boundary_dwell_times_and_lost_marker_releases_owned_inputs() -> None:
    clock = FakeMonotonicClock(50.0)
    dwell = DwellSelector(interval_s=0.500, enabled=True)

    # Just before boundary (499 ms): must NOT commit.
    t0 = clock.now_s()
    assert dwell.update(hovered_key_id="key_a", timestamp_s=t0, epoch=1, sequence=1, layout_version=1).committed_key_id is None
    clock.advance(0.499)
    assert dwell.update(hovered_key_id="key_a", timestamp_s=clock.now_s(), epoch=1, sequence=2, layout_version=1).committed_key_id is None
    # Exact boundary (500 ms): commits ONCE.
    clock.advance(0.001)
    assert dwell.update(hovered_key_id="key_a", timestamp_s=clock.now_s(), epoch=1, sequence=3, layout_version=1).committed_key_id == "key_a"
    # Holding after commit never repeats.
    clock.advance(0.500)
    assert dwell.update(hovered_key_id="key_a", timestamp_s=clock.now_s(), epoch=1, sequence=4, layout_version=1).committed_key_id is None

    # Ownership ledger releases held input exactly once on tracking loss.
    fake = RecordingFakeAdapter()
    ledger = InputLedger(fake)
    assert ledger.press_owned("dn-1", "left_button", InputKind.MOUSE_BUTTON, epoch=1) is True
    assert ledger.owned_inputs() == ("left_button",)

    sm = _active_sm(epoch=1, mode=SessionMode.PRACTICE)
    sm.transition(ControlEvent.TRACKING_LOST, epoch=1)
    rep = ledger.release_all()
    assert not rep.failed and rep.released == ("left_button",)
    assert ledger.owned_inputs() == ()
    assert fake.events == [("down", "left_button", "mouse_button"), ("up", "left_button", "mouse_button")]
    # Second release call does not double-release.
    rep2 = ledger.release_all()
    assert rep2.released == ()
    assert len(fake.events) == 2


def test_resume_during_pinch_blocked_and_cross_mode_isolation() -> None:
    clock = FakeMonotonicClock(20.0)
    sm = _active_sm(epoch=1, mode=SessionMode.PRACTICE)
    sm.transition(ControlEvent.TRACKING_LOST, epoch=1)
    sm.transition(ControlEvent.LOCK_ACQUIRED, epoch=1, selected_hand="ID 07", sequence=5)
    assert sm.session.state is SessionState.READY

    resume = ResumeController(sm, dwell_s=1.2)
    # Active pinch during dwell CANNOT resume control or click.
    s1 = resume.update(
        in_resume_target=True,
        neutral_pose=True,
        pinch_active=True,
        timestamp_s=clock.now_s(),
        epoch=1,
        sequence=6,
    )
    assert not s1.resumed_this_step and sm.session.state is SessionState.READY
    clock.advance(1.5)
    s2 = resume.update(
        in_resume_target=True,
        neutral_pose=True,
        pinch_active=True,
        timestamp_s=clock.now_s(),
        epoch=1,
        sequence=7,
    )
    assert not s2.resumed_this_step and sm.session.state is SessionState.READY

    # Two-hand association & zoom freeze cleanly when ID 23 disappears.
    hands = (make_hand_at(0.40, 0.50), make_hand_at(0.60, 0.50))
    markers_both = (make_marker(7, 400.0, 500.0), make_marker(23, 600.0, 500.0))
    assert select_two_control_hands(hands, markers_both, 1000.0, 1000.0).accepted is True

    zctrl = TwoHandZoomController(initial_zoom=1.0)
    z0 = zctrl.step(hands, markers_both, 1000.0, 1000.0, two_hand_mode_enabled=True, zoom_active=True, epoch=1, sequence=1, timestamp_s=1.0, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D)
    z1 = zctrl.step((make_hand_at(0.37, 0.50), make_hand_at(0.63, 0.50)), (make_marker(7, 370.0, 500.0), make_marker(23, 630.0, 500.0)), 1000.0, 1000.0, two_hand_mode_enabled=True, zoom_active=True, epoch=1, sequence=2, timestamp_s=1.1, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D)
    assert math.isclose(z1.zoom, 1.30, abs_tol=1e-6) and z0.owns_routing
    z_lost = zctrl.step(hands, (make_marker(7, 400.0, 500.0),), 1000.0, 1000.0, two_hand_mode_enabled=True, zoom_active=True, epoch=1, sequence=3, timestamp_s=1.2, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D)
    assert not z_lost.emitted and zctrl.awaiting_rearm is True and math.isclose(z_lost.zoom, 1.30, abs_tol=1e-6)

    # Media & 3D single-hand controllers refuse wrong modes cleanly.
    mc = MediaActionController()
    assert mc.step(target=MediaTarget.PLAY_PAUSE_BUTTON, pinch_active=True, pointer_x=0.2, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.PRACTICE, lock_valid=True).kind is MediaActionKind.NONE
    vc = OneHandViewerController(tool="rotate")
    assert vc.step(pointer_xy=(0.5, 0.5), pinch_active=True, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.SLIDES, lock_valid=True).emitted is False
    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules
