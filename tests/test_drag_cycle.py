"""Deterministic virtual-clock tests for AERIS Phase 8 Part 8.3: drag and drop."""

from __future__ import annotations

import sys

import pytest

from aeris.control.drag import DEFAULT_DRAG_HOLD_S, DragController, DragEventKind, DragState
from aeris.control.session import SessionMode
from aeris.outputs.input_ledger import InputLedger, RecordingFakeAdapter


def _make_drag() -> tuple[RecordingFakeAdapter, InputLedger, DragController]:
    adapter = RecordingFakeAdapter()
    ledger = InputLedger(adapter)
    ctrl = DragController(ledger, hold_duration_s=DEFAULT_DRAG_HOLD_S, pre_drag_max_drift=0.04)
    return adapter, ledger, ctrl


def test_449ms_arming_450ms_drag_start_and_single_drop_suppressing_click() -> None:
    adapter, ledger, ctrl = _make_drag()

    # Pinch starts at t = 1.000 on target (0.30, 0.40).
    s0 = ctrl.update(pinch_active=True, pointer_xy=(0.30, 0.40), epoch=1, sequence=1, timestamp_s=1.000, target_id="item_a")
    assert s0.state is DragState.ARMING
    assert s0.event is DragEventKind.ARMING
    assert s0.button_down_sent is False
    assert adapter.events == []

    # At 449 ms: still ARMING, slight hand jitter keeps frozen target, NO mouse-down yet.
    s449 = ctrl.update(pinch_active=True, pointer_xy=(0.31, 0.40), epoch=1, sequence=2, timestamp_s=1.449, target_id="item_a")
    assert s449.state is DragState.ARMING
    assert s449.button_down_sent is False
    assert (s449.target_x, s449.target_y) == pytest.approx((0.30, 0.40))
    assert adapter.events == []

    # At 450 ms: exactly ONE mouse-down dispatched at the captured frozen target.
    s450 = ctrl.update(pinch_active=True, pointer_xy=(0.31, 0.40), epoch=1, sequence=3, timestamp_s=1.450, target_id="item_a")
    assert s450.state is DragState.DRAGGING
    assert s450.event is DragEventKind.DRAG_START
    assert s450.button_down_sent is True
    assert s450.suppress_click is True
    assert (s450.target_x, s450.target_y) == pytest.approx((0.30, 0.40))
    assert ledger.is_owned("left_button") is True
    assert ledger.owned_epoch("left_button") == 1

    # Repeated held frames move the dragged item with ZERO extra mouse-down calls.
    for seq, pos in ((4, (0.45, 0.45)), (5, (0.60, 0.55)), (6, (0.70, 0.60))):
        mv = ctrl.update(pinch_active=True, pointer_xy=pos, epoch=1, sequence=seq, timestamp_s=1.450 + seq * 0.05, target_id="item_a")
        assert mv.state is DragState.DRAGGING
        assert mv.event is DragEventKind.DRAG_MOVE
        assert mv.button_down_sent is False
        assert mv.suppress_click is True
        assert (mv.target_x, mv.target_y) == pytest.approx(pos)

    # Release sends exactly ONE owned mouse-up and suppresses any following click.
    rel = ctrl.update(pinch_active=False, pointer_xy=(0.70, 0.60), epoch=1, sequence=7, timestamp_s=2.000, target_id="item_a")
    assert rel.state is DragState.IDLE
    assert rel.event is DragEventKind.DRAG_END
    assert rel.button_up_sent is True
    assert rel.suppress_click is True
    assert ledger.owned_inputs() == ()
    assert adapter.events == [
        ("down", "left_button", "mouse_button"),
        ("up", "left_button", "mouse_button"),
    ]
    assert ctrl.drag_start_count == 1
    assert ctrl.drag_end_count == 1


def test_moving_before_threshold_cancels_without_mouse_down() -> None:
    adapter, ledger, ctrl = _make_drag()

    ctrl.update(pinch_active=True, pointer_xy=(0.30, 0.40), epoch=1, sequence=1, timestamp_s=1.000)
    # Displacement 0.10 > 0.04 before 450 ms cancels cleanly.
    c = ctrl.update(pinch_active=True, pointer_xy=(0.40, 0.40), epoch=1, sequence=2, timestamp_s=1.200)
    assert c.state is DragState.CANCELLED
    assert c.event is DragEventKind.DRAG_CANCEL
    assert c.reason == "pre_drag_drift_exceeded"
    assert c.suppress_click is True
    assert c.button_down_sent is False
    assert adapter.events == []
    assert ledger.owned_inputs() == ()


def test_target_change_out_of_bounds_and_lost_during_drag_release_once() -> None:
    # 1. Target change during drag.
    adapter, ledger, ctrl = _make_drag()
    ctrl.update(pinch_active=True, pointer_xy=(0.30, 0.40), epoch=1, sequence=1, timestamp_s=1.000, target_id="win_a")
    ctrl.update(pinch_active=True, pointer_xy=(0.30, 0.40), epoch=1, sequence=2, timestamp_s=1.450, target_id="win_a")
    changed = ctrl.update(pinch_active=True, pointer_xy=(0.35, 0.40), epoch=1, sequence=3, timestamp_s=1.500, target_id="win_b")
    assert changed.event is DragEventKind.DRAG_CANCEL
    assert changed.reason == "target_changed"
    assert changed.button_up_sent is True
    assert changed.suppress_click is True
    assert adapter.events == [("down", "left_button", "mouse_button"), ("up", "left_button", "mouse_button")]
    assert ledger.owned_inputs() == ()

    # 2. Out-of-bounds during drag.
    adapter2, ledger2, ctrl2 = _make_drag()
    ctrl2.update(pinch_active=True, pointer_xy=(0.30, 0.40), epoch=1, sequence=1, timestamp_s=1.000)
    ctrl2.update(pinch_active=True, pointer_xy=(0.30, 0.40), epoch=1, sequence=2, timestamp_s=1.450)
    oob = ctrl2.update(pinch_active=True, pointer_xy=(1.20, 0.40), epoch=1, sequence=3, timestamp_s=1.500)
    assert oob.event is DragEventKind.DRAG_CANCEL
    assert oob.reason == "out_of_bounds"
    assert oob.button_up_sent is True
    assert adapter2.events == [("down", "left_button", "mouse_button"), ("up", "left_button", "mouse_button")]
    assert ledger2.owned_inputs() == ()

    # 3. Tracking Lost during drag.
    adapter3, ledger3, ctrl3 = _make_drag()
    ctrl3.update(pinch_active=True, pointer_xy=(0.30, 0.40), epoch=1, sequence=1, timestamp_s=1.000)
    ctrl3.update(pinch_active=True, pointer_xy=(0.30, 0.40), epoch=1, sequence=2, timestamp_s=1.450)
    lost = ctrl3.update(pinch_active=True, pointer_xy=(0.35, 0.40), epoch=1, sequence=3, timestamp_s=1.500, lock_valid=False)
    assert lost.event is DragEventKind.DRAG_CANCEL
    assert lost.reason == "lock_invalid"
    assert lost.button_up_sent is True
    assert adapter3.events == [("down", "left_button", "mouse_button"), ("up", "left_button", "mouse_button")]
    assert ledger3.owned_inputs() == ()


def test_no_stale_drag_after_resume_on_new_epoch() -> None:
    adapter, _ledger, ctrl = _make_drag()
    ctrl.update(pinch_active=True, pointer_xy=(0.30, 0.40), epoch=1, sequence=1, timestamp_s=1.000)
    ctrl.update(pinch_active=True, pointer_xy=(0.30, 0.40), epoch=1, sequence=2, timestamp_s=1.450)
    assert len(adapter.events) == 1

    # Resume on epoch 2 with pinch STILL held closed -> releases old drag & blocks new drag.
    e2_a = ctrl.update(pinch_active=True, pointer_xy=(0.30, 0.40), epoch=2, sequence=1, timestamp_s=2.000)
    e2_b = ctrl.update(pinch_active=True, pointer_xy=(0.30, 0.40), epoch=2, sequence=2, timestamp_s=2.600)
    assert e2_a.reason == "awaiting_open_after_cancel"
    assert e2_b.reason == "awaiting_open_after_cancel"
    assert e2_a.button_down_sent is False
    assert e2_b.button_down_sent is False
    assert adapter.events == [("down", "left_button", "mouse_button"), ("up", "left_button", "mouse_button")]

    # Opening re-arms cleanly.
    rearmed = ctrl.update(pinch_active=False, pointer_xy=(0.30, 0.40), epoch=2, sequence=3, timestamp_s=2.700)
    assert rearmed.reason == "rearmed_after_open"


def test_dispatch_failure_release_latch_and_os_adapter_guard() -> None:
    had_cv2 = "cv2" in sys.modules

    # Press failure does not record ownership.
    fail_down = RecordingFakeAdapter(fail_press_ids={"left_button"})
    l1 = InputLedger(fail_down)
    c1 = DragController(l1)
    c1.update(pinch_active=True, pointer_xy=(0.30, 0.40), epoch=1, sequence=1, timestamp_s=1.000)
    res = c1.update(pinch_active=True, pointer_xy=(0.30, 0.40), epoch=1, sequence=2, timestamp_s=1.450)
    assert res.event is DragEventKind.DRAG_CANCEL
    assert res.reason == "down_dispatch_failed"
    assert l1.owned_inputs() == ()

    # Release exception latches desktop disabled and blocks future drag.
    fail_up = RecordingFakeAdapter(raise_on_release_ids={"left_button"})
    l2 = InputLedger(fail_up)
    c2 = DragController(l2)
    c2.update(pinch_active=True, pointer_xy=(0.30, 0.40), epoch=1, sequence=1, timestamp_s=1.000)
    c2.update(pinch_active=True, pointer_xy=(0.30, 0.40), epoch=1, sequence=2, timestamp_s=1.450)
    rel = c2.update(pinch_active=False, pointer_xy=(0.40, 0.40), epoch=1, sequence=3, timestamp_s=1.600)
    assert rel.reason == "release_failed_latched"
    assert l2.desktop_latched_disabled is True

    blocked = c2.update(pinch_active=True, pointer_xy=(0.40, 0.40), epoch=1, sequence=4, timestamp_s=2.000)
    assert blocked.reason == "release_failure_latched"

    # OS adapter blocked before Part 8.5.
    a3 = RecordingFakeAdapter()
    c3 = DragController(InputLedger(a3))
    os_blk = c3.update(pinch_active=True, pointer_xy=(0.3, 0.3), epoch=1, sequence=1, timestamp_s=1.0, mode=SessionMode.DESKTOP, adapter="windows_sendinput")
    assert os_blk.reason == "os_adapter_disabled_until_8_5"

    assert ("cv2" in sys.modules) == had_cv2
    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules
