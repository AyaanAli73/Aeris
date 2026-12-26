"""Deterministic tests for Phase 13 Part 13.3: one-hand 3D Rotate & Move."""

from __future__ import annotations

import math
import sys

from aeris.control.session import SessionMode, SessionState
from aeris.control.viewer_gestures import (
    MAX_PAN,
    MAX_ROT_X,
    MIN_ROT_X,
    OneHandViewerController,
    TransformPose,
)
from aeris.ui.model_viewer import INITIAL_VIEWER_STATE, apply_viewer_command


def test_rotate_relative_reverse_clamp_release_and_no_side_effects() -> None:
    had_cv2 = "cv2" in sys.modules
    ctrl = OneHandViewerController(tool="rotate", rotate_sensitivity=2.0)

    # Anchor captured on pinch entry without jumping.
    r0 = ctrl.step(pointer_xy=(0.50, 0.50), pinch_active=True, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D, lock_valid=True)
    assert r0.active and not r0.emitted and r0.pose == TransformPose()
    assert not r0.dispatches_desktop_pointer and not r0.changes_slides

    # Relative move rotates model and sends safe set_transform message.
    r1 = ctrl.step(pointer_xy=(0.70, 0.40), pinch_active=True, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D, lock_valid=True)
    assert r1.emitted and r1.command is not None
    assert math.isclose(r1.pose.rot_y, TransformPose().rot_y + 0.40, abs_tol=1e-9)
    assert math.isclose(r1.pose.rot_x, TransformPose().rot_x - 0.20, abs_tol=1e-9)
    assert not r1.dispatches_desktop_pointer and not r1.changes_slides

    # Verify compatibility with ModelViewer's strict message validator.
    v_state, v_check = apply_viewer_command(INITIAL_VIEWER_STATE, r1.command)
    assert v_check.ok and math.isclose(v_state.rot_y, r1.pose.rot_y, abs_tol=1e-9)

    # Reverse direction back to anchor restores EXACT starting pose (zero drift).
    r_rev = ctrl.step(pointer_xy=(0.50, 0.50), pinch_active=True, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D, lock_valid=True)
    assert math.isclose(r_rev.pose.rot_y, TransformPose().rot_y, abs_tol=1e-9)
    assert math.isclose(r_rev.pose.rot_x, TransformPose().rot_x, abs_tol=1e-9)

    # Boundary clamp on rot_x.
    r_hi = ctrl.step(pointer_xy=(0.50, 5.0), pinch_active=True, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D, lock_valid=True)
    r_lo = ctrl.step(pointer_xy=(0.50, -5.0), pinch_active=True, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D, lock_valid=True)
    assert r_hi.pose.rot_x == MAX_ROT_X
    assert r_lo.pose.rot_x == MIN_ROT_X

    # Release freezes transform; subsequent movement does not alter pose.
    frozen = ctrl.pose
    r_rel = ctrl.step(pointer_xy=(0.80, 0.20), pinch_active=False, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D, lock_valid=True)
    assert not r_rel.active and not r_rel.emitted and r_rel.pose == frozen
    r_after = ctrl.step(pointer_xy=(0.10, 0.90), pinch_active=False, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D, lock_valid=True)
    assert not r_after.emitted and r_after.pose == frozen

    assert ("cv2" in sys.modules) == had_cv2


def test_move_clamp_tool_change_lock_loss_wrong_mode_and_reset() -> None:
    ctrl = OneHandViewerController(tool="move", move_sensitivity=2.0)

    # Start Move pinch & pan right/up (y smaller -> pan_y positive).
    ctrl.step(pointer_xy=(0.50, 0.50), pinch_active=True, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D, lock_valid=True)
    r_mv = ctrl.step(pointer_xy=(0.75, 0.25), pinch_active=True, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D, lock_valid=True)
    assert r_mv.emitted
    assert math.isclose(r_mv.pose.pan_x, 0.50, abs_tol=1e-9)
    assert math.isclose(r_mv.pose.pan_y, 0.50, abs_tol=1e-9)
    assert r_mv.pose.rot_x == TransformPose().rot_x  # Rotate untouched in Move mode

    # Boundary clamp on pan.
    r_clamp = ctrl.step(pointer_xy=(5.0, -5.0), pinch_active=True, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D, lock_valid=True)
    assert r_clamp.pose.pan_x == MAX_PAN and r_clamp.pose.pan_y == MAX_PAN

    # Tool change clears active gesture and requires open release before dragging again.
    r_tc = ctrl.step(pointer_xy=(0.60, 0.60), pinch_active=True, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D, lock_valid=True, tool="rotate")
    assert not r_tc.emitted and r_tc.reason == "awaiting_open_release"

    # Wrong mode (SLIDES / DESKTOP) never emits commands.
    ctrl.step(pointer_xy=(0.50, 0.50), pinch_active=False, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D, lock_valid=True)
    for bad_mode in (SessionMode.SLIDES, SessionMode.DESKTOP, SessionMode.PRACTICE):
        r_bad = ctrl.step(pointer_xy=(0.60, 0.60), pinch_active=True, epoch=1, session_state=SessionState.ACTIVE, mode=bad_mode, lock_valid=True)
        assert not r_bad.emitted and r_bad.reason == "wrong_mode"
        assert not r_bad.dispatches_desktop_pointer and not r_bad.changes_slides

    # Lost lock & new epoch prevent jump on reacquisition.
    ctrl.step(pointer_xy=(0.50, 0.50), pinch_active=False, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D, lock_valid=True)
    ctrl.step(pointer_xy=(0.50, 0.50), pinch_active=True, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D, lock_valid=True)
    before_loss = ctrl.pose
    r_loss = ctrl.step(pointer_xy=(0.90, 0.90), pinch_active=True, epoch=1, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D, lock_valid=False)
    assert not r_loss.emitted and r_loss.pose == before_loss
    r_ep = ctrl.step(pointer_xy=(0.10, 0.10), pinch_active=True, epoch=2, session_state=SessionState.ACTIVE, mode=SessionMode.VIEWER_3D, lock_valid=True)
    assert not r_ep.emitted and r_ep.pose == before_loss

    # Reset restores exact known starting view.
    r_rst = ctrl.reset_view()
    assert r_rst.emitted and r_rst.pose == TransformPose()
    assert r_rst.command == {"action": "reset"}
