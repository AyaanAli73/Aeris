"""Deterministic & offscreen Qt tests for Phase 10 Part 10.3: pointer & pen."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from aeris.control.strokes import PointerPenController
from aeris.ui.slide_overlay import SlideOverlay
from aeris.ui.slides import SlideTool, SlideViewerPanel


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def test_long_horizontal_draw_stroke_leaves_slide_in_place() -> None:
    app = _ensure_app()
    panel = SlideViewerPanel()
    panel.resize(1280, 720)
    panel.show()
    app.processEvents()

    panel.pause_btn.click()
    panel.select_tool(SlideTool.DRAW)
    slide_id = panel.model.current_slide.slide_id
    pen = PointerPenController()

    # Long horizontal stroke across 80% of canvas while Draw owns input.
    seq = 1
    for i in range(9):
        x = 0.10 + i * 0.10
        res = pen.update(tool="draw", slide_id=slide_id, pointer_xy=(x, 0.50), pinch_active=True, epoch=1, sequence=seq)
        # Also feed the same sweep to SlideViewerPanel swipe detector -> MUST NOT change slide!
        panel.handle_swipe_frame(x, 0.50, timestamp_s=1.0 + i * 0.05, epoch=1, sequence=seq)
        seq += 1
        assert res.slide_change_blocked is True

    done = pen.update(tool="draw", slide_id=slide_id, pointer_xy=(0.90, 0.50), pinch_active=False, epoch=1, sequence=seq)
    assert done.completed_stroke is not None
    assert len(done.completed_stroke.points) == 9
    assert done.completed_stroke.closed_reason == "released"
    # Acceptance criterion: slide stayed at index 0!
    assert panel.model.current_index == 0
    panel.close()


def test_loss_halfway_resume_still_pinched_next_stroke_and_point_mode() -> None:
    pen = PointerPenController()

    # Start stroke 1.
    r1 = pen.update(tool="draw", slide_id="slide_01", pointer_xy=(0.20, 0.30), pinch_active=True, epoch=1, sequence=1)
    s1_id = r1.active_stroke_id
    pen.update(tool="draw", slide_id="slide_01", pointer_xy=(0.40, 0.30), pinch_active=True, epoch=1, sequence=2)

    # Tracking loss halfway ends stroke 1 at the last valid point (0.40, 0.30).
    lost = pen.update(tool="draw", slide_id="slide_01", pointer_xy=(0.90, 0.90), pinch_active=True, epoch=1, sequence=3, lock_valid=False)
    assert lost.completed_stroke is not None
    assert lost.completed_stroke.stroke_id == s1_id
    assert lost.completed_stroke.closed_reason == "tracking_loss"
    assert (lost.completed_stroke.points[-1].x, lost.completed_stroke.points[-1].y) == pytest.approx((0.40, 0.30))

    # Resuming while STILL pinched must NOT join old stroke or start a new one.
    held = pen.update(tool="draw", slide_id="slide_01", pointer_xy=(0.60, 0.30), pinch_active=True, epoch=1, sequence=4)
    assert held.active_stroke_id is None
    assert held.reason == "awaiting_open_after_loss"

    # Releasing re-arms; next pinch starts a SEPARATE stroke.
    pen.update(tool="draw", slide_id="slide_01", pointer_xy=(0.60, 0.30), pinch_active=False, epoch=1, sequence=5)
    s2 = pen.update(tool="draw", slide_id="slide_01", pointer_xy=(0.60, 0.60), pinch_active=True, epoch=1, sequence=6)
    assert s2.active_stroke_id is not None and s2.active_stroke_id != s1_id
    pen.update(tool="draw", slide_id="slide_01", pointer_xy=(0.70, 0.60), pinch_active=False, epoch=1, sequence=7)

    strokes = pen.strokes_for_slide("slide_01")
    assert len(strokes) == 2
    assert strokes[0].stroke_id != strokes[1].stroke_id

    # Point mode moves laser dot ONLY — zero strokes edited, zero clicks.
    pt = pen.update(tool="point", slide_id="slide_01", pointer_xy=(0.50, 0.50), pinch_active=True, epoch=1, sequence=8)
    assert pt.pointer_pos == (0.50, 0.50)
    assert pt.active_stroke_id is None
    assert pt.click_blocked is True
    assert len(pen.strokes_for_slide("slide_01")) == 2

    # Switching to Slides clears pointer dot cleanly.
    sw = pen.update(tool="slides", slide_id="slide_01", pointer_xy=(0.50, 0.50), pinch_active=False, epoch=1, sequence=9)
    assert sw.pointer_pos is None


def test_slide_overlay_resize_alignment_offscreen_qt() -> None:
    had_cv2 = "cv2" in sys.modules
    app = _ensure_app()
    overlay = SlideOverlay()
    pen = PointerPenController()

    pen.update(tool="draw", slide_id="slide_01", pointer_xy=(0.10, 0.20), pinch_active=True, epoch=1, sequence=1)
    done = pen.update(tool="draw", slide_id="slide_01", pointer_xy=(0.80, 0.80), pinch_active=False, epoch=1, sequence=2)
    assert done.completed_stroke is not None

    overlay.resize(960, 600)
    overlay.set_state(strokes=(done.completed_stroke,), pointer_pos=(0.5, 0.5))
    overlay.show()
    app.processEvents()
    p_small = overlay._to_qpoint(0.5, 0.5)

    overlay.resize(1366, 768)
    app.processEvents()
    p_large = overlay._to_qpoint(0.5, 0.5)
    assert p_large.x() > p_small.x() and p_large.y() > p_small.y()

    assert ("cv2" in sys.modules) == had_cv2
    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules
    overlay.close()
