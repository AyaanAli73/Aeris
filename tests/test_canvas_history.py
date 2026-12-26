"""Deterministic & offscreen Qt tests for Phase 10 Part 10.4: canvas tools."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from aeris.control.strokes import Stroke, StrokePoint
from aeris.services.stroke_history import StrokeHistory, hit_test_stroke
from aeris.ui.canvas import AirCanvasPanel, CanvasTool


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def _triangle() -> tuple[Stroke, Stroke, Stroke]:
    s1 = Stroke("tri-1", "blank_canvas", (StrokePoint(0.2, 0.8), StrokePoint(0.8, 0.8)))  # bottom
    s2 = Stroke("tri-2", "blank_canvas", (StrokePoint(0.8, 0.8), StrokePoint(0.5, 0.2)))  # right
    s3 = Stroke("tri-3", "blank_canvas", (StrokePoint(0.5, 0.2), StrokePoint(0.2, 0.8)))  # left
    return s1, s2, s3


def test_triangle_erase_one_side_undo_redo_and_new_edit_invalidates_redo() -> None:
    hist = StrokeHistory()
    s1, s2, s3 = _triangle()
    for s in (s1, s2, s3):
        hist.add_stroke("blank_canvas", s)
    assert [s.stroke_id for s in hist.strokes("blank_canvas")] == ["tri-1", "tri-2", "tri-3"]

    # Hit test near threshold: just inside hits bottom side (0.50, 0.82); just outside misses (0.50, 0.86).
    assert hit_test_stroke(0.50, 0.82, hist.strokes("blank_canvas"), tolerance=0.025) == s1
    assert hit_test_stroke(0.50, 0.86, hist.strokes("blank_canvas"), tolerance=0.025) is None

    # Erase bottom side (s1).
    erased = hist.erase_at("blank_canvas", 0.50, 0.80, tolerance=0.025)
    assert erased is not None and erased.stroke_id == "tri-1"
    assert [s.stroke_id for s in hist.strokes("blank_canvas")] == ["tri-2", "tri-3"]

    # Acceptance criterion: Undo restores exact erased side with original stable ID.
    assert hist.undo("blank_canvas") is True
    assert [s.stroke_id for s in hist.strokes("blank_canvas")] == ["tri-1", "tri-2", "tri-3"]

    # Redo erases it again.
    assert hist.redo("blank_canvas") is True
    assert [s.stroke_id for s in hist.strokes("blank_canvas")] == ["tri-2", "tri-3"]

    # Undo then add a brand-new edit -> Redo stack MUST be invalidated.
    assert hist.undo("blank_canvas") is True
    assert hist.can_redo("blank_canvas") is True
    s4 = Stroke("new-4", "blank_canvas", (StrokePoint(0.1, 0.1), StrokePoint(0.2, 0.2)))
    hist.add_stroke("blank_canvas", s4)
    assert hist.can_redo("blank_canvas") is False
    assert len(hist.strokes("blank_canvas")) == 4

    # Separate slide annotation stays completely isolated.
    slide_stroke = Stroke("sl-1", "slide_02", (StrokePoint(0.3, 0.3), StrokePoint(0.6, 0.3)))
    hist.add_stroke("slide_02", slide_stroke)
    assert len(hist.strokes("slide_01")) == 0
    assert len(hist.strokes("slide_02")) == 1
    assert len(hist.strokes("blank_canvas")) == 4


def test_air_canvas_panel_clear_cancel_confirm_tools_and_no_os_leak() -> None:
    had_cv2 = "cv2" in sys.modules
    app = _ensure_app()
    confirm_answers: list[bool] = [False, True]
    panel = AirCanvasPanel(
        document_id="slide_01",
        confirm_clear_fn=lambda: confirm_answers.pop(0),
    )
    panel.resize(1280, 720)
    panel.show()
    app.processEvents()

    for s in _triangle():
        panel.add_stroke(s)
    assert len(panel.strokes()) == 3
    assert panel.undo_btn.isEnabled() is True

    # Pen color, width, and tool switch.
    panel.set_pen_color("#F59E0B", "Amber")
    panel.set_pen_width(6.0)
    panel.set_tool(CanvasTool.ERASER)
    assert panel.active_tool is CanvasTool.ERASER

    # Cancel Clear keeps all strokes.
    assert panel.request_clear() is False
    assert len(panel.strokes()) == 3
    assert "cancelled" in panel.status_label.text().lower()

    # Confirm Clear empties document, and Undo restores all 3 strokes.
    assert panel.request_clear() is True
    assert len(panel.strokes()) == 0
    assert panel.undo() is True
    assert len(panel.strokes()) == 3

    assert ("cv2" in sys.modules) == had_cv2
    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules
    panel.close()
