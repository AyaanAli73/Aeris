"""Deterministic & offscreen Qt tests for Phase 10 Part 10.1: offline slides."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from aeris.ui.slides import SlideTool, SlideViewerPanel, load_local_slides


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def test_offline_slides_load_navigate_first_last_and_number() -> None:
    had_cv2 = "cv2" in sys.modules
    slides = load_local_slides()
    assert len(slides) == 3

    app = _ensure_app()
    panel = SlideViewerPanel(slides)
    panel.resize(1366, 768)
    panel.show()
    app.processEvents()

    # Starts Paused at Slide 1 / 3.
    assert panel.model.paused is True
    assert panel.slide_number_label.text() == "Slide 1 / 3"
    assert panel.prev_btn.isEnabled() is False

    # Cannot go before first slide.
    panel.prev_slide()
    assert panel.slide_number_label.text() == "Slide 1 / 3"

    # Navigate to Slide 2 / 3 and Slide 3 / 3.
    panel.next_slide()
    assert panel.slide_number_label.text() == "Slide 2 / 3"
    panel.next_slide()
    assert panel.slide_number_label.text() == "Slide 3 / 3"
    assert panel.next_btn.isEnabled() is False

    # Cannot go past last slide.
    panel.next_slide()
    assert panel.slide_number_label.text() == "Slide 3 / 3"

    # Original slide payloads stay immutable.
    assert panel.model.slides[0].title == slides[0].title
    assert ("cv2" in sys.modules) == had_cv2
    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules
    panel.close()


def test_switch_tools_physical_and_dwell_clears_pending_gesture() -> None:
    app = _ensure_app()
    panel = SlideViewerPanel(dwell_interval_s=0.850)
    panel.resize(1366, 768)
    panel.show()
    app.processEvents()

    # Resume so gestures may start in Slides mode.
    panel.pause_btn.click()
    assert panel.model.paused is False

    gen0 = panel.model.begin_gesture("g1", SlideTool.SLIDES)
    assert gen0 == 0
    assert panel.model.can_complete_gesture("g1", gen0, SlideTool.SLIDES) is True

    # Physical switch to Point clears pending gesture & increments generation.
    panel.tool_buttons[SlideTool.POINT].click()
    assert panel.model.active_tool is SlideTool.POINT
    assert panel.model.mode_generation == 1
    assert panel.model.pending_gesture_id is None
    assert panel.model.can_complete_gesture("g1", gen0, SlideTool.SLIDES) is False

    # Fake-clock dwell switches Point -> Draw without a physical mouse.
    r0 = panel.update_toolbar_dwell(SlideTool.DRAW, timestamp_s=1.000, epoch=1, sequence=1)
    assert r0.committed_key_id is None
    r849 = panel.update_toolbar_dwell(SlideTool.DRAW, timestamp_s=1.849, epoch=1, sequence=2)
    assert r849.committed_key_id is None
    assert panel.model.active_tool is SlideTool.POINT
    assert panel.dwell_bar.value() >= 99

    r850 = panel.update_toolbar_dwell(SlideTool.DRAW, timestamp_s=1.850, epoch=1, sequence=3)
    assert r850.committed_key_id == "draw"
    assert panel.model.active_tool is SlideTool.DRAW
    assert panel.model.mode_generation == 2

    # Resize viewer cleanly and verify toolbar stays visible.
    panel.resize(960, 600)
    app.processEvents()
    for btn in panel.tool_buttons.values():
        assert btn.isVisible() is True

    # Exit emits signal and stops viewer cleanly.
    exited: list[bool] = []
    panel.exit_requested.connect(lambda: exited.append(True))
    panel.exit_btn.click()
    assert exited == [True]
    assert panel.model.stopped is True
    assert panel.model.paused is True
    assert panel.state_label.text() == "Stopped"
    panel.close()
