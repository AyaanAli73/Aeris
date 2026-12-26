"""Deterministic tests for AERIS Phase 10 Part 10.2: swipe slide navigation."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from aeris.control.swipe import SwipeDetector, SwipeDirection
from aeris.ui.slides import SlideTool, SlideViewerPanel


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def _run_settle(panel: SlideViewerPanel, *, x: float, y: float, start_t: float, epoch: int, start_seq: int) -> int:
    seq = start_seq
    for dt in (0.05, 0.15, 0.30, 0.55):
        panel.handle_swipe_frame(x, y, timestamp_s=start_t + dt, epoch=epoch, sequence=seq)
        seq += 1
    return seq


def test_valid_left_and_right_swipes_and_boundaries_in_slides_viewer() -> None:
    had_cv2 = "cv2" in sys.modules
    app = _ensure_app()
    panel = SlideViewerPanel()
    panel.resize(1366, 768)
    panel.show()
    app.processEvents()

    # Resume into active Slides mode (mirrored=True).
    panel.pause_btn.click()
    assert panel.model.current_index == 0

    # Mirrored=True: increasing unmirrored hand_x means displayed hand moves LEFT -> next slide.
    seq = 1
    panel.handle_swipe_frame(0.10, 0.50, timestamp_s=1.000, epoch=1, sequence=seq); seq += 1
    panel.handle_swipe_frame(0.14, 0.50, timestamp_s=1.050, epoch=1, sequence=seq); seq += 1  # starts swipe
    r = panel.handle_swipe_frame(0.42, 0.50, timestamp_s=1.350, epoch=1, sequence=seq); seq += 1  # 0.32 in 0.30 s
    assert r.triggered is True and r.direction is SwipeDirection.LEFT
    assert panel.model.current_index == 1

    # Prolonged sweep without settling must NOT trigger a second slide.
    r_cont = panel.handle_swipe_frame(0.55, 0.50, timestamp_s=1.500, epoch=1, sequence=seq); seq += 1
    assert r_cont.triggered is False
    assert panel.model.current_index == 1

    # Settle at 0.55 for > 200 ms, then second LEFT swipe (0.55 -> 0.87) -> Slide 3 / 3.
    seq = _run_settle(panel, x=0.55, y=0.50, start_t=1.550, epoch=1, start_seq=seq)
    panel.handle_swipe_frame(0.59, 0.50, timestamp_s=2.200, epoch=1, sequence=seq); seq += 1
    r2 = panel.handle_swipe_frame(0.87, 0.50, timestamp_s=2.500, epoch=1, sequence=seq); seq += 1
    assert r2.triggered is True and r2.direction is SwipeDirection.LEFT
    assert panel.model.current_index == 2

    # Clamp at last slide on extra LEFT swipe (settle at 0.20, swipe 0.20 -> 0.55).
    panel.handle_swipe_frame(0.20, 0.50, timestamp_s=2.550, epoch=1, sequence=seq); seq += 1
    seq = _run_settle(panel, x=0.20, y=0.50, start_t=2.600, epoch=1, start_seq=seq)
    panel.handle_swipe_frame(0.25, 0.50, timestamp_s=3.200, epoch=1, sequence=seq); seq += 1
    r_clamp = panel.handle_swipe_frame(0.60, 0.50, timestamp_s=3.550, epoch=1, sequence=seq); seq += 1
    assert r_clamp.triggered is True
    assert panel.model.current_index == 2

    # Valid RIGHT swipe (0.60 -> 0.25 when mirrored=True) -> prev slide (Slide 2 / 3).
    seq = _run_settle(panel, x=0.60, y=0.50, start_t=3.600, epoch=1, start_seq=seq)
    panel.handle_swipe_frame(0.55, 0.50, timestamp_s=4.200, epoch=1, sequence=seq); seq += 1
    r_back = panel.handle_swipe_frame(0.25, 0.50, timestamp_s=4.550, epoch=1, sequence=seq); seq += 1
    assert r_back.triggered is True and r_back.direction is SwipeDirection.RIGHT
    assert panel.model.current_index == 1

    # Draw and Point modes MUST block slide navigation completely.
    for tool in (SlideTool.POINT, SlideTool.DRAW):
        panel.select_tool(tool)
        panel.handle_swipe_frame(0.20, 0.50, timestamp_s=5.000, epoch=1, sequence=seq); seq += 1
        panel.handle_swipe_frame(0.25, 0.50, timestamp_s=5.050, epoch=1, sequence=seq); seq += 1
        blocked = panel.handle_swipe_frame(0.70, 0.50, timestamp_s=5.400, epoch=1, sequence=seq); seq += 1
        assert blocked.triggered is False and blocked.reason == "not_slides_mode"
        assert panel.model.current_index == 1

    assert ("cv2" in sys.modules) == had_cv2
    panel.close()


def test_249_250_800_801ms_short_vertical_and_jitter() -> None:
    # Unmirrored mode for direct X readability.
    det = SwipeDetector(calibrated_width=1.0, mirrored=False)

    # 249 ms -> below_min_duration; 250 ms -> triggers!
    det.update(hand_x=0.20, hand_y=0.50, timestamp_s=1.000, epoch=1, sequence=1)
    det.update(hand_x=0.25, hand_y=0.50, timestamp_s=1.000, epoch=1, sequence=2)
    r249 = det.update(hand_x=0.50, hand_y=0.50, timestamp_s=1.249, epoch=1, sequence=3)
    assert r249.triggered is False and r249.reason == "below_min_duration"
    r250 = det.update(hand_x=0.50, hand_y=0.50, timestamp_s=1.250, epoch=1, sequence=4)
    assert r250.triggered is True and r250.direction is SwipeDirection.RIGHT

    # 800 ms -> triggers!
    det.reset(epoch=2)
    det.update(hand_x=0.20, hand_y=0.50, timestamp_s=2.000, epoch=2, sequence=1)
    det.update(hand_x=0.25, hand_y=0.50, timestamp_s=2.000, epoch=2, sequence=2)
    r800 = det.update(hand_x=0.50, hand_y=0.50, timestamp_s=2.800, epoch=2, sequence=3)
    assert r800.triggered is True

    # 801 ms -> exceeded_max_duration (no trigger).
    det.reset(epoch=3)
    det.update(hand_x=0.20, hand_y=0.50, timestamp_s=3.000, epoch=3, sequence=1)
    det.update(hand_x=0.25, hand_y=0.50, timestamp_s=3.000, epoch=3, sequence=2)
    r801 = det.update(hand_x=0.50, hand_y=0.50, timestamp_s=3.801, epoch=3, sequence=3)
    assert r801.triggered is False and r801.reason == "exceeded_max_duration"

    # Short swipe (0.20 < 0.25) does not trigger.
    det.reset(epoch=4)
    det.update(hand_x=0.20, hand_y=0.50, timestamp_s=4.000, epoch=4, sequence=1)
    det.update(hand_x=0.25, hand_y=0.50, timestamp_s=4.000, epoch=4, sequence=2)
    short = det.update(hand_x=0.40, hand_y=0.50, timestamp_s=4.400, epoch=4, sequence=3)
    assert short.triggered is False and short.reason == "insufficient_travel"

    # Vertical drift cancels swipe.
    det.reset(epoch=5)
    det.update(hand_x=0.20, hand_y=0.30, timestamp_s=5.000, epoch=5, sequence=1)
    det.update(hand_x=0.25, hand_y=0.30, timestamp_s=5.000, epoch=5, sequence=2)
    vert = det.update(hand_x=0.50, hand_y=0.55, timestamp_s=5.350, epoch=5, sequence=3)
    assert vert.triggered is False and vert.reason == "vertical_drift"

    # Jitter reversal cancels swipe.
    det.reset(epoch=6)
    det.update(hand_x=0.20, hand_y=0.50, timestamp_s=6.000, epoch=6, sequence=1)
    det.update(hand_x=0.25, hand_y=0.50, timestamp_s=6.000, epoch=6, sequence=2)
    det.update(hand_x=0.35, hand_y=0.50, timestamp_s=6.100, epoch=6, sequence=3)
    rev = det.update(hand_x=0.28, hand_y=0.50, timestamp_s=6.200, epoch=6, sequence=4)
    assert rev.triggered is False and rev.reason == "direction_reversed"
