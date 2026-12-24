"""Tests for AERIS Phase 2 Part 2.4: mirrored preview and practice targets.

Uses a synthetic asymmetric BGR colour grid and Qt offscreen mouse clicks.
Never opens a webcam or sends Windows OS input events.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from aeris.outputs.practice import (
    DEFAULT_PRACTICE_TARGETS,
    PracticeModel,
    PracticeWindow,
    compute_target_rects,
    hit_test_target,
)
from aeris.ui.preview import (
    bgr_to_display_qimage,
    compute_letterbox_rect,
    map_analysis_to_display,
)


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_asymmetric_bgr_grid() -> np.ndarray:
    """Create a 4x6 BGR grid with distinct asymmetric corner colours."""
    img = np.zeros((4, 6, 3), dtype=np.uint8)
    # Top-left: pure Red in BGR = (0, 0, 255)
    img[0:2, 0:3] = (0, 0, 255)
    # Top-right: pure Green in BGR = (0, 255, 0)
    img[0:2, 3:6] = (0, 255, 0)
    # Bottom-left: pure Blue in BGR = (255, 0, 0)
    img[2:4, 0:3] = (255, 0, 0)
    # Bottom-right: Yellow in BGR = (0, 255, 255)
    img[2:4, 3:6] = (0, 255, 255)
    return img


def test_mirror_preserves_original_analysis_frame_and_channel_order() -> None:
    original = _make_asymmetric_bgr_grid()
    snapshot = original.copy()

    # Unmirrored QImage keeps Red at top-left and Green at top-right.
    q_normal = bgr_to_display_qimage(original, mirror=False)
    assert q_normal.width() == 6
    assert q_normal.height() == 4
    tl_norm = q_normal.pixelColor(0, 0)
    tr_norm = q_normal.pixelColor(5, 0)
    assert (tl_norm.red(), tl_norm.green(), tl_norm.blue()) == (255, 0, 0)
    assert (tr_norm.red(), tr_norm.green(), tr_norm.blue()) == (0, 255, 0)

    # Mirrored QImage swaps left/right while keeping vertical orientation.
    q_mirrored = bgr_to_display_qimage(original, mirror=True)
    tl_mir = q_mirrored.pixelColor(0, 0)
    tr_mir = q_mirrored.pixelColor(5, 0)
    bl_mir = q_mirrored.pixelColor(0, 3)
    br_mir = q_mirrored.pixelColor(5, 3)
    assert (tl_mir.red(), tl_mir.green(), tl_mir.blue()) == (0, 255, 0)
    assert (tr_mir.red(), tr_mir.green(), tr_mir.blue()) == (255, 0, 0)
    assert (bl_mir.red(), bl_mir.green(), bl_mir.blue()) == (255, 255, 0)
    assert (br_mir.red(), br_mir.green(), br_mir.blue()) == (0, 0, 255)

    # Original analysis frame must be completely untouched.
    assert np.array_equal(original, snapshot)


def test_letterbox_aspect_ratio_and_coordinate_mirror() -> None:
    # 16:9 frame inside a square 400x400 viewport -> pillar/letterboxed vertically.
    lb = compute_letterbox_rect(1600, 900, 400, 400)
    assert lb.draw_width == 400
    assert lb.draw_height == 225
    assert lb.offset_x == 0
    assert lb.offset_y == 87

    x_norm, y_norm = map_analysis_to_display(0.25, 0.5, lb, mirrored=False)
    x_mir, y_mir = map_analysis_to_display(0.25, 0.5, lb, mirrored=True)
    assert x_norm == pytest.approx(100.0)
    assert x_mir == pytest.approx(300.0)
    assert y_norm == pytest.approx(y_mir)


def test_pure_hit_test_and_model() -> None:
    rects = compute_target_rects(400.0, 300.0)
    assert len(rects) == 5
    tl = rects["top_left"]
    cx, cy = (tl[0] + tl[2]) / 2.0, (tl[1] + tl[3]) / 2.0
    assert hit_test_target(cx, cy, rects) == "top_left"
    assert hit_test_target(200.0, 10.0, rects) is None

    model = PracticeModel()
    hit_res = model.register_click(cx, cy, rects)
    assert hit_res.hit is True
    assert hit_res.target_id == "top_left"
    assert hit_res.hit_count == 1
    assert hit_res.miss_count == 0

    miss_res = model.register_click(200.0, 10.0, rects)
    assert miss_res.hit is False
    assert miss_res.hit_count == 1
    assert miss_res.miss_count == 1

    model.reset()
    assert model.hit_count == 0
    assert model.miss_count == 0
    assert model.last_state == "READY"


def test_practice_window_clicks_resize_and_reset(qt_app: QApplication) -> None:
    del qt_app
    window = PracticeWindow()
    try:
        window.resize(640, 480)
        window.show()
        QApplication.processEvents()

        # Click each of the 5 targets once -> exactly 1 hit each.
        expected_hits = 0
        for target in DEFAULT_PRACTICE_TARGETS:
            pt = window.canvas.target_center(target.target_id).toPoint()
            QTest.mouseClick(window.canvas, Qt.MouseButton.LeftButton, pos=pt)
            QApplication.processEvents()
            expected_hits += 1
            assert window.model.hit_count == expected_hits
            assert window.model.miss_count == 0
            assert window.hit_label.text() == f"Hits: {expected_hits}"
            assert "HIT" in window.cue_label.text()

        # Click outside all targets -> 0 extra hits, +1 miss.
        miss_pt = QPoint(window.canvas.width() // 2, 2)
        QTest.mouseClick(window.canvas, Qt.MouseButton.LeftButton, pos=miss_pt)
        QApplication.processEvents()
        assert window.model.hit_count == 5
        assert window.model.miss_count == 1
        assert "MISS" in window.cue_label.text()

        # Resize window and click center target again.
        window.resize(900, 620)
        QApplication.processEvents()
        center_pt = window.canvas.target_center("center").toPoint()
        QTest.mouseClick(window.canvas, Qt.MouseButton.LeftButton, pos=center_pt)
        QApplication.processEvents()
        assert window.model.hit_count == 6

        # Reset returns everything to zero and READY cue.
        window.reset_button.click()
        QApplication.processEvents()
        assert window.model.hit_count == 0
        assert window.model.miss_count == 0
        assert window.hit_label.text() == "Hits: 0"
        assert window.miss_label.text() == "Misses: 0"
        assert "READY" in window.cue_label.text()

        # No OS input injection modules loaded.
        assert "pyautogui" not in sys.modules
        assert "pynput" not in sys.modules
    finally:
        window.close()
