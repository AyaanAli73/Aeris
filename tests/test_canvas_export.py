"""Deterministic & offscreen Qt tests for Phase 10 Part 10.5: PNG export."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from aeris.control.strokes import Stroke, StrokePoint
from aeris.services.canvas_export import (
    EXTERNAL_POWERPOINT_ENABLED,
    export_drawing_to_png,
)
from aeris.ui.slides import SlideTool, SlideViewerPanel, resolve_slides_dir


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_export_empty_and_annotated_png_preserves_original_slide(tmp_path: Path) -> None:
    _ensure_app()
    assert EXTERNAL_POWERPOINT_ENABLED is False

    slides_dir = resolve_slides_dir()
    orig_slide_file = slides_dir / "slide_01.json"
    orig_hash_before = _sha256(orig_slide_file)

    # 1. Empty canvas export.
    empty_out = tmp_path / "empty.png"
    res_empty = export_drawing_to_png(empty_out, (), width=640, height=360)
    assert res_empty.ok is True
    assert empty_out.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    reopened_empty = QImage(str(empty_out))
    assert reopened_empty.width() == 640 and reopened_empty.height() == 360
    bg_color = reopened_empty.pixelColor(320, 180)

    # 2. Annotated canvas export with bright amber line across center (320, 180).
    stroke = Stroke(
        "s1",
        "slide_01",
        (StrokePoint(0.20, 0.50), StrokePoint(0.80, 0.50)),
        color="#F59E0B",
        width_px=8.0,
    )
    ann_out = tmp_path / "annotated.png"
    res_ann = export_drawing_to_png(ann_out, (stroke,), width=640, height=360)
    assert res_ann.ok is True
    reopened_ann = QImage(str(ann_out))
    center_color = reopened_ann.pixelColor(320, 180)
    assert center_color != bg_color
    assert center_color == QColor("#F59E0B")

    # 3. Refuse writing inside source slides directory.
    refused = export_drawing_to_png(slides_dir / "should_not_write.png", (stroke,))
    assert refused.ok is False and refused.reason == "refused_source_slides_dir"
    assert not (slides_dir / "should_not_write.png").exists()

    # Original slide hash stays completely unchanged.
    assert _sha256(orig_slide_file) == orig_hash_before


def test_overwrite_confirmation_unwritable_path_and_offline_demo_flow(tmp_path: Path) -> None:
    had_cv2 = "cv2" in sys.modules
    app = _ensure_app()
    panel = SlideViewerPanel()
    panel.resize(1280, 720)
    panel.show()
    app.processEvents()

    # Existing file confirmation: decline keeps original bytes; accept replaces.
    target = tmp_path / "existing.png"
    target.write_bytes(b"original-bytes")

    stroke = Stroke(
        "circle-1",
        "slide_01",
        (StrokePoint(0.25, 0.25), StrokePoint(0.75, 0.25), StrokePoint(0.75, 0.75), StrokePoint(0.25, 0.25)),
        color="#2DD4BF",
        width_px=5.0,
    )
    panel.stroke_history.add_stroke("slide_01", stroke)

    declined = panel.export_current_slide_png(
        pick_path_fn=lambda: target,
        confirm_overwrite_fn=lambda _p: False,
        width=640,
        height=360,
    )
    assert declined is not None and declined.ok is False and declined.cancelled is True
    assert target.read_bytes() == b"original-bytes"
    # Strokes preserved intact.
    assert len(panel.stroke_history.strokes("slide_01")) == 1

    # Cancel file picker writes nothing and keeps strokes.
    assert panel.export_current_slide_png(pick_path_fn=lambda: None) is None
    assert len(panel.stroke_history.strokes("slide_01")) == 1

    # Directory path fails cleanly without losing strokes.
    bad_dir = panel.export_current_slide_png(pick_path_fn=lambda: tmp_path, width=640, height=360)
    assert bad_dir is not None and bad_dir.ok is False and bad_dir.reason == "destination_is_directory"
    assert len(panel.stroke_history.strokes("slide_01")) == 1

    # Accept overwrite exports verified PNG.
    ok_res = panel.export_current_slide_png(
        pick_path_fn=lambda: target,
        confirm_overwrite_fn=lambda _p: True,
        width=640,
        height=360,
    )
    assert ok_res is not None and ok_res.ok is True
    assert target.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    # Offline Phase 10 completion flow: Undo stroke, switch to Slides, swipe once to Slide 2.
    assert panel.stroke_history.undo("slide_01") is True
    assert len(panel.stroke_history.strokes("slide_01")) == 0
    panel.pause_btn.click()
    panel.select_tool(SlideTool.SLIDES)
    panel.handle_swipe_frame(0.15, 0.50, timestamp_s=1.000, epoch=1, sequence=1)
    panel.handle_swipe_frame(0.20, 0.50, timestamp_s=1.050, epoch=1, sequence=2)
    sw = panel.handle_swipe_frame(0.55, 0.50, timestamp_s=1.400, epoch=1, sequence=3)
    assert sw.triggered is True
    assert panel.model.current_index == 1

    assert ("cv2" in sys.modules) == had_cv2
    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules
    panel.close()
