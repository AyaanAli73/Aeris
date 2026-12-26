"""Deterministic & offscreen Qt tests for Phase 13 Part 13.2: 3D viewer."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from aeris.ui.model_viewer import (
    INITIAL_VIEWER_STATE,
    MAX_ZOOM,
    MIN_ZOOM,
    ModelViewerPanel,
    ViewerTool,
    apply_viewer_command,
    resolve_viewer_dir,
    validate_viewer_command,
)


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def test_offline_assets_have_zero_external_urls() -> None:
    viewer_dir = resolve_viewer_dir()
    html = (viewer_dir / "scene.html").read_text(encoding="utf-8")
    js = (viewer_dir / "scene.js").read_text(encoding="utf-8")
    for text in (html, js):
        lower = text.lower()
        assert "http://" not in lower
        assert "https://" not in lower
        assert "cdn." not in lower
        assert "eval(" not in lower
    assert "connect-src 'none'" in html
    assert "aerisApplyCommand" in js


def test_message_validation_rejects_invalid_and_unknown_actions() -> None:
    assert validate_viewer_command("reset").ok is False
    assert validate_viewer_command({"action": "exec_shell"}).reason == "unknown_action"
    assert validate_viewer_command({"action": "set_tool", "tool": "fly"}).reason == "unknown_tool"
    assert validate_viewer_command({"action": "reset", "extra": 1}).reason == "unexpected_keys"
    assert validate_viewer_command({"action": "transform", "dx": math.nan}).reason == "non_finite_value"
    assert validate_viewer_command({"action": "transform", "dx": math.inf}).reason == "non_finite_value"
    assert validate_viewer_command({"action": "transform", "dx": True}).reason == "non_finite_value"
    assert validate_viewer_command({"action": "resize", "width": -10, "height": 200}).reason == "invalid_dimensions"

    # Valid zoom clamping & reset invariance.
    st = INITIAL_VIEWER_STATE
    st, c1 = apply_viewer_command(st, {"action": "transform", "tool": "zoom", "scale_delta": 99.0})
    assert c1.ok and st.zoom == MAX_ZOOM
    st, c2 = apply_viewer_command(st, {"action": "transform", "tool": "zoom", "scale_delta": -99.0})
    assert c2.ok and st.zoom == MIN_ZOOM
    st, c3 = apply_viewer_command(st, {"action": "reset"})
    assert c3.ok and st == INITIAL_VIEWER_STATE


def test_model_viewer_panel_rotate_move_zoom_resize_and_reset() -> None:
    had_cv2 = "cv2" in sys.modules
    app = _ensure_app()
    panel = ModelViewerPanel(use_webengine=False)
    panel.resize(780, 520)
    panel.show()
    app.processEvents()

    for btn in (panel.rotate_btn, panel.move_btn, panel.zoom_btn, panel.reset_btn):
        assert btn.focusPolicy() == Qt.FocusPolicy.StrongFocus
        assert bool(btn.accessibleName())

    # Rotate, Move, Zoom modify state cleanly.
    panel.rotate_btn.click()
    assert panel.current_state().tool is ViewerTool.ROTATE
    panel.send_command({"action": "transform", "tool": "rotate", "dx": 0.25, "dy": -0.10})
    assert panel.current_state().rot_y != INITIAL_VIEWER_STATE.rot_y

    panel.move_btn.click()
    panel.send_command({"action": "transform", "tool": "move", "dx": 0.20, "dy": 0.10})
    assert panel.current_state().pan_x != INITIAL_VIEWER_STATE.pan_x

    panel.zoom_btn.click()
    panel.send_command({"action": "transform", "tool": "zoom", "scale_delta": 0.40})
    assert panel.current_state().zoom > INITIAL_VIEWER_STATE.zoom

    # Reject bad message without altering state.
    before = panel.current_state()
    bad = panel.send_command({"action": "delete_file", "path": "C:/secret"})
    assert not bad.ok and panel.current_state() == before

    # Reset restores EXACT starting view (pose + tool + zoom).
    panel.reset_btn.click()
    after = panel.current_state()
    assert after.tool is INITIAL_VIEWER_STATE.tool
    assert after.rot_x == INITIAL_VIEWER_STATE.rot_x
    assert after.rot_y == INITIAL_VIEWER_STATE.rot_y
    assert after.pan_x == INITIAL_VIEWER_STATE.pan_x
    assert after.pan_y == INITIAL_VIEWER_STATE.pan_y
    assert after.zoom == INITIAL_VIEWER_STATE.zoom

    assert ("cv2" in sys.modules) == had_cv2
    panel.close()
