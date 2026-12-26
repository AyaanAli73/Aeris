"""Deterministic & offscreen Qt tests for AERIS Phase 9 Part 9.2: key selection."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from aeris.control.key_selection import KeyRect, KeySelector, hit_test_key
from aeris.control.session import SessionMode
from aeris.ui.keyboard import VirtualKeyboardPanel


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def _key_center(keys: tuple[KeyRect, ...], key_id: str) -> tuple[float, float]:
    for k in keys:
        if k.key_id == key_id:
            return ((k.left + k.right) / 2.0, (k.top + k.bottom) / 2.0)
    raise AssertionError(f"Key not found: {key_id}")


def test_hover_s_pinch_hold_release_enters_one_s_and_second_cycle_repeats() -> None:
    app = _ensure_app()
    panel = VirtualKeyboardPanel()
    panel.resize(1366, 768)
    panel.show()
    app.processEvents()

    keys = panel.key_rects()
    sx, sy = _key_center(keys, "char:s")
    assert hit_test_key(sx, sy, keys).key_id == "char:s"  # type: ignore[union-attr]

    # Visual hover highlight uses border property AND enlarged letter (QSS pixelSize).
    base_px = panel._key_widgets["char:s"].font().pixelSize()
    panel.set_selected_key("char:s")
    app.processEvents()
    assert panel._key_widgets["char:s"].property("selected") is True
    assert panel._key_widgets["char:s"].font().pixelSize() > base_px

    sel = panel.selector
    lv = panel.layout_version

    # Hover S (no pinch).
    h = sel.update(pointer_xy=(sx, sy), keys=keys, pinch_active=False, epoch=1, sequence=1, layout_version=lv)
    assert h.hovered_key_id == "char:s" and h.committed_key_id is None and h.block_click_through is True

    # Pinch entry freezes S; hold across 3 frames emits zero characters yet.
    e = sel.update(pointer_xy=(sx, sy), keys=keys, pinch_active=True, epoch=1, sequence=2, layout_version=lv)
    assert e.pending_key_id == "char:s" and e.committed_key_id is None
    for seq in (3, 4, 5):
        held = sel.update(pointer_xy=(sx + 2.0, sy), keys=keys, pinch_active=True, epoch=1, sequence=seq, layout_version=lv)
        assert held.pending_key_id == "char:s" and held.committed_key_id is None and held.block_click_through is True

    # Valid release commits exactly ONE "char:s".
    rel = sel.update(pointer_xy=(sx + 2.0, sy), keys=keys, pinch_active=False, epoch=1, sequence=6, layout_version=lv)
    assert rel.committed_key_id == "char:s"
    assert rel.block_click_through is True
    assert panel.activate_key_id(rel.committed_key_id) is True
    assert panel.draft_edit.toPlainText() == "s"

    # Second deliberate pinch cycle enters a second "s".
    sel.update(pointer_xy=(sx, sy), keys=keys, pinch_active=True, epoch=1, sequence=7, layout_version=lv)
    rel2 = sel.update(pointer_xy=(sx, sy), keys=keys, pinch_active=False, epoch=1, sequence=8, layout_version=lv)
    assert rel2.committed_key_id == "char:s"
    assert panel.activate_key_id(rel2.committed_key_id) is True
    assert panel.draft_edit.toPlainText() == "ss"

    # Unhover restores base font size.
    panel.set_selected_key(None)
    app.processEvents()
    assert panel._key_widgets["char:s"].font().pixelSize() == base_px
    assert panel.windows_output_enabled is False
    panel.close()


def test_adjacent_key_drift_resize_loss_mode_switch_and_hide_cancel() -> None:
    had_cv2 = "cv2" in sys.modules
    app = _ensure_app()
    panel = VirtualKeyboardPanel()
    panel.resize(1366, 768)
    panel.show()
    app.processEvents()

    keys = panel.key_rects()
    sx, sy = _key_center(keys, "char:s")
    dx, dy = _key_center(keys, "char:d")
    sel = KeySelector(drift_tolerance_px=20.0)

    # 1. Moving to adjacent key D during pinch cancels cleanly.
    sel.update(pointer_xy=(sx, sy), keys=keys, pinch_active=True, epoch=1, sequence=1, layout_version=panel.layout_version)
    moved = sel.update(pointer_xy=(dx, dy), keys=keys, pinch_active=True, epoch=1, sequence=2, layout_version=panel.layout_version)
    assert moved.cancelled is True and moved.committed_key_id is None
    rel_after_move = sel.update(pointer_xy=(dx, dy), keys=keys, pinch_active=False, epoch=1, sequence=3, layout_version=panel.layout_version)
    assert rel_after_move.committed_key_id is None

    # 2. Drift beyond tolerance cancels even inside same key.
    sel.update(pointer_xy=(sx, sy), keys=keys, pinch_active=True, epoch=1, sequence=4, layout_version=panel.layout_version)
    drifted = sel.update(pointer_xy=(sx + 25.0, sy), keys=keys, pinch_active=True, epoch=1, sequence=5, layout_version=panel.layout_version)
    assert drifted.cancelled is True and drifted.reason == "drift_exceeded"
    sel.update(pointer_xy=(sx, sy), keys=keys, pinch_active=False, epoch=1, sequence=6, layout_version=panel.layout_version)

    # 3. Resize during pinch increments layout_version and cancels pending key.
    lv_before = panel.layout_version
    panel.selector.update(pointer_xy=(sx, sy), keys=keys, pinch_active=True, epoch=1, sequence=1, layout_version=lv_before)
    assert panel.selector.pending_key_id == "char:s"
    panel.resize(1200, 720)
    app.processEvents()
    assert panel.layout_version > lv_before
    assert panel.selector.pending_key_id is None

    # 4. Lock loss cancels pending selection.
    sel.update(pointer_xy=(sx, sy), keys=keys, pinch_active=True, epoch=1, sequence=7, layout_version=panel.layout_version)
    lost = sel.update(pointer_xy=(sx, sy), keys=keys, pinch_active=False, epoch=1, sequence=8, layout_version=panel.layout_version, lock_valid=False)
    assert lost.cancelled is True and lost.reason == "lock_lost" and lost.committed_key_id is None
    sel.update(pointer_xy=(sx, sy), keys=keys, pinch_active=False, epoch=1, sequence=9, layout_version=panel.layout_version)

    # 5. Mode switch cancels pending selection.
    sel.update(pointer_xy=(sx, sy), keys=keys, pinch_active=True, epoch=1, sequence=10, layout_version=panel.layout_version)
    mode_c = sel.update(pointer_xy=(sx, sy), keys=keys, pinch_active=False, epoch=1, sequence=11, layout_version=panel.layout_version, mode=SessionMode.DESKTOP)
    assert mode_c.cancelled is True and mode_c.reason == "mode_switched" and mode_c.committed_key_id is None
    sel.update(pointer_xy=(sx, sy), keys=keys, pinch_active=False, epoch=1, sequence=12, layout_version=panel.layout_version)

    # 6. Hide event clears pending state on panel.
    panel.selector.update(pointer_xy=(sx, sy), keys=panel.key_rects(), pinch_active=True, epoch=1, sequence=10, layout_version=panel.layout_version)
    panel.hide()
    app.processEvents()
    assert panel.selector.pending_key_id is None

    assert panel.draft_edit.toPlainText() == ""
    assert ("cv2" in sys.modules) == had_cv2
    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules
    panel.close()
