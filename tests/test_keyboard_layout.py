"""Offscreen Qt tests for AERIS Phase 9 Part 9.1: virtual keyboard layout."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from aeris.ui.keyboard import VirtualKeyboardPanel


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def test_all_controls_visible_and_reachable_at_1366x768() -> None:
    had_cv2 = "cv2" in sys.modules
    app = _ensure_app()
    panel = VirtualKeyboardPanel()
    panel.resize(1366, 768)
    panel.show()
    app.processEvents()

    assert panel.windows_output_enabled is False

    # Draft preview must sit strictly above the key grid.
    first_key_top = panel.char_buttons[0].mapTo(panel, panel.char_buttons[0].rect().topLeft()).y()
    draft_bottom = panel.draft_edit.mapTo(panel, panel.draft_edit.rect().bottomLeft()).y()
    assert draft_bottom < first_key_top

    # Check every control fits within 1366x768 both in standard and large-key left-handed modes.
    for large, left in ((False, False), (True, False), (True, True)):
        panel.large_keys_checkbox.setChecked(large)
        panel.left_handed_checkbox.setChecked(left)
        app.processEvents()
        for w in panel.all_control_widgets():
            assert w.isVisible(), f"Hidden widget: {w.objectName()} / {w.accessibleName()}"
            tl = w.mapTo(panel, w.rect().topLeft())
            br = w.mapTo(panel, w.rect().bottomRight())
            assert tl.x() >= 0 and tl.y() >= 0, f"Clipped top-left: {w.accessibleName()} {tl}"
            assert br.x() <= 1366 and br.y() <= 768, f"Clipped bottom-right: {w.accessibleName()} {br}"
            assert bool(w.accessibleName()), f"Missing accessibleName on {w.objectName()}"

    # Actions column sits left of key grid in left-handed mode.
    actions_x = panel._actions_frame.geometry().x()
    keys_x = panel._keys_container.geometry().x()
    assert actions_x < keys_x

    assert ("cv2" in sys.modules) == had_cv2
    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules
    panel.close()


def test_abc_123_shift_space_back_enter_physical_input_cancel_and_insert() -> None:
    app = _ensure_app()
    panel = VirtualKeyboardPanel()
    panel.resize(1366, 768)
    panel.show()
    app.processEvents()

    inserted: list[str] = []
    cancelled: list[str] = []
    panel.insert_requested.connect(inserted.append)
    panel.cancelled.connect(cancelled.append)

    # Shift + 'h' -> 'H' (single-shot shift clears after letter).
    panel.shift_btn.click()
    app.processEvents()
    panel._key_widgets["char:h"].click()
    panel._key_widgets["char:i"].click()
    panel.space_btn.click()

    # Switch to 123 layout, type '7', then return cleanly via ABC button.
    panel.layout_switch_btn.click()
    app.processEvents()
    assert panel.model.layout_mode == "123"
    panel._key_widgets["char:7"].click()
    panel.abc_return_btn.click()
    app.processEvents()
    assert panel.model.layout_mode == "ABC"

    # Backspace removes '7', Enter adds newline.
    panel.back_btn.click()
    panel.enter_btn.click()
    assert panel.draft_edit.toPlainText() == "Hi \n"

    # Normal physical typing syncs back into local draft model.
    panel.draft_edit.setPlainText("Hi team")
    app.processEvents()
    assert panel.model.text == "Hi team"

    # Focus / selection highlight works visibly.
    panel.set_selected_key("space")
    assert panel.space_btn.property("selected") is True
    assert panel.space_btn.focusPolicy() == Qt.FocusPolicy.StrongFocus

    # Insert emits local signal only (no OS output enabled).
    panel.insert_btn.click()
    assert inserted == ["Hi team"]
    assert panel.windows_output_enabled is False

    # Cancel clears draft and resets layout to ABC.
    panel.set_layout_mode("123")
    panel.cancel_btn.click()
    assert cancelled == ["Hi team"]
    assert panel.draft_edit.toPlainText() == ""
    assert panel.model.layout_mode == "ABC"

    panel.close()
