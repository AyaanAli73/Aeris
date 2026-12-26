"""Deterministic & offscreen Qt tests for AERIS Phase 9 Part 9.4: draft editing."""

from __future__ import annotations

import os
import sys

from aeris.services.draft import EDITING_UNIT, DraftEditor


def test_hello_clas_to_hello_class_shift_once_repeat_and_dedup() -> None:
    ed = DraftEditor()
    ed.toggle_shift(selection_id="s1")
    assert ed.shift_enabled is True
    # Duplicate selection ID does NOT toggle shift off.
    assert ed.toggle_shift(selection_id="s1") is True

    for i, ch in enumerate("hello"):
        ed.type_char(ch, selection_id=f"c-{i}")
    assert ed.text == "Hello"
    assert ed.shift_enabled is False

    ed.space(selection_id="sp-1")
    for i, ch in enumerate("clas"):
        ed.type_char(ch, selection_id=f"k-{i}")
    assert ed.text == "Hello clas"

    # Duplicate selection ID must NOT double-insert 's'.
    ed.type_char("s", selection_id="dup-s")
    ed.type_char("s", selection_id="dup-s")
    assert ed.text == "Hello class"

    # Undo reverses the single 's' back to "Hello clas".
    assert ed.undo() is True
    assert ed.text == "Hello clas"


def test_roman_hindi_unicode_numbers_punctuation_newline_and_empty_back() -> None:
    ed = DraftEditor()
    assert ed.snapshot().editing_unit == EDITING_UNIT

    # Empty Back is a safe no-op.
    assert ed.backspace() == ""
    assert ed.snapshot().can_undo is False

    # Roman Hindi + spaces + newline + 123 layer numbers & punctuation.
    ed.insert_text("Namaste doston")
    ed.set_layout_mode("123")
    ed.type_char("!")
    ed.enter()
    ed.type_char("1")
    ed.type_char("0")
    ed.type_char(":")
    ed.type_char("3")
    ed.type_char("0")
    ed.set_layout_mode("ABC")
    ed.insert_text(" baje class hai.")
    assert ed.text == "Namaste doston!\n10:30 baje class hai."

    # Unicode code-point backspace safety.
    u = DraftEditor()
    u.insert_text("नमस्ते")
    before_len = len(u.text)
    u.backspace()
    assert len(u.text) == before_len - 1


def test_bounded_draft_bounded_undo_cancel_and_reset() -> None:
    ed = DraftEditor(max_chars=12, max_undo_history=4)
    for ch in "abcdefghijklmnop":
        ed.type_char(ch)
    assert len(ed.text) == 12
    assert ed.text == "abcdefghijkl"
    assert ed.truncated is True
    assert ed.snapshot().undo_depth == 4

    # Cancel clears draft & resets layout to ABC, while Undo restores it.
    ed.set_layout_mode("123")
    ed.cancel()
    assert ed.text == ""
    assert ed.layout_mode == "ABC"
    assert ed.last_cancelled_text == "abcdefghijkl"
    assert ed.undo() is True
    assert ed.text == "abcdefghijkl"

    # Full reset clears text, undo history, and dedup IDs.
    ed.reset()
    snap = ed.snapshot()
    assert snap.text == ""
    assert snap.caret == 0
    assert snap.can_undo is False
    assert snap.undo_depth == 0
    assert ed.last_cancelled_text is None


def test_keyboard_panel_undo_and_local_focus_isolation_offscreen_qt() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    had_cv2 = "cv2" in sys.modules
    from PySide6.QtWidgets import QApplication

    from aeris.ui.keyboard import VirtualKeyboardPanel

    app = QApplication.instance() or QApplication([])
    panel = VirtualKeyboardPanel()
    panel.resize(1366, 768)
    panel.show()
    app.processEvents()

    inserted: list[str] = []
    panel.insert_requested.connect(inserted.append)

    # Compose "Hello clas" -> cursor at end -> add "s" -> "Hello class".
    from PySide6.QtGui import QTextCursor

    panel.draft_edit.setPlainText("Hello clas")
    panel.draft_edit.moveCursor(QTextCursor.MoveOperation.End)
    app.processEvents()
    panel.activate_key_id("char:s")
    assert panel.draft_edit.toPlainText() == "Hello class"
    assert panel.undo_btn.isEnabled() is True

    # Undo restores "Hello clas".
    panel.undo_btn.click()
    app.processEvents()
    assert panel.draft_edit.toPlainText() == "Hello clas"

    # Accidental Cancel can be recovered immediately via Undo.
    panel.cancel_btn.click()
    app.processEvents()
    assert panel.draft_edit.toPlainText() == ""
    assert "Undo" in panel._status_label.text()
    panel.undo_btn.click()
    app.processEvents()
    assert panel.draft_edit.toPlainText() == "Hello clas"

    # Ordinary keyboard focus never emits external OS input.
    assert panel.windows_output_enabled is False
    assert inserted == []
    assert ("cv2" in sys.modules) == had_cv2
    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules
    panel.close()
