"""Deterministic & offscreen Qt tests for Phase 12 Part 12.1: gesture editor."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from aeris.control.session import SessionMode
from aeris.services.gesture_bindings import GestureBindingRegistry
from aeris.ui.gesture_editor import GestureEditorPanel


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def test_registry_valid_duplicate_illegal_reserved_disable_delete() -> None:
    reg = GestureBindingRegistry()
    # Actions cannot execute while in training/editor mode.
    assert reg.can_execute_actions() is False

    # Valid add starts disabled until validated.
    r1 = reg.add_binding("Three-Finger Canvas", SessionMode.SLIDES, "open_canvas")
    assert r1.ok is True and r1.binding is not None
    assert r1.binding.enabled is False and r1.binding.validated is False

    # Cannot enable unvalidated binding.
    en_blk = reg.set_enabled(r1.binding.binding_id, True)
    assert en_blk.ok is False and en_blk.reason == "validation_required"

    # Duplicate name collision emits clear warning.
    dup_name = reg.add_binding("three-finger canvas", SessionMode.SLIDES, "next_slide")
    assert dup_name.ok is False and dup_name.reason == "duplicate_name"
    assert "duplicate warning" in dup_name.warning.lower()

    # Duplicate (mode, action_id) collision emits clear warning.
    dup_bind = reg.add_binding("Other Pose", SessionMode.SLIDES, "open_canvas")
    assert dup_bind.ok is False and dup_bind.reason == "duplicate_binding"
    assert "duplicate warning" in dup_bind.warning.lower()

    # Illegal action (macro / shell) rejected.
    bad_act = reg.add_binding("Run Script", SessionMode.SLIDES, "run_powershell")
    assert bad_act.ok is False and bad_act.reason == "illegal_action"

    # Reserved safety commands / shortcuts protected.
    for name, act in (
        ("Pause", "open_canvas"),
        ("Stop", "open_canvas"),
        ("Ctrl+Alt+F10", "open_canvas"),
        ("My Pose", "emergency_stop"),
    ):
        res = reg.add_binding(name, SessionMode.SLIDES, act)
        assert res.ok is False and res.reason == "reserved_safety_command"

    # Validated binding may be enabled, disabled, and deleted.
    assert reg.mark_validated(r1.binding.binding_id, sample_count=20).ok is True
    assert reg.set_enabled(r1.binding.binding_id, True).ok is True
    assert reg.set_enabled(r1.binding.binding_id, False).ok is True
    assert reg.delete_binding(r1.binding.binding_id) is True
    assert reg.list_bindings() == ()


def test_gesture_editor_panel_keyboard_accessible_and_duplicate_warning() -> None:
    had_cv2 = "cv2" in sys.modules
    app = _ensure_app()
    panel = GestureEditorPanel(confirm_replace_fn=lambda _w: False)
    panel.resize(900, 560)
    panel.show()
    app.processEvents()

    # Physical keyboard accessibility checks.
    for widget in (panel.name_edit, panel.mode_combo, panel.action_combo, panel.add_btn, panel.cancel_btn, panel.delete_btn):
        assert widget.focusPolicy() == Qt.FocusPolicy.StrongFocus
        assert bool(widget.accessibleName())

    # Add first valid binding.
    panel.name_edit.setText("Three-Finger Canvas")
    panel.add_btn.click()
    assert panel.binding_list.count() == 1
    assert panel.registry.can_execute_actions() is False

    # Attempt duplicate binding -> clear warning shown, count unchanged.
    panel.name_edit.setText("Second Canvas Pose")
    panel.add_btn.click()
    assert "duplicate warning" in panel.warning_label.text().lower()
    assert panel.binding_list.count() == 1

    # Cancel clears input cleanly.
    panel.cancel_btn.click()
    assert panel.name_edit.text() == ""

    # Delete removes binding cleanly.
    panel.binding_list.setCurrentRow(0)
    panel.delete_btn.click()
    assert panel.binding_list.count() == 0

    assert ("cv2" in sys.modules) == had_cv2
    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules
    panel.close()
