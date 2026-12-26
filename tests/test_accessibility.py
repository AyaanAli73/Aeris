"""Deterministic & offscreen Qt tests for Phase 14 Part 14.3: accessibility."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from aeris.ui.dashboard import AerisDashboard
from aeris.ui.keyboard import VirtualKeyboardPanel
from aeris.ui.settings import (
    DEFAULT_COMFORT_PREFERENCES,
    ESC_CONTEXT_HELP,
    ComfortPreferences,
    ComfortSettingsPanel,
    validate_comfort_preferences,
)


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def test_preferences_validation_save_cancel_esc_and_tab_order() -> None:
    had_cv2 = "cv2" in sys.modules
    app = _ensure_app()

    # Reject invalid threshold ordering & out-of-range smoothing/dwell.
    assert validate_comfort_preferences(ComfortPreferences(pinch_close=0.40, pinch_release=0.35))[0] is False
    assert validate_comfort_preferences(ComfortPreferences(smoothing_alpha=0.01))[0] is False
    assert validate_comfort_preferences(ComfortPreferences(dwell_ms=50))[0] is False

    panel = ComfortSettingsPanel()
    panel.resize(860, 620)
    panel.show()
    app.processEvents()

    # Logical Tab / Shift+Tab order: every control has StrongFocus & accessibleName.
    seq = panel.tab_sequence()
    for w in seq:
        assert w.focusPolicy() == Qt.FocusPolicy.StrongFocus
        assert bool(w.accessibleName())

    # Draft edit does NOT change accepted until Save.
    panel.smoothing_spin.setValue(0.60)
    panel.dwell_spin.setValue(1200)
    assert panel.accepted_preferences.smoothing_alpha == DEFAULT_COMFORT_PREFERENCES.smoothing_alpha
    assert panel.accepted_preferences.dwell_ms == DEFAULT_COMFORT_PREFERENCES.dwell_ms

    # Invalid pinch threshold blocks Save cleanly.
    panel.pinch_close_spin.setValue(0.50)
    panel.pinch_release_spin.setValue(0.30)
    assert panel.save_edits() is False
    assert panel.accepted_preferences == DEFAULT_COMFORT_PREFERENCES

    # Esc cancels unsaved edits cleanly.
    esc_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
    panel.keyPressEvent(esc_ev)
    assert panel.smoothing_spin.value() == DEFAULT_COMFORT_PREFERENCES.smoothing_alpha
    assert panel.pinch_close_spin.value() == DEFAULT_COMFORT_PREFERENCES.pinch_close

    # Valid edit + Save applies cleanly; Revert Defaults loads preview only until Save.
    panel.hand_combo.setCurrentIndex(panel.hand_combo.findData("left"))
    panel.large_keys_cb.setChecked(True)
    panel.smoothing_spin.setValue(0.50)
    assert panel.save_edits() is True
    assert panel.accepted_preferences.preferred_hand == "left"
    assert panel.accepted_preferences.large_keys is True
    assert panel.accepted_preferences.smoothing_alpha == 0.50

    panel.revert_btn.click()
    assert panel.accepted_preferences.preferred_hand == "left"  # still accepted until Save!
    assert panel.save_edits() is True
    assert panel.accepted_preferences == DEFAULT_COMFORT_PREFERENCES

    # Esc context descriptions & non-clinical disclaimer present.
    for key in ("settings", "keyboard", "slides", "viewer_3d", "global"):
        assert key in ESC_CONTEXT_HELP
    fresh = ComfortSettingsPanel()
    assert "not clinical" in fresh.status_label.text().lower()
    fresh.close()
    assert ("cv2" in sys.modules) == had_cv2
    panel.close()


def test_keyboard_reaches_settings_and_stop_plus_left_large_keys() -> None:
    app = _ensure_app()
    dash = AerisDashboard()
    dash.show()
    app.processEvents()

    # Physical keyboard can reach Settings nav button and Stop button.
    settings_btn = dash.nav_buttons["Settings"]
    assert settings_btn.focusPolicy() == Qt.FocusPolicy.StrongFocus
    assert dash.stop_button.focusPolicy() == Qt.FocusPolicy.StrongFocus
    settings_btn.click()
    assert dash.page_heading_label.text() == "Settings"
    assert dash.stop_button.isVisible()

    # Left-handed + Large Keys usable at 1366x768 and smaller supported 960x600.
    kb = VirtualKeyboardPanel()
    kb.large_keys_checkbox.setChecked(True)
    kb.left_handed_checkbox.setChecked(True)
    for w, h in ((1366, 768), (960, 600)):
        kb.resize(w, h)
        kb.show()
        app.processEvents()
        assert kb.draft_edit.isVisible()
        assert kb.large_keys_checkbox.isChecked()
        assert kb.left_handed_checkbox.isChecked()

    # Local Esc clears pending selection without crashing.
    esc_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
    kb.keyPressEvent(esc_ev)
    assert kb.dwell_progress() == 0.0

    kb.close()
    dash.close()
