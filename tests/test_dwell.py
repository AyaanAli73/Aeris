"""Deterministic fake-clock & offscreen Qt tests for Phase 9 Part 9.3: dwell."""

from __future__ import annotations

import os
import sys

import pytest

from aeris.control.dwell import DEFAULT_DWELL_INTERVAL_S, DwellSelector, SelectionMethod
from aeris.control.session import SessionMode


def test_849ms_850ms_long_hold_and_leave_reenter() -> None:
    d = DwellSelector(interval_s=DEFAULT_DWELL_INTERVAL_S, enabled=True)

    # Start dwelling on 'char:o' at t = 1.000.
    r0 = d.update(hovered_key_id="char:o", timestamp_s=1.000, epoch=1, sequence=1, layout_version=1)
    assert r0.progress == 0.0 and r0.committed_key_id is None

    # 849 ms: still dwelling, no commit.
    r849 = d.update(hovered_key_id="char:o", timestamp_s=1.849, epoch=1, sequence=2, layout_version=1)
    assert r849.committed_key_id is None
    assert r849.progress == pytest.approx(0.849 / 0.850)

    # 850 ms: commits ONCE and latches until exit.
    r850 = d.update(hovered_key_id="char:o", timestamp_s=1.850, epoch=1, sequence=3, layout_version=1)
    assert r850.committed_key_id == "char:o"
    assert r850.progress == 1.0
    assert r850.latched_until_exit is True

    # Holding for 3 more seconds on the same key produces ZERO extra commits.
    for seq, ts in ((4, 2.700), (5, 3.600), (6, 4.850)):
        held = d.update(hovered_key_id="char:o", timestamp_s=ts, epoch=1, sequence=seq, layout_version=1)
        assert held.committed_key_id is None
        assert held.latched_until_exit is True
        assert held.progress == 0.0

    # Leaving key clears latch.
    left = d.update(hovered_key_id=None, timestamp_s=4.900, epoch=1, sequence=7, layout_version=1)
    assert left.latched_until_exit is False and left.committed_key_id is None

    # Re-entering allows a second deliberate 850 ms dwell commit.
    d.update(hovered_key_id="char:o", timestamp_s=5.000, epoch=1, sequence=8, layout_version=1)
    again = d.update(hovered_key_id="char:o", timestamp_s=5.850, epoch=1, sequence=9, layout_version=1)
    assert again.committed_key_id == "char:o"
    assert d.commit_count == 2


def test_type_book_requires_two_separate_o_selections() -> None:
    d = DwellSelector(interval_s=0.850, enabled=True)
    typed: list[str] = []
    t = 1.0
    seq = 1

    def _step(key_id: str | None, dt: float) -> None:
        nonlocal t, seq
        t += dt
        res = d.update(hovered_key_id=key_id, timestamp_s=t, epoch=1, sequence=seq, layout_version=1)
        seq += 1
        if res.committed_key_id is not None:
            typed.append(res.committed_key_id[-1])

    # 'b'
    _step("char:b", 0.0)
    _step("char:b", 0.850)
    # first 'o'
    _step("char:o", 0.05)
    _step("char:o", 0.850)
    # staying on 'o' past another 1.5 s must NOT type a second 'o'.
    _step("char:o", 1.500)
    assert "".join(typed) == "bo"

    # Leave 'o', re-enter 'o' -> second deliberate 'o'.
    _step(None, 0.10)
    _step("char:o", 0.10)
    _step("char:o", 0.850)
    assert "".join(typed) == "boo"

    # 'k'
    _step("char:k", 0.05)
    _step("char:k", 0.850)
    assert "".join(typed) == "book"
    assert d.commit_count == 4


def test_move_between_keys_stop_mid_dwell_pinch_conflict_and_mode_gate() -> None:
    d = DwellSelector(interval_s=0.850, enabled=True)

    # Moving from A to B mid-dwell resets progress to 0%.
    d.update(hovered_key_id="char:a", timestamp_s=1.000, epoch=1, sequence=1, layout_version=1)
    mid = d.update(hovered_key_id="char:a", timestamp_s=1.500, epoch=1, sequence=2, layout_version=1)
    assert mid.progress == pytest.approx(0.500 / 0.850)
    moved = d.update(hovered_key_id="char:b", timestamp_s=1.550, epoch=1, sequence=3, layout_version=1)
    assert moved.progress == 0.0 and moved.committed_key_id is None and moved.active_key_id == "char:b"

    # Pinch conflict resets dwell immediately (mutually exclusive with pinch).
    pinch = d.update(hovered_key_id="char:b", timestamp_s=2.000, epoch=1, sequence=4, layout_version=1, pinch_active=True)
    assert pinch.cancelled is True and pinch.progress == 0.0 and pinch.reason == "pinch_conflict"

    # Selection method = PINCH blocks dwell.
    d.update(hovered_key_id="char:c", timestamp_s=2.100, epoch=1, sequence=5, layout_version=1)
    wrong_method = d.update(hovered_key_id="char:c", timestamp_s=3.000, epoch=1, sequence=6, layout_version=1, selection_method=SelectionMethod.PINCH)
    assert wrong_method.committed_key_id is None and wrong_method.reason == "method_not_dwell"

    # Non-keyboard mode receives zero dwell events.
    wrong_mode = d.update(hovered_key_id="char:c", timestamp_s=4.000, epoch=1, sequence=7, layout_version=1, mode=SessionMode.DESKTOP)
    assert wrong_mode.committed_key_id is None and wrong_mode.reason == "mode_not_keyboard"

    # Stop mid-dwell cancels and resets progress.
    d.update(hovered_key_id="char:d", timestamp_s=5.000, epoch=1, sequence=8, layout_version=1)
    d.update(hovered_key_id="char:d", timestamp_s=5.500, epoch=1, sequence=9, layout_version=1)
    stopped = d.cancel("stopped")
    assert stopped.cancelled is True and stopped.progress == 0.0

    # Adjustable interval validation.
    d.set_interval_s(0.500)
    assert d.interval_s == pytest.approx(0.500)
    with pytest.raises(ValueError):
        d.set_interval_s(0.05)


def test_keyboard_panel_dwell_mode_ring_and_mutual_exclusion_offscreen_qt() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    had_cv2 = "cv2" in sys.modules
    from PySide6.QtWidgets import QApplication

    from aeris.ui.keyboard import VirtualKeyboardPanel

    app = QApplication.instance() or QApplication([])
    panel = VirtualKeyboardPanel()
    panel.resize(1366, 768)
    panel.show()
    app.processEvents()

    # Default is PINCH; switching to DWELL enables dwell & clears pending pinch.
    assert panel.selection_method is SelectionMethod.PINCH
    assert panel.dwell_interval_spin.value() == 850
    panel.dwell_mode_checkbox.setChecked(True)
    app.processEvents()
    assert panel.selection_method is SelectionMethod.DWELL
    assert panel.dwell_selector.enabled is True

    # Adjust interval live.
    panel.dwell_interval_spin.setValue(650)
    assert panel.dwell_selector.interval_s == pytest.approx(0.650)

    # Progress ring draws inside key and clears cleanly on cancel/hide.
    panel.set_dwell_progress("char:o", 0.6)
    assert panel.dwell_progress() == pytest.approx(0.6)
    panel.clear_pending_selection("stopped")
    assert panel.dwell_progress() == 0.0

    # Switch back to PINCH disables dwell.
    panel.dwell_mode_checkbox.setChecked(False)
    app.processEvents()
    assert panel.selection_method is SelectionMethod.PINCH
    assert panel.dwell_selector.enabled is False

    assert ("cv2" in sys.modules) == had_cv2
    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules
    panel.close()
