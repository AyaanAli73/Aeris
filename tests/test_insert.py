"""Deterministic & offscreen Qt tests for Phase 9 Part 9.5: Insert & Cancel."""

from __future__ import annotations

import os
import sys

from aeris.outputs.text_insert import (
    FakeExternalTextBackend,
    FieldKind,
    RecordingPracticeTextBackend,
    TargetFieldIdentity,
    TextInsertService,
    validate_external_target,
)


def _plain_editor(hwnd: int = 101, pid: int = 500, title: str = "Notes - Editor", field_id: str = "body") -> TargetFieldIdentity:
    return TargetFieldIdentity(
        hwnd=hwnd,
        process_id=pid,
        window_title=title,
        window_class="PlainEditor",
        field_id=field_id,
        field_kind=FieldKind.PLAIN_TEXT,
    )


def test_practice_insert_exactly_once_and_duplicate_or_stale_rejected() -> None:
    practice = RecordingPracticeTextBackend()
    svc = TextInsertService(practice_backend=practice, external_enabled=False)

    tok1 = svc.issue_confirmation(epoch=1)
    r1 = svc.insert_to_practice("Hello class", confirmation_id=tok1, epoch=1, current_epoch=1)
    assert r1.inserted is True
    assert r1.destination == "practice"
    assert r1.inserted_text == "Hello class"
    assert practice.inserted_texts == ["Hello class"]
    # Never appends auto-submit Enter.
    assert not practice.inserted_texts[0].endswith("\n")

    # Repeated confirmation rejected; zero second insert.
    r_dup = svc.insert_to_practice("Hello class", confirmation_id=tok1, epoch=1, current_epoch=1)
    assert r_dup.inserted is False
    assert r_dup.reason == "duplicate_confirmation"
    assert r_dup.keep_draft is True
    assert len(practice.inserted_texts) == 1

    # Stale epoch rejected.
    tok_old = svc.issue_confirmation(epoch=1)
    r_stale = svc.insert_to_practice("Stale", confirmation_id=tok_old, epoch=1, current_epoch=2)
    assert r_stale.inserted is False
    assert r_stale.reason == "stale_epoch"
    assert r_stale.keep_draft is True
    assert len(practice.inserted_texts) == 1


def test_destination_change_same_title_never_sends_to_wrong_window() -> None:
    expected = _plain_editor(hwnd=101, pid=500, title="Shared Title", field_id="body")
    # Different hwnd with identical title MUST be blocked!
    switched = _plain_editor(hwnd=202, pid=500, title="Shared Title", field_id="body")
    ext = FakeExternalTextBackend(target=switched)
    svc = TextInsertService(external_backend=ext, external_enabled=True)
    assert svc.set_verified_target(expected)[0] is True

    tok = svc.issue_confirmation(epoch=1)
    res = svc.insert_to_external("Secret draft", confirmation_id=tok, epoch=1, current_epoch=1)
    assert res.inserted is False
    assert res.reason == "destination_changed"
    assert res.keep_draft is True
    assert res.offer_manual_copy is True
    assert ext.inserted_texts == []
    assert ext.focus_change_attempts == 0


def test_unknown_password_payment_elevated_secure_and_permission_failure() -> None:
    expected = _plain_editor()

    # Unknown target.
    ok, reason = validate_external_target(expected, None)
    assert ok is False and reason == "unknown_target"

    # Password, payment, secure_sensitive, unknown field types all blocked.
    for kind in (FieldKind.PASSWORD, FieldKind.PAYMENT, FieldKind.SECURE_SENSITIVE, FieldKind.UNKNOWN):
        bad_field = TargetFieldIdentity(101, 500, "Notes - Editor", "PlainEditor", "body", kind)
        ext = FakeExternalTextBackend(target=bad_field)
        svc = TextInsertService(external_backend=ext, external_enabled=True)
        svc.set_verified_target(expected)
        tok = svc.issue_confirmation(epoch=1)
        r = svc.insert_to_external("abc", confirmation_id=tok, epoch=1, current_epoch=1)
        assert r.inserted is False
        assert r.reason == f"blocked_field:{kind.value}"
        assert r.keep_draft is True
        assert r.offer_manual_copy is True
        assert ext.inserted_texts == []

    # Elevated & secure desktop blocked.
    elevated = TargetFieldIdentity(101, 500, "Notes - Editor", "PlainEditor", "body", FieldKind.PLAIN_TEXT, is_elevated=True)
    assert validate_external_target(expected, elevated) == (False, "blocked_elevated_window")
    secure = TargetFieldIdentity(101, 500, "Notes - Editor", "PlainEditor", "body", FieldKind.PLAIN_TEXT, is_secure_desktop=True)
    assert validate_external_target(expected, secure) == (False, "blocked_secure_desktop")

    # Permission failure disables external insertion & keeps draft.
    perm_ext = FakeExternalTextBackend(target=expected, fail_reason="permission_denied")
    perm_svc = TextInsertService(external_backend=perm_ext, external_enabled=True)
    perm_svc.set_verified_target(expected)
    tok_p = perm_svc.issue_confirmation(epoch=1)
    rp = perm_svc.insert_to_external("draft text", confirmation_id=tok_p, epoch=1, current_epoch=1)
    assert rp.inserted is False
    assert rp.reason == "permission_denied"
    assert rp.keep_draft is True
    assert rp.offer_manual_copy is True
    assert perm_svc.external_enabled is False
    assert perm_ext.inserted_texts == []


def test_keyboard_panel_keeps_draft_on_block_cancel_and_1366x768() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    had_cv2 = "cv2" in sys.modules
    from PySide6.QtWidgets import QApplication

    from aeris.ui.keyboard import VirtualKeyboardPanel

    app = QApplication.instance() or QApplication([])
    panel = VirtualKeyboardPanel()
    panel.resize(1366, 768)
    panel.show()
    app.processEvents()

    # Compose draft.
    panel.model.editor.insert_text("Hello class")
    panel._sync_draft_widget()

    # External insert is disabled by default -> blocks, keeps draft intact, offers Copy Draft.
    tok_ext = panel.insert_service.issue_confirmation(epoch=1)
    blocked = panel.perform_verified_insert(external=True, confirmation_id=tok_ext, epoch=1, current_epoch=1)
    assert blocked.inserted is False
    assert blocked.keep_draft is True
    assert blocked.offer_manual_copy is True
    assert panel.draft_edit.toPlainText() == "Hello class"
    assert "Copy Draft" in panel.insert_feedback_label.text()

    # Practice insert succeeds once and clears draft safely.
    tok_pr = panel.insert_service.issue_confirmation(epoch=1)
    ok = panel.perform_verified_insert(external=False, confirmation_id=tok_pr, epoch=1, current_epoch=1)
    assert ok.inserted is True and ok.destination == "practice"
    assert panel.draft_edit.toPlainText() == ""
    assert panel.insert_service.practice_backend.inserted_texts == ["Hello class"]  # type: ignore[attr-defined]

    # Cancel sends nothing.
    panel.model.editor.insert_text("Do not send")
    panel._sync_draft_widget()
    panel.cancel_btn.click()
    assert panel.draft_edit.toPlainText() == ""
    assert panel.insert_service.practice_backend.inserted_texts == ["Hello class"]  # type: ignore[attr-defined]

    assert panel.windows_output_enabled is False
    assert ("cv2" in sys.modules) == had_cv2
    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules
    panel.close()
