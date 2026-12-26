"""Deterministic mocked tests for AERIS Phase 11 Part 11.4: Gemini client."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from aeris.services.ask import (
    AskClient,
    AskErrorKind,
    AskState,
    FakeAskTransport,
    validate_backend_url,
)
from aeris.services.screen_selection import CropPayload, CropReviewSession, render_sample_chart
from backend.ask import AskBackendService, BackendRequest, SimpleRateLimiter


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def _sample_payload(sel_id: str = "sel-1", question: str = "Which day had the most visits?") -> CropPayload:
    _ensure_app()
    chart = render_sample_chart(320, 180)
    sess = CropReviewSession()
    payload, _ = sess.prepare_crop(chart, 10, 10, 300, 170, selection_id=sel_id, question=question)
    assert payload is not None
    return payload


class _FakeGeminiCaller:
    def __init__(self, reply: str = "Thursday had the most visits (82).") -> None:
        self.reply = reply
        self.calls = 0

    def generate_answer(self, image_png: bytes, question: str) -> str:
        assert image_png.startswith(b"\x89PNG\r\n\x1a\n")
        assert question
        self.calls += 1
        return self.reply


def test_success_duplicate_oversized_and_minimal_non_content_logs() -> None:
    payload = _sample_payload("sel-ok")
    transport = FakeAskTransport(status_code=200, answer_text="Thursday (82 visits).")
    client = AskClient(transport)

    resp = client.send_once(payload, wait_timeout_s=2.0)
    assert resp is not None and resp.ok is True
    assert resp.state is AskState.SUCCESS
    assert resp.answer_text == "Thursday (82 visits)."
    assert len(transport.calls) == 1

    # Audit log must NOT store question text, answer text, or image bytes.
    assert len(client.audit_logs) == 1
    log_repr = repr(client.audit_logs[0])
    assert "Which day" not in log_repr
    assert "Thursday" not in log_repr

    # Duplicate click produces ZERO second request.
    dup = client.send_once(payload, wait_timeout_s=2.0)
    assert dup is not None and dup.ok is False and dup.error_kind is AskErrorKind.DUPLICATE_REQUEST
    assert len(transport.calls) == 1

    # Oversized payload rejected before calling transport.
    big = _sample_payload("sel-big")
    client_small = AskClient(transport, max_crop_bytes=16)
    over = client_small.send_once(big, wait_timeout_s=2.0)
    assert over is not None and over.error_kind is AskErrorKind.OVERSIZED_PAYLOAD
    assert len(transport.calls) == 1
    client.shutdown()


def test_429_timeout_offline_cancel_and_https_requirement() -> None:
    # 429 quota exceeded.
    c429 = AskClient(FakeAskTransport(status_code=429))
    r429 = c429.send_once(_sample_payload("sel-429"), wait_timeout_s=2.0)
    assert r429 is not None and r429.state is AskState.QUOTA_EXCEEDED and r429.error_kind is AskErrorKind.RATE_LIMITED

    # Offline connection error.
    c_off = AskClient(FakeAskTransport(raise_exc=OSError("network unreachable")))
    r_off = c_off.send_once(_sample_payload("sel-off"), wait_timeout_s=2.0)
    assert r_off is not None and r_off.state is AskState.OFFLINE and r_off.error_kind is AskErrorKind.OFFLINE

    # Timeout.
    c_to = AskClient(FakeAskTransport(delay_s=2.0))
    r_to = c_to.send_once(_sample_payload("sel-to"), wait_timeout_s=0.05)
    assert r_to is not None and r_to.state is AskState.TIMEOUT and r_to.error_kind is AskErrorKind.TIMEOUT
    c_to.shutdown()

    # Cancel mid-flight does not block or overwrite state.
    c_can = AskClient(FakeAskTransport(delay_s=0.4, answer_text="LATE"))
    c_can.send_once(_sample_payload("sel-can"), wait_timeout_s=None)
    assert c_can.state is AskState.LOADING
    c_can.cancel()
    assert c_can.state is AskState.CANCELLED
    c_can.shutdown()
    assert c_can.answer_text == ""

    # Remote backend MUST use HTTPS; loopback HTTP allowed only for local dev.
    assert validate_backend_url("https://api.example.com/ask")[0] is True
    assert validate_backend_url("http://127.0.0.1:8000/ask")[0] is True
    assert validate_backend_url("http://api.example.com/ask") == (False, "insecure_url")


def test_backend_auth_rate_limit_and_zero_api_key_in_desktop_package() -> None:
    fake_secret = "SUPER_SECRET_TEST_TOKEN_123"
    payload = _sample_payload("sel-be")
    caller = _FakeGeminiCaller()
    now = [100.0]
    limiter = SimpleRateLimiter(max_requests=1, window_s=60.0, clock=lambda: now[0])
    backend = AskBackendService(
        caller=caller,
        expected_auth_token=fake_secret,
        rate_limiter=limiter,
    )

    # Bad auth rejected.
    unauth = backend.handle_request(BackendRequest(payload.crop_png_bytes, payload.question, auth_token="wrong"))
    assert unauth.status_code == 401 and caller.calls == 0

    # Valid auth succeeds once.
    ok = backend.handle_request(BackendRequest(payload.crop_png_bytes, payload.question, auth_token=fake_secret))
    assert ok.status_code == 200 and ok.ok is True and caller.calls == 1

    # Second request inside rate limit returns 429.
    limited = backend.handle_request(BackendRequest(payload.crop_png_bytes, payload.question, auth_token=fake_secret))
    assert limited.status_code == 429 and limited.error_code == "rate_limited"

    # Zero secret / question / answer leaked in backend audit logs.
    joined = repr(backend.audit_logs)
    assert fake_secret not in joined
    assert "Which day" not in joined
    assert "Thursday" not in joined

    # Desktop `aeris/` package must NEVER reference GEMINI_API_KEY.
    aeris_dir = Path(__file__).resolve().parents[1] / "aeris"
    for py_file in aeris_dir.rglob("*.py"):
        assert "GEMINI_API_KEY" not in py_file.read_text(encoding="utf-8"), f"Key env leaked in {py_file}"

    assert "pyautogui" not in sys.modules
    assert "pynput" not in sys.modules
