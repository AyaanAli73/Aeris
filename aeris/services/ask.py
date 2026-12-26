"""Desktop Ask client talking ONLY to the AERIS backend proxy (Part 11.4).

Security & privacy rules:
- Contains **ZERO** Gemini API keys or provider credentials.
- Sends **only** an explicitly approved PNG crop + reviewed question on a
  single user-initiated ``Send once`` action (never auto-uploads).
- Requires HTTPS for remote backend URLs (``http://`` permitted only on
  loopback ``localhost`` / ``127.0.0.1`` for local development).
- Deduplicates requests by ``selection_id`` so duplicate clicks produce at
  most one outbound request.
- Runs asynchronously on a cancellable daemon thread so the UI never blocks.
- Keeps minimal **non-content** audit logs (no image bytes, no text, no tokens).
- Treats model output strictly as plain answer text (zero OS execution).
"""

from __future__ import annotations

import base64
import json
import re
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Protocol
from urllib.parse import urlparse

from aeris.control.session import Session, is_ai_context_current
from aeris.services.screen_selection import CropPayload

MAX_CROP_BYTES = 2 * 1024 * 1024  # 2 MiB
MAX_QUESTION_CHARS = 1000
MAX_REPLY_CHARS = 4000
DEFAULT_REQUEST_TIMEOUT_S = 15.0
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class AskState(str, Enum):
    """Visible Ask-request lifecycle state."""

    IDLE = "Idle"
    LOADING = "Loading"
    SUCCESS = "Ready"
    CANCELLED = "Cancelled"
    OFFLINE = "Offline"
    QUOTA_EXCEEDED = "QuotaExceeded"
    TIMEOUT = "Timeout"
    ERROR = "Error"


class AskErrorKind(str, Enum):
    """Typed client-side validation and transport errors."""

    NONE = "none"
    OVERSIZED_PAYLOAD = "oversized_payload"
    INVALID_IMAGE = "invalid_image"
    EMPTY_QUESTION = "empty_question"
    DISALLOWED_MEDIA = "disallowed_media"
    INSECURE_URL = "insecure_url"
    DUPLICATE_REQUEST = "duplicate_request"
    OFFLINE = "offline"
    RATE_LIMITED = "rate_limited"
    AUTH_ERROR = "auth_error"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    SERVER_ERROR = "server_error"


@dataclass(frozen=True)
class AskRequestContext:
    """Immutable binding between one outbound Ask request and its live context."""

    request_id: int
    session_id: str
    approval_token: str
    epoch: int
    mode_generation: int


@dataclass(frozen=True)
class AskResponse:
    """Plain-text untrusted response returned from the backend proxy."""

    request_id: int
    ok: bool
    answer_text: str
    state: AskState
    error_kind: AskErrorKind
    status_code: int | None
    message: str
    session_id: str = ""
    approval_token: str = ""
    epoch: int = 0
    mode_generation: int = 0
    stale: bool = False


def sanitize_untrusted_reply(raw_text: str, *, max_chars: int = MAX_REPLY_CHARS) -> str:
    """Treat all model replies & screenshot text as plain untrusted content."""
    if not isinstance(raw_text, str):
        return ""
    cleaned = _CONTROL_CHAR_RE.sub("", raw_text)
    return cleaned[:max_chars].strip()


@dataclass(frozen=True)
class AskAuditLogEntry:
    """Minimal non-content desktop log entry (never logs crop, text, or key)."""

    request_id: int
    state: str
    crop_bytes: int
    question_len: int
    status_code: int | None


def validate_backend_url(url: str) -> tuple[bool, str]:
    """Require HTTPS for remote hosts; allow HTTP strictly on loopback dev hosts."""
    parsed = urlparse(url.strip())
    if parsed.scheme == "https" and parsed.netloc:
        return True, "ok"
    if parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost", "::1"):
        return True, "ok"
    return False, "insecure_url"


def validate_crop_payload(
    payload: CropPayload,
    *,
    max_crop_bytes: int = MAX_CROP_BYTES,
    max_question_chars: int = MAX_QUESTION_CHARS,
) -> tuple[bool, AskErrorKind, str]:
    """Validate approved crop privacy flags, PNG header, size & question length."""
    sel = payload.selection
    if sel.includes_full_desktop or sel.includes_webcam or sel.includes_audio:
        return False, AskErrorKind.DISALLOWED_MEDIA, "Only an approved crop may be sent."
    if not payload.crop_png_bytes.startswith(PNG_MAGIC):
        return False, AskErrorKind.INVALID_IMAGE, "Crop payload must be a valid PNG image."
    if len(payload.crop_png_bytes) > max_crop_bytes:
        return False, AskErrorKind.OVERSIZED_PAYLOAD, "Crop image exceeds maximum allowed size."
    clean_q = payload.question.strip()
    if not clean_q:
        return False, AskErrorKind.EMPTY_QUESTION, "Question cannot be empty."
    if len(clean_q) > max_question_chars:
        return False, AskErrorKind.OVERSIZED_PAYLOAD, "Question exceeds maximum allowed length."
    return True, AskErrorKind.NONE, "ok"


class AskTransport(Protocol):
    """Transport protocol abstracting HTTP calls for deterministic testing."""

    def post_ask(
        self,
        *,
        image_png: bytes,
        question: str,
        timeout_s: float,
        cancel_event: threading.Event,
    ) -> tuple[int, str, str]:
        """Return ``(http_status_code, answer_text, error_message)``."""
        ...


class FakeAskTransport:
    """Deterministic fake transport simulating success, 429, timeout, offline & delay."""

    def __init__(
        self,
        *,
        status_code: int = 200,
        answer_text: str = "Thursday had the most visits (82).",
        error_message: str = "",
        delay_s: float = 0.0,
        raise_exc: BaseException | None = None,
    ) -> None:
        self.status_code = int(status_code)
        self.answer_text = answer_text
        self.error_message = error_message
        self.delay_s = float(delay_s)
        self.raise_exc = raise_exc
        self.calls: list[tuple[int, str]] = []

    def post_ask(
        self,
        *,
        image_png: bytes,
        question: str,
        timeout_s: float,
        cancel_event: threading.Event,
    ) -> tuple[int, str, str]:
        del timeout_s
        self.calls.append((len(image_png), question))
        if self.delay_s > 0.0 and cancel_event.wait(timeout=self.delay_s):
            return 0, "", "cancelled"
        if cancel_event.is_set():
            return 0, "", "cancelled"
        if self.raise_exc is not None:
            raise self.raise_exc
        return self.status_code, self.answer_text, self.error_message


class UrllibAskTransport:
    """Minimal stdlib HTTPS transport calling the AERIS backend (no Gemini key)."""

    def __init__(self, endpoint_url: str, *, backend_auth_token: str = "") -> None:
        ok, reason = validate_backend_url(endpoint_url)
        if not ok:
            raise ValueError(f"Backend URL must use HTTPS for remote hosts ({reason}).")
        self.endpoint_url = endpoint_url.strip()
        self._backend_auth_token = backend_auth_token

    def post_ask(
        self,
        *,
        image_png: bytes,
        question: str,
        timeout_s: float,
        cancel_event: threading.Event,
    ) -> tuple[int, str, str]:
        if cancel_event.is_set():
            return 0, "", "cancelled"
        body = json.dumps(
            {
                "image_png_b64": base64.b64encode(image_png).decode("ascii"),
                "question": question,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._backend_auth_token:
            headers["Authorization"] = f"Bearer {self._backend_auth_token}"
        req = urllib.request.Request(self.endpoint_url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
                data = json.loads(resp.read().decode("utf-8"))
                return int(resp.status), str(data.get("answer_text", "")), str(data.get("message", ""))
        except urllib.error.HTTPError as exc:
            return int(exc.code), "", f"http_{exc.code}"


class AskClient:
    """Non-blocking, deduplicating Ask client with minimal non-content audit logs."""

    def __init__(
        self,
        transport: AskTransport,
        *,
        timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
        max_crop_bytes: int = MAX_CROP_BYTES,
        session_provider: Callable[[], Session] | None = None,
    ) -> None:
        self.transport = transport
        self.timeout_s = float(timeout_s)
        self.max_crop_bytes = int(max_crop_bytes)
        self._session_provider = session_provider

        self.state = AskState.IDLE
        self.answer_text = ""
        self.last_message = "Ready."
        self.audit_logs: list[AskAuditLogEntry] = []

        self._lock = threading.Lock()
        self._active_request_id = 0
        self._cancel_event = threading.Event()
        self._sent_selection_ids: set[str] = set()
        self._applied_response_ids: set[int] = set()
        self._worker: threading.Thread | None = None

    def _is_context_valid(self, ctx: AskRequestContext, cancel_ev: threading.Event) -> bool:
        if ctx.request_id != self._active_request_id or cancel_ev.is_set():
            return False
        if ctx.request_id in self._applied_response_ids:
            return False
        if self._session_provider is not None:
            cur = self._session_provider()
            if not is_ai_context_current(cur, epoch=ctx.epoch, mode_generation=ctx.mode_generation):
                return False
        return True

    def invalidate_context(self, reason: str = "context_changed") -> None:
        """Invalidate any pending reply on Stop or mode change."""
        del reason
        with self._lock:
            self._active_request_id += 1
            self._cancel_event.set()
            self.answer_text = ""
        if self.state is AskState.LOADING:
            self.state = AskState.CANCELLED
            self.last_message = "Cancelled locally — remote processing may already have occurred."

    def _record_log(self, req_id: int, state: AskState, payload: CropPayload, code: int | None) -> None:
        self.audit_logs.append(
            AskAuditLogEntry(
                request_id=req_id,
                state=state.value,
                crop_bytes=len(payload.crop_png_bytes),
                question_len=len(payload.question),
                status_code=code,
            )
        )

    def send_once(
        self,
        payload: CropPayload,
        *,
        session_id: str = "",
        approval_token: str = "",
        epoch: int | None = None,
        mode_generation: int | None = None,
        on_response: Callable[[AskResponse], None] | None = None,
        wait_timeout_s: float | None = None,
    ) -> AskResponse | None:
        """Validate, deduplicate, and send one approved crop + question asynchronously."""
        sel_id = payload.selection.selection_id
        with self._lock:
            if sel_id in self._sent_selection_ids:
                return AskResponse(
                    self._active_request_id,
                    False,
                    "",
                    self.state,
                    AskErrorKind.DUPLICATE_REQUEST,
                    None,
                    "This crop selection was already submitted.",
                )

        ok, err_kind, msg = validate_crop_payload(payload, max_crop_bytes=self.max_crop_bytes)
        if not ok:
            self.state = AskState.ERROR
            self.last_message = msg
            return AskResponse(0, False, "", AskState.ERROR, err_kind, None, msg)

        cur_session = self._session_provider() if self._session_provider is not None else None
        bound_epoch = cur_session.epoch if (epoch is None and cur_session is not None) else (epoch or 0)
        bound_gen = (
            cur_session.mode_generation
            if (mode_generation is None and cur_session is not None)
            else (mode_generation or 0)
        )
        bound_token = approval_token or (payload.approved_digest or "")

        with self._lock:
            self._sent_selection_ids.add(sel_id)
            self._active_request_id += 1
            req_id = self._active_request_id
            cancel_ev = threading.Event()
            self._cancel_event = cancel_ev
            ctx = AskRequestContext(
                request_id=req_id,
                session_id=session_id or sel_id,
                approval_token=bound_token,
                epoch=bound_epoch,
                mode_generation=bound_gen,
            )

        self.state = AskState.LOADING
        self.answer_text = ""
        self.last_message = "Sending approved crop to backend…"
        done_ev = threading.Event()
        holder: list[AskResponse] = []

        def _worker() -> None:
            try:
                status_code, answer, err_msg = self.transport.post_ask(
                    image_png=payload.crop_png_bytes,
                    question=payload.question.strip(),
                    timeout_s=self.timeout_s,
                    cancel_event=cancel_ev,
                )
                safe_answer = sanitize_untrusted_reply(answer)
                if cancel_ev.is_set():
                    resp = AskResponse(req_id, False, "", AskState.CANCELLED, AskErrorKind.CANCELLED, None, "Request cancelled.", ctx.session_id, ctx.approval_token, ctx.epoch, ctx.mode_generation, stale=True)
                elif status_code == 200:
                    resp = AskResponse(req_id, True, safe_answer, AskState.SUCCESS, AskErrorKind.NONE, 200, "Answer ready.", ctx.session_id, ctx.approval_token, ctx.epoch, ctx.mode_generation, stale=False)
                elif status_code == 429:
                    resp = AskResponse(req_id, False, "", AskState.QUOTA_EXCEEDED, AskErrorKind.RATE_LIMITED, 429, "Quota or rate limit exceeded. Try again later.", ctx.session_id, ctx.approval_token, ctx.epoch, ctx.mode_generation, stale=False)
                elif status_code in (401, 403):
                    resp = AskResponse(req_id, False, "", AskState.ERROR, AskErrorKind.AUTH_ERROR, status_code, "Backend authentication failed.", ctx.session_id, ctx.approval_token, ctx.epoch, ctx.mode_generation, stale=False)
                else:
                    resp = AskResponse(req_id, False, "", AskState.ERROR, AskErrorKind.SERVER_ERROR, status_code, err_msg or "Backend error.", ctx.session_id, ctx.approval_token, ctx.epoch, ctx.mode_generation, stale=False)
            except TimeoutError:
                resp = AskResponse(req_id, False, "", AskState.TIMEOUT, AskErrorKind.TIMEOUT, None, "Request timed out.", ctx.session_id, ctx.approval_token, ctx.epoch, ctx.mode_generation, stale=False)
            except OSError:
                resp = AskResponse(req_id, False, "", AskState.OFFLINE, AskErrorKind.OFFLINE, None, "Offline — could not reach backend.", ctx.session_id, ctx.approval_token, ctx.epoch, ctx.mode_generation, stale=False)
            except Exception:  # noqa: BLE001
                resp = AskResponse(req_id, False, "", AskState.ERROR, AskErrorKind.SERVER_ERROR, None, "Unexpected client error.", ctx.session_id, ctx.approval_token, ctx.epoch, ctx.mode_generation, stale=False)

            with self._lock:
                if not self._is_context_valid(ctx, cancel_ev):
                    stale_resp = AskResponse(
                        resp.request_id,
                        False,
                        "",
                        AskState.CANCELLED,
                        AskErrorKind.CANCELLED,
                        resp.status_code,
                        "Stale response discarded.",
                        ctx.session_id,
                        ctx.approval_token,
                        ctx.epoch,
                        ctx.mode_generation,
                        stale=True,
                    )
                    holder.append(stale_resp)
                    done_ev.set()
                    return
                self._applied_response_ids.add(req_id)
                self.state = resp.state
                self.answer_text = resp.answer_text if resp.ok else ""
                self.last_message = resp.message
                self._record_log(req_id, resp.state, payload, resp.status_code)

            holder.append(resp)
            done_ev.set()
            if on_response is not None:
                on_response(resp)

        t = threading.Thread(target=_worker, name=f"aeris-ask-{req_id}", daemon=True)
        self._worker = t
        t.start()

        if wait_timeout_s is not None:
            if not done_ev.wait(timeout=max(0.0, wait_timeout_s)):
                cancel_ev.set()
                with self._lock:
                    if req_id == self._active_request_id:
                        self._active_request_id += 1
                        self.state = AskState.TIMEOUT
                        self.last_message = "Request timed out."
                        self._record_log(req_id, AskState.TIMEOUT, payload, None)
                return AskResponse(req_id, False, "", AskState.TIMEOUT, AskErrorKind.TIMEOUT, None, "Request timed out.", ctx.session_id, ctx.approval_token, ctx.epoch, ctx.mode_generation, stale=True)
            return holder[0] if holder else None
        return None

    def cancel(self) -> None:
        self.invalidate_context("cancelled")

    def shutdown(self) -> None:
        self.cancel()
        if self._worker is not None:
            self._worker.join(timeout=1.0)
            self._worker = None
