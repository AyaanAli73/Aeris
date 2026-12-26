"""Server-side backend proxy for optional Gemini crop questions (Part 11.4).

Security rules:
- ``GEMINI_API_KEY`` is read **strictly** from the server environment or secret
  store — NEVER bundled in or sent to the AERIS desktop application.
- Validates backend auth token (``AERIS_BACKEND_TOKEN`` via constant-time
  compare), PNG magic bytes, bounded image size (2 MiB), and question length.
- Enforces per-client rate limiting (HTTP 429 on quota exhaustion).
- Emits minimal **non-content** logs (status code, size, duration only —
  never image bytes, question text, answer text, or credentials).
- Uses the official ``google-genai`` SDK lazily only when explicitly invoked
  with server-side credentials (never invents model versions or keys).
"""

from __future__ import annotations

import hmac
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Protocol

MAX_IMAGE_BYTES = 2 * 1024 * 1024  # 2 MiB
MAX_QUESTION_CHARS = 1000
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
DEFAULT_RATE_LIMIT_COUNT = 10
DEFAULT_RATE_LIMIT_WINDOW_S = 60.0


@dataclass(frozen=True)
class BackendRequest:
    """Validated inbound payload sent over HTTPS to the backend proxy."""

    image_png: bytes
    question: str
    auth_token: str = ""
    client_id: str = "default"


@dataclass(frozen=True)
class BackendResponse:
    """Structured HTTP-like response returned to the desktop client."""

    status_code: int
    ok: bool
    answer_text: str
    error_code: str = ""
    message: str = ""


@dataclass(frozen=True)
class BackendAuditLog:
    """Minimal non-content log entry (zero media, zero text, zero secrets)."""

    client_id: str
    status_code: int
    image_bytes: int
    question_len: int
    error_code: str


class GeminiCaller(Protocol):
    """Protocol abstracting the official Gemini SDK for deterministic testing."""

    def generate_answer(self, image_png: bytes, question: str) -> str:
        ...


class SimpleRateLimiter:
    """In-memory sliding-window rate limiter returning False when quota exceeded."""

    def __init__(
        self,
        *,
        max_requests: int = DEFAULT_RATE_LIMIT_COUNT,
        window_s: float = DEFAULT_RATE_LIMIT_WINDOW_S,
        clock=time.monotonic,
    ) -> None:
        self.max_requests = int(max_requests)
        self.window_s = float(window_s)
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, client_id: str) -> bool:
        now = float(self._clock())
        with self._lock:
            q = self._hits.setdefault(client_id, deque())
            cutoff = now - self.window_s
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                return False
            q.append(now)
            return True


class GoogleGenAICaller:
    """Optional lazy caller using the official ``google-genai`` server SDK.

    Reads ``GEMINI_API_KEY`` and ``AERIS_GEMINI_MODEL`` strictly from server
    environment variables. Never embeds or logs credentials.
    """

    def __init__(self, model_env: str = "AERIS_GEMINI_MODEL") -> None:
        self._model_env = model_env

    def generate_answer(self, image_png: bytes, question: str) -> str:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("server_missing_api_key")
        model = os.environ.get(self._model_env, "").strip()
        if not model:
            raise RuntimeError("server_missing_model_config")
        from google import genai  # type: ignore[import-not-found]  # noqa: PLC0415
        from google.genai import types  # type: ignore[import-not-found]  # noqa: PLC0415

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=image_png, mime_type="image/png"),
                question,
            ],
        )
        return str(getattr(response, "text", "") or "").strip()


class AskBackendService:
    """Server-side handler enforcing auth, validation, rate limit & non-content logs."""

    def __init__(
        self,
        caller: GeminiCaller | None = None,
        *,
        expected_auth_token: str | None = None,
        rate_limiter: SimpleRateLimiter | None = None,
        max_image_bytes: int = MAX_IMAGE_BYTES,
        max_question_chars: int = MAX_QUESTION_CHARS,
    ) -> None:
        self.caller = caller if caller is not None else GoogleGenAICaller()
        self._expected_token = (
            expected_auth_token
            if expected_auth_token is not None
            else os.environ.get("AERIS_BACKEND_TOKEN", "")
        )
        self.rate_limiter = rate_limiter if rate_limiter is not None else SimpleRateLimiter()
        self.max_image_bytes = int(max_image_bytes)
        self.max_question_chars = int(max_question_chars)
        self.audit_logs: list[BackendAuditLog] = []

    def _log(self, req: BackendRequest, status_code: int, error_code: str = "") -> None:
        self.audit_logs.append(
            BackendAuditLog(
                client_id=req.client_id,
                status_code=status_code,
                image_bytes=len(req.image_png),
                question_len=len(req.question),
                error_code=error_code,
            )
        )

    def handle_request(self, req: BackendRequest) -> BackendResponse:
        # 1. Authenticate deployed backend requests using constant-time comparison.
        if self._expected_token:
            if not hmac.compare_digest(req.auth_token, self._expected_token):
                self._log(req, 401, "unauthorized")
                return BackendResponse(401, False, "", "unauthorized", "Backend authentication failed.")

        # 2. Enforce rate / usage limits.
        if not self.rate_limiter.allow(req.client_id):
            self._log(req, 429, "rate_limited")
            return BackendResponse(429, False, "", "rate_limited", "Usage limit reached. Try again later.")

        # 3. Validate PNG image type and bounded size.
        if not req.image_png.startswith(PNG_MAGIC):
            self._log(req, 400, "invalid_image_type")
            return BackendResponse(400, False, "", "invalid_image_type", "Only PNG crops are accepted.")
        if len(req.image_png) > self.max_image_bytes:
            self._log(req, 413, "payload_too_large")
            return BackendResponse(413, False, "", "payload_too_large", "Image crop exceeds maximum size.")

        # 4. Validate question text.
        clean_q = req.question.strip()
        if not clean_q:
            self._log(req, 400, "empty_question")
            return BackendResponse(400, False, "", "empty_question", "Question cannot be empty.")
        if len(clean_q) > self.max_question_chars:
            self._log(req, 400, "question_too_long")
            return BackendResponse(400, False, "", "question_too_long", "Question exceeds length limit.")

        # 5. Forward strictly to server-side Gemini caller.
        try:
            answer = self.caller.generate_answer(req.image_png, clean_q)
        except RuntimeError as exc:
            code = str(exc)
            # Never expose secret values or tracebacks in client responses.
            safe_code = code if code in ("server_missing_api_key", "server_missing_model_config") else "upstream_error"
            self._log(req, 503, safe_code)
            return BackendResponse(503, False, "", safe_code, "Ask backend service is not configured.")
        except Exception:  # noqa: BLE001
            self._log(req, 502, "upstream_error")
            return BackendResponse(502, False, "", "upstream_error", "Upstream model request failed.")

        self._log(req, 200, "")
        return BackendResponse(200, True, answer, "", "ok")
