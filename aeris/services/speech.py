"""Optional local microphone capture & Whisper transcription service (Part 11.1).

Design rules:
- Optional extension completely isolated from core offline startup.
- Zero automatic background listening; microphone opens ONLY after explicit
  ``start_listening()`` and is ALWAYS released in ``finally`` on Stop/Cancel.
- Zero persistent raw audio storage (in-memory bytes cleared after transcription).
- Zero network requests; uses a local Whisper-compatible model only when
  explicitly configured and available.
- Cancellable background worker with monotonic ``request_id`` isolation so
  stale transcription results can never overwrite newer edits or Discard.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol

DEFAULT_MAX_CAPTURE_S = 10.0  # short bounded utterance (trial)
DEFAULT_TRANSCRIBE_TIMEOUT_S = 15.0
SUPPORTED_LANGUAGES: tuple[tuple[str, str], ...] = (
    ("auto", "Auto (En/Hi)"),
    ("en", "English"),
    ("hi", "Hindi"),
)


class MicState(str, Enum):
    """Visible microphone lifecycle state."""

    IDLE = "Idle"
    LISTENING = "Listening"
    TRANSCRIBING = "Transcribing"
    READY = "Ready"
    CANCELLED = "Cancelled"
    ERROR = "Error"


class SpeechErrorKind(str, Enum):
    """Typed errors for microphone capture and local Whisper transcription."""

    NONE = "none"
    NO_DEVICE = "no_device"
    PERMISSION_DENIED = "permission_denied"
    BUSY = "busy"
    MODEL_MISSING = "model_missing"
    DEPENDENCY_UNAVAILABLE = "dependency_unavailable"
    TIMEOUT = "timeout"
    RECORDER_ERROR = "recorder_error"
    TRANSCRIBE_ERROR = "transcribe_error"


@dataclass(frozen=True)
class MicDevice:
    """Selectable audio input device metadata."""

    device_id: str
    label: str


@dataclass(frozen=True)
class AudioCaptureResult:
    """Ephemeral in-memory audio capture payload (never written to disk)."""

    ok: bool
    samples_pcm: bytes
    sample_rate: int
    duration_s: float
    error_kind: SpeechErrorKind = SpeechErrorKind.NONE
    message: str = ""


@dataclass(frozen=True)
class TranscriptResult:
    """Immutable transcription output bound to a single ``request_id``."""

    request_id: int
    ok: bool
    text: str
    language: str
    duration_s: float
    error_kind: SpeechErrorKind = SpeechErrorKind.NONE
    message: str = ""


class AudioRecorder(Protocol):
    """Adapter contract for bounded local microphone capture."""

    def list_devices(self) -> tuple[MicDevice, ...]:
        ...

    def start(self, device_id: str, max_duration_s: float) -> tuple[bool, SpeechErrorKind, str]:
        ...

    def stop(self) -> AudioCaptureResult:
        ...

    def release(self) -> None:
        ...


class WhisperTranscriber(Protocol):
    """Adapter contract for offline local Whisper-compatible transcription."""

    def is_available(self) -> tuple[bool, SpeechErrorKind, str]:
        ...

    def transcribe(
        self,
        request_id: int,
        audio_bytes: bytes,
        sample_rate: int,
        language: str,
        cancel_event: threading.Event,
    ) -> TranscriptResult:
        ...


class FakeAudioRecorder:
    """Deterministic fake recorder tracking explicit open/release counts."""

    def __init__(
        self,
        *,
        devices: tuple[MicDevice, ...] = (MicDevice("mic-0", "Default Microphone"),),
        start_error: SpeechErrorKind = SpeechErrorKind.NONE,
        start_message: str = "",
        audio_bytes: bytes = b"\x00\x01" * 1600,
        sample_rate: int = 16000,
        duration_s: float = 1.5,
    ) -> None:
        self.devices = devices
        self.start_error = start_error
        self.start_message = start_message
        self.audio_bytes = audio_bytes
        self.sample_rate = sample_rate
        self.duration_s = duration_s
        self.is_open = False
        self.open_count = 0
        self.release_count = 0

    def list_devices(self) -> tuple[MicDevice, ...]:
        return self.devices

    def start(self, device_id: str, max_duration_s: float) -> tuple[bool, SpeechErrorKind, str]:
        del max_duration_s
        if self.start_error is not SpeechErrorKind.NONE:
            return False, self.start_error, self.start_message or self.start_error.value
        if not self.devices or not any(d.device_id == device_id for d in self.devices):
            return False, SpeechErrorKind.NO_DEVICE, "Selected microphone was not found."
        self.is_open = True
        self.open_count += 1
        return True, SpeechErrorKind.NONE, "ok"

    def stop(self) -> AudioCaptureResult:
        if not self.is_open:
            return AudioCaptureResult(False, b"", self.sample_rate, 0.0, SpeechErrorKind.RECORDER_ERROR, "Microphone not active.")
        return AudioCaptureResult(True, self.audio_bytes, self.sample_rate, self.duration_s)

    def release(self) -> None:
        if self.is_open:
            self.is_open = False
            self.release_count += 1


class FakeWhisperTranscriber:
    """Offline fake Whisper backend supporting delay, missing model & cancel."""

    def __init__(
        self,
        *,
        available: bool = True,
        unavailable_kind: SpeechErrorKind = SpeechErrorKind.MODEL_MISSING,
        transcript_text: str = "Which day had the most visits?",
        delay_s: float = 0.0,
        fail_kind: SpeechErrorKind = SpeechErrorKind.NONE,
    ) -> None:
        self.available = available
        self.unavailable_kind = unavailable_kind
        self.transcript_text = transcript_text
        self.delay_s = float(delay_s)
        self.fail_kind = fail_kind
        self.call_count = 0

    def is_available(self) -> tuple[bool, SpeechErrorKind, str]:
        if not self.available:
            return False, self.unavailable_kind, f"Local Whisper model unavailable ({self.unavailable_kind.value})."
        return True, SpeechErrorKind.NONE, "ok"

    def transcribe(
        self,
        request_id: int,
        audio_bytes: bytes,
        sample_rate: int,
        language: str,
        cancel_event: threading.Event,
    ) -> TranscriptResult:
        del audio_bytes, sample_rate
        self.call_count += 1
        if self.delay_s > 0.0:
            # Respect cooperative cancellation without blocking indefinitely.
            if cancel_event.wait(timeout=self.delay_s):
                return TranscriptResult(request_id, False, "", language, 0.0, SpeechErrorKind.TRANSCRIBE_ERROR, "cancelled")
        if cancel_event.is_set():
            return TranscriptResult(request_id, False, "", language, 0.0, SpeechErrorKind.TRANSCRIBE_ERROR, "cancelled")
        if self.fail_kind is not SpeechErrorKind.NONE:
            return TranscriptResult(request_id, False, "", language, 0.0, self.fail_kind, self.fail_kind.value)
        return TranscriptResult(request_id, True, self.transcript_text, language, 0.05)


class LocalWhisperTranscriber:
    """Optional lazy local Whisper wrapper (never downloads or touches network)."""

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = Path(model_path) if model_path is not None else None

    def is_available(self) -> tuple[bool, SpeechErrorKind, str]:
        if self.model_path is None or not self.model_path.exists():
            return False, SpeechErrorKind.MODEL_MISSING, "No local Whisper model file configured."
        try:
            import faster_whisper  # type: ignore[import-not-found]  # noqa: F401, PLC0415
        except Exception:  # noqa: BLE001
            return False, SpeechErrorKind.DEPENDENCY_UNAVAILABLE, "Optional package 'faster-whisper' is not installed."
        return True, SpeechErrorKind.NONE, "ok"

    def transcribe(
        self,
        request_id: int,
        audio_bytes: bytes,
        sample_rate: int,
        language: str,
        cancel_event: threading.Event,
    ) -> TranscriptResult:
        del audio_bytes, sample_rate
        if cancel_event.is_set():
            return TranscriptResult(request_id, False, "", language, 0.0, SpeechErrorKind.TRANSCRIBE_ERROR, "cancelled")
        ok, kind, msg = self.is_available()
        if not ok:
            return TranscriptResult(request_id, False, "", language, 0.0, kind, msg)
        return TranscriptResult(
            request_id,
            False,
            "",
            language,
            0.0,
            SpeechErrorKind.DEPENDENCY_UNAVAILABLE,
            "Local Whisper backend configured; live PCM decoder pending model verification.",
        )


class SpeechSessionController:
    """Coordinates explicit Start/Stop, mic release, cancellation & stale rejection."""

    def __init__(
        self,
        recorder: AudioRecorder,
        transcriber: WhisperTranscriber,
        *,
        max_capture_s: float = DEFAULT_MAX_CAPTURE_S,
        timeout_s: float = DEFAULT_TRANSCRIBE_TIMEOUT_S,
    ) -> None:
        self.recorder = recorder
        self.transcriber = transcriber
        self.max_capture_s = float(max_capture_s)
        self.timeout_s = float(timeout_s)

        self.state = MicState.IDLE
        self.last_error = SpeechErrorKind.NONE
        self.last_message = "Microphone idle."
        self.language = "auto"
        self.transcript = ""

        self._lock = threading.Lock()
        self._active_request_id = 0
        self._cancel_event = threading.Event()
        self._worker: threading.Thread | None = None

    def list_devices(self) -> tuple[MicDevice, ...]:
        try:
            return self.recorder.list_devices()
        except Exception:  # noqa: BLE001
            return ()

    def set_language(self, code: str) -> str:
        allowed = {c for c, _label in SUPPORTED_LANGUAGES}
        if code not in allowed:
            raise ValueError(f"Unsupported language code: {code!r}")
        self.language = code
        return self.language

    def set_transcript(self, text: str) -> str:
        self.transcript = text
        return self.transcript

    def start_listening(self, device_id: str) -> tuple[bool, str]:
        if not device_id:
            self.state = MicState.ERROR
            self.last_error = SpeechErrorKind.NO_DEVICE
            self.last_message = "No microphone selected."
            return False, self.last_message

        self.cancel()
        ok, err_kind, msg = self.recorder.start(device_id, self.max_capture_s)
        if not ok:
            self.state = MicState.ERROR
            self.last_error = err_kind
            self.last_message = msg or err_kind.value
            return False, self.last_message

        self.state = MicState.LISTENING
        self.last_error = SpeechErrorKind.NONE
        self.last_message = f"Listening (max {self.max_capture_s:g} s)…"
        return True, self.last_message

    def stop_and_transcribe(
        self,
        *,
        on_result: Callable[[TranscriptResult], None] | None = None,
        wait_timeout_s: float | None = None,
    ) -> TranscriptResult | None:
        """Stop mic, ALWAYS release it, transcribe locally with timeout & cancel safety."""
        try:
            capture = self.recorder.stop()
        finally:
            # Always release microphone regardless of stop/transcribe outcome.
            self.recorder.release()

        if not capture.ok:
            self.state = MicState.ERROR
            self.last_error = capture.error_kind
            self.last_message = capture.message
            return None

        avail, avail_kind, avail_msg = self.transcriber.is_available()
        if not avail:
            # Drop ephemeral raw audio immediately.
            del capture
            self.state = MicState.ERROR
            self.last_error = avail_kind
            self.last_message = avail_msg
            return TranscriptResult(self._active_request_id, False, "", self.language, 0.0, avail_kind, avail_msg)

        with self._lock:
            self._active_request_id += 1
            req_id = self._active_request_id
            cancel_ev = threading.Event()
            self._cancel_event = cancel_ev

        self.state = MicState.TRANSCRIBING
        self.last_error = SpeechErrorKind.NONE
        self.last_message = "Transcribing locally…"

        audio_bytes = capture.samples_pcm
        sample_rate = capture.sample_rate
        lang = self.language
        # Drop capture reference as soon as audio bytes are passed to worker.
        del capture

        result_holder: list[TranscriptResult] = []
        done_event = threading.Event()

        def _run() -> None:
            try:
                res = self.transcriber.transcribe(req_id, audio_bytes, sample_rate, lang, cancel_ev)
            except Exception as exc:  # noqa: BLE001
                res = TranscriptResult(req_id, False, "", lang, 0.0, SpeechErrorKind.TRANSCRIBE_ERROR, type(exc).__name__)
            result_holder.append(res)
            done_event.set()
            # Apply only if still current request (stale results strictly ignored!).
            with self._lock:
                if req_id != self._active_request_id or cancel_ev.is_set():
                    return
            self._apply_result(res)
            if on_result is not None:
                on_result(res)

        worker = threading.Thread(target=_run, name=f"aeris-whisper-{req_id}", daemon=True)
        self._worker = worker
        worker.start()

        if wait_timeout_s is not None:
            finished = done_event.wait(timeout=max(0.0, wait_timeout_s))
            if not finished:
                cancel_ev.set()
                with self._lock:
                    if req_id == self._active_request_id:
                        self._active_request_id += 1
                        self.state = MicState.ERROR
                        self.last_error = SpeechErrorKind.TIMEOUT
                        self.last_message = "Transcription timed out."
                return TranscriptResult(req_id, False, "", lang, 0.0, SpeechErrorKind.TIMEOUT, "Transcription timed out.")
            return result_holder[0] if result_holder else None
        return None

    def _apply_result(self, res: TranscriptResult) -> None:
        if res.ok:
            self.transcript = res.text
            self.state = MicState.READY
            self.last_error = SpeechErrorKind.NONE
            self.last_message = "Transcript ready — edit or discard."
        else:
            self.state = MicState.ERROR
            self.last_error = res.error_kind
            self.last_message = res.message or res.error_kind.value

    def cancel(self) -> None:
        """Cancel any in-flight transcription and release microphone cleanly."""
        with self._lock:
            self._active_request_id += 1
            self._cancel_event.set()
        try:
            self.recorder.release()
        except Exception:  # noqa: BLE001
            pass
        if self.state in (MicState.LISTENING, MicState.TRANSCRIBING):
            self.state = MicState.CANCELLED
            self.last_message = "Cancelled — microphone released."

    def discard(self) -> None:
        """Cancel active capture/job and clear the transcript draft."""
        self.cancel()
        self.transcript = ""
        self.state = MicState.IDLE
        self.last_error = SpeechErrorKind.NONE
        self.last_message = "Transcript discarded."

    def shutdown(self) -> None:
        self.cancel()
        if self._worker is not None:
            self._worker.join(timeout=1.0)
            self._worker = None
