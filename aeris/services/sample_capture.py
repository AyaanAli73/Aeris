"""Numerical landmark sample capture with session-level train/test split (Part 12.2).

Design rules:
- Pure standard-library module (no Qt, OpenCV, disk photos, or OS input).
- Stores **numerical landmarks and metadata only** — never raw video or images.
- Requires a clear valid hand lock matching the session's selected hand tag and
  complete finite 21-point landmarks.
- Bounds sample count per session and minimum inter-sample interval to avoid
  near-duplicate frames.
- Partitions train and test strictly by **entire recording session** and never
  crosses profile boundaries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

LANDMARKS_COUNT = 21
DEFAULT_MAX_SAMPLES_PER_SESSION = 60
DEFAULT_MIN_SAMPLE_INTERVAL_S = 0.120  # bounded rate avoiding near-duplicates
NEGATIVE_LABELS: frozenset[str] = frozenset({"rest", "neutral", "negative", "similar_negative"})


@dataclass(frozen=True)
class LandmarkSample:
    """Image-free numerical 21-landmark sample tagged with session & profile."""

    sample_id: str
    profile_id: str
    session_id: str
    label: str
    hand_tag: str
    angle_tag: str
    timestamp_s: float
    landmarks: tuple[tuple[float, float, float], ...]
    quality_ok: bool


@dataclass(frozen=True)
class CaptureSessionMeta:
    """Metadata for one explicit landmark recording session."""

    profile_id: str
    session_id: str
    label: str
    hand_tag: str
    split_role: str  # "train" | "test"


@dataclass(frozen=True)
class SessionSplit:
    """Strictly disjoint session-partitioned dataset for one profile."""

    profile_id: str
    train_sessions: tuple[str, ...]
    test_sessions: tuple[str, ...]
    train_samples: tuple[LandmarkSample, ...]
    test_samples: tuple[LandmarkSample, ...]


@dataclass(frozen=True)
class SampleCaptureResult:
    """Explicit outcome of attempting to record one sample frame."""

    accepted: bool
    sample: LandmarkSample | None
    reason: str


def _extract_finite_landmarks(hand: object | None) -> tuple[tuple[float, float, float], ...] | None:
    lms = getattr(hand, "landmarks", None)
    if hand is None or lms is None or len(lms) != LANDMARKS_COUNT:
        return None
    out: list[tuple[float, float, float]] = []
    for lm in lms:
        x = getattr(lm, "x", None)
        y = getattr(lm, "y", None)
        z = getattr(lm, "z", 0.0)
        if not all(
            v is not None and not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)
            for v in (x, y, z)
        ):
            return None
        out.append((float(x), float(y), float(z)))
    return tuple(out)


class SampleDatasetStore:
    """In-memory numerical landmark store enforcing session & profile isolation."""

    def __init__(
        self,
        *,
        max_samples_per_session: int = DEFAULT_MAX_SAMPLES_PER_SESSION,
        min_sample_interval_s: float = DEFAULT_MIN_SAMPLE_INTERVAL_S,
    ) -> None:
        if max_samples_per_session < 1:
            raise ValueError("max_samples_per_session must be >= 1.")
        if min_sample_interval_s < 0.0 or not math.isfinite(min_sample_interval_s):
            raise ValueError("min_sample_interval_s must be finite and non-negative.")
        self.max_samples_per_session = int(max_samples_per_session)
        self.min_sample_interval_s = float(min_sample_interval_s)

        self._sessions: dict[tuple[str, str], CaptureSessionMeta] = {}
        self._samples: dict[tuple[str, str], list[LandmarkSample]] = {}
        self._active_key: tuple[str, str] | None = None
        self._active_buffer: list[LandmarkSample] = []
        self._last_ts: float | None = None
        self._counter = 0

    def start_session(
        self,
        profile_id: str,
        session_id: str,
        label: str,
        hand_tag: str,
        *,
        split_role: str = "train",
    ) -> tuple[bool, str]:
        if not profile_id or not session_id or not label or not hand_tag:
            return False, "missing_metadata"
        if split_role not in ("train", "test"):
            return False, "invalid_split_role"
        key = (profile_id, session_id)
        if key in self._sessions:
            return False, "session_already_exists"
        self._sessions[key] = CaptureSessionMeta(profile_id, session_id, label, hand_tag, split_role)
        self._active_key = key
        self._active_buffer = []
        self._last_ts = None
        return True, "session_started"

    def record_sample(
        self,
        hand: object | None,
        *,
        timestamp_s: float,
        lock_valid: bool,
        selected_hand: str | None,
        angle_tag: str = "front",
    ) -> SampleCaptureResult:
        if self._active_key is None:
            return SampleCaptureResult(False, None, "no_active_session")
        meta = self._sessions[self._active_key]

        if not lock_valid or not selected_hand or selected_hand != meta.hand_tag:
            return SampleCaptureResult(False, None, "lock_invalid_or_wrong_hand")

        if not math.isfinite(timestamp_s):
            return SampleCaptureResult(False, None, "invalid_timestamp")

        if len(self._active_buffer) >= self.max_samples_per_session:
            return SampleCaptureResult(False, None, "session_sample_cap_reached")

        if self._last_ts is not None and (timestamp_s - self._last_ts) + 1e-12 < self.min_sample_interval_s:
            return SampleCaptureResult(False, None, "too_soon_duplicate_frame")

        coords = _extract_finite_landmarks(hand)
        if coords is None:
            return SampleCaptureResult(False, None, "incomplete_or_non_finite_landmarks")

        self._counter += 1
        sample = LandmarkSample(
            sample_id=f"smp-{self._counter}",
            profile_id=meta.profile_id,
            session_id=meta.session_id,
            label=meta.label,
            hand_tag=meta.hand_tag,
            angle_tag=str(angle_tag or "front"),
            timestamp_s=float(timestamp_s),
            landmarks=coords,
            quality_ok=True,
        )
        self._active_buffer.append(sample)
        self._last_ts = float(timestamp_s)
        return SampleCaptureResult(True, sample, "accepted")

    def finish_session(self) -> int:
        if self._active_key is None:
            return 0
        key = self._active_key
        count = len(self._active_buffer)
        self._samples[key] = list(self._active_buffer)
        self._active_key = None
        self._active_buffer = []
        self._last_ts = None
        return count

    def cancel_session(self) -> int:
        if self._active_key is None:
            return 0
        key = self._active_key
        dropped = len(self._active_buffer)
        self._sessions.pop(key, None)
        self._active_key = None
        self._active_buffer = []
        self._last_ts = None
        return dropped

    def delete_session(self, profile_id: str, session_id: str) -> int:
        key = (profile_id, session_id)
        if self._active_key == key:
            return self.cancel_session()
        self._sessions.pop(key, None)
        removed = self._samples.pop(key, [])
        return len(removed)

    def list_sessions(self, profile_id: str | None = None) -> tuple[CaptureSessionMeta, ...]:
        if profile_id is None:
            return tuple(self._sessions.values())
        return tuple(m for m in self._sessions.values() if m.profile_id == profile_id)

    def samples_for_session(self, profile_id: str, session_id: str) -> tuple[LandmarkSample, ...]:
        return tuple(self._samples.get((profile_id, session_id), ()))

    def has_negatives(self, profile_id: str) -> bool:
        for (pid, _sid), items in self._samples.items():
            if pid == profile_id and any(s.label.lower() in NEGATIVE_LABELS for s in items):
                return True
        return False

    def build_session_split(
        self,
        profile_id: str,
        *,
        train_session_ids: tuple[str, ...],
        test_session_ids: tuple[str, ...],
    ) -> tuple[SessionSplit | None, str]:
        """Build a strictly disjoint session-level train/test split for one profile."""
        train_set = set(train_session_ids)
        test_set = set(test_session_ids)
        if not train_set or not test_set:
            return None, "missing_train_or_test_sessions"
        if train_set & test_set:
            return None, "overlapping_sessions"

        train_samples: list[LandmarkSample] = []
        test_samples: list[LandmarkSample] = []

        for sid in train_session_ids:
            key = (profile_id, sid)
            if key not in self._samples:
                return None, "session_not_found_in_profile"
            train_samples.extend(self._samples[key])

        for sid in test_session_ids:
            key = (profile_id, sid)
            if key not in self._samples:
                return None, "session_not_found_in_profile"
            test_samples.extend(self._samples[key])

        return (
            SessionSplit(
                profile_id=profile_id,
                train_sessions=tuple(train_session_ids),
                test_sessions=tuple(test_session_ids),
                train_samples=tuple(train_samples),
                test_samples=tuple(test_samples),
            ),
            "ok",
        )
