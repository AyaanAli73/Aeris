"""MediaPipe Tasks VIDEO-mode hand landmark detector wrapper.

Design rules for Phase 3 Part 3.2:
- Converts BGR frames to contiguous RGB without mutating the unmirrored source.
- Enforces strictly increasing millisecond timestamps per detector instance
  (required by MediaPipe Tasks RunningMode.VIDEO).
- Defaults to num_hands=2 with configurable confidence settings.
- Returns immutable FrameLandmarks bound to the exact input epoch/sequence/time.
- Validates all observations; never invents missing or malformed landmarks.
- Closes and recreates the detector cleanly at session (epoch) boundaries.
- Provides a capacity-1 LatestObservationMailbox so backlog stays bounded.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np

from aeris.capture.frame_clock import FramePacket
from aeris.vision.model_loader import (
    EXPECTED_MODEL_SHA256,
    ModelStatus,
    close_detector,
    resolve_model_path,
    validate_model_file,
)
from aeris.vision.types import (
    LANDMARKS_PER_HAND,
    DetectionErrorKind,
    FrameLandmarks,
    HandDetectorConfig,
    HandObservation,
    LandmarkPoint,
)


def bgr_to_rgb_contiguous(bgr: np.ndarray) -> np.ndarray:
    """Convert a BGR/BGRA array to a detached contiguous uint8 RGB array."""
    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] not in (3, 4):
        raise ValueError("Expected a 3D BGR/BGRA NumPy array.")
    if bgr.shape[0] <= 0 or bgr.shape[1] <= 0:
        raise ValueError("Frame dimensions must be positive.")
    return np.ascontiguousarray(bgr[:, :, 2::-1], dtype=np.uint8)


def to_strictly_increasing_ms(
    timestamp_s: float,
    last_timestamp_ms: int | None,
) -> int:
    """Convert monotonic seconds to strictly increasing integer milliseconds."""
    candidate = int(round(timestamp_s * 1000.0))
    if last_timestamp_ms is not None and candidate <= last_timestamp_ms:
        return last_timestamp_ms + 1
    return candidate


def _extract_handedness(raw_handedness: object, hand_index: int) -> tuple[str | None, float | None]:
    if not isinstance(raw_handedness, (list, tuple)) or hand_index >= len(raw_handedness):
        return None, None
    categories = raw_handedness[hand_index]
    if not isinstance(categories, (list, tuple)) or not categories:
        return None, None
    first = categories[0]
    name = getattr(first, "category_name", None)
    score = getattr(first, "score", None)
    clean_name = name if isinstance(name, str) and name else None
    clean_score = float(score) if isinstance(score, (int, float)) and math.isfinite(score) else None
    return clean_name, clean_score


def parse_hand_landmarks(
    raw_result: object,
) -> tuple[tuple[HandObservation, ...], DetectionErrorKind, str]:
    """Validate and convert a raw MediaPipe HandLandmarkerResult into immutable tuples."""
    if raw_result is None:
        return (), DetectionErrorKind.NONE, ""

    raw_hands = getattr(raw_result, "hand_landmarks", None)
    if raw_hands is None:
        return (), DetectionErrorKind.NONE, ""
    if not isinstance(raw_hands, (list, tuple)):
        return (), DetectionErrorKind.MALFORMED_RESULT, "hand_landmarks is not a sequence."

    raw_handedness = getattr(raw_result, "handedness", None)
    parsed_hands: list[HandObservation] = []

    for idx, hand in enumerate(raw_hands):
        if not isinstance(hand, (list, tuple)):
            return (
                (),
                DetectionErrorKind.MALFORMED_RESULT,
                f"Hand {idx} landmarks entry is not a sequence.",
            )
        if len(hand) != LANDMARKS_PER_HAND:
            return (
                (),
                DetectionErrorKind.MALFORMED_RESULT,
                f"Hand {idx} has {len(hand)} landmarks (expected {LANDMARKS_PER_HAND}).",
            )

        points: list[LandmarkPoint] = []
        for lm_idx, lm in enumerate(hand):
            x = getattr(lm, "x", None)
            y = getattr(lm, "y", None)
            z = getattr(lm, "z", None)
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y, z)):
                return (
                    (),
                    DetectionErrorKind.MALFORMED_RESULT,
                    f"Hand {idx} landmark {lm_idx} contains non-finite or missing coordinates.",
                )
            points.append(LandmarkPoint(x=float(x), y=float(y), z=float(z)))

        handedness, score = _extract_handedness(raw_handedness, idx)
        parsed_hands.append(
            HandObservation(
                landmarks=tuple(points),
                handedness=handedness,
                handedness_score=score,
            )
        )

    return tuple(parsed_hands), DetectionErrorKind.NONE, ""


def _default_video_detector_factory(
    model_path: Path,
    config: HandDetectorConfig,
) -> object:
    """Create a local MediaPipe Tasks HandLandmarker in VIDEO running mode."""
    from mediapipe.tasks import python as mp_tasks  # noqa: PLC0415
    from mediapipe.tasks.python import vision  # noqa: PLC0415

    options = vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=config.num_hands,
        min_hand_detection_confidence=config.min_hand_detection_confidence,
        min_hand_presence_confidence=config.min_hand_presence_confidence,
        min_tracking_confidence=config.min_tracking_confidence,
    )
    return vision.HandLandmarker.create_from_options(options)


def _default_image_builder(rgb: np.ndarray) -> object:
    import mediapipe as mp  # noqa: PLC0415

    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


class HandLandmarkDetector:
    """Sequential VIDEO-mode hand landmark detector tied to session epochs."""

    def __init__(
        self,
        config: HandDetectorConfig | None = None,
        model_path: Path | None = None,
        expected_sha256: str | None = EXPECTED_MODEL_SHA256,
        detector_factory: Callable[[Path, HandDetectorConfig], object] | None = None,
        image_builder: Callable[[np.ndarray], object] | None = None,
    ) -> None:
        self.config = config if config is not None else HandDetectorConfig()
        self._model_path = model_path
        self._expected_sha256 = expected_sha256
        self._detector_factory = detector_factory
        self._image_builder = image_builder

        self._detector: object | None = None
        self._active_epoch: int | None = None
        self._last_timestamp_ms: int | None = None
        self.recreate_count = 0

    def _ensure_detector(self, epoch: int) -> tuple[object | None, str]:
        if self._detector is not None and self._active_epoch == epoch:
            return self._detector, ""

        # Session boundary: close previous detector and reset timestamp monotonicity.
        self.close()
        resolved = resolve_model_path() if self._model_path is None else Path(self._model_path).resolve()

        if self._detector_factory is None:
            validation = validate_model_file(resolved, expected_sha256=self._expected_sha256)
            if validation.status is not ModelStatus.OK:
                return None, validation.message
            factory = _default_video_detector_factory
        else:
            factory = self._detector_factory

        try:
            self._detector = factory(resolved, self.config)
            self._active_epoch = epoch
            self._last_timestamp_ms = None
            self.recreate_count += 1
            return self._detector, ""
        except Exception as exc:  # noqa: BLE001
            self._detector = None
            self._active_epoch = None
            return None, f"Could not create hand detector ({type(exc).__name__})."

    def reset_session(self, epoch: int) -> None:
        """Close the current detector at a session boundary."""
        del epoch
        self.close()

    def close(self) -> None:
        """Close the underlying detector and clear monotonic timestamp state."""
        close_detector(self._detector)
        self._detector = None
        self._active_epoch = None
        self._last_timestamp_ms = None

    def detect_frame(self, packet: FramePacket) -> FrameLandmarks:
        """Run VIDEO-mode inference on one FramePacket and preserve its IDs."""
        detector, err = self._ensure_detector(packet.epoch)
        ts_ms = to_strictly_increasing_ms(packet.timestamp_s, self._last_timestamp_ms)

        if detector is None:
            return FrameLandmarks(
                epoch=packet.epoch,
                sequence=packet.sequence,
                timestamp_s=packet.timestamp_s,
                timestamp_ms=ts_ms,
                width=packet.width,
                height=packet.height,
                hands=(),
                error_kind=DetectionErrorKind.DETECTOR_UNAVAILABLE,
                error_message=err,
            )

        try:
            rgb = bgr_to_rgb_contiguous(packet.bgr)  # type: ignore[arg-type]
            builder = self._image_builder if self._image_builder is not None else _default_image_builder
            mp_image = builder(rgb)
            self._last_timestamp_ms = ts_ms
            raw_result = detector.detect_for_video(mp_image, ts_ms)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001
            return FrameLandmarks(
                epoch=packet.epoch,
                sequence=packet.sequence,
                timestamp_s=packet.timestamp_s,
                timestamp_ms=ts_ms,
                width=packet.width,
                height=packet.height,
                hands=(),
                error_kind=DetectionErrorKind.INFERENCE_ERROR,
                error_message=f"Hand detection failed ({type(exc).__name__}).",
            )

        hands, error_kind, error_msg = parse_hand_landmarks(raw_result)
        return FrameLandmarks(
            epoch=packet.epoch,
            sequence=packet.sequence,
            timestamp_s=packet.timestamp_s,
            timestamp_ms=ts_ms,
            width=packet.width,
            height=packet.height,
            hands=hands,
            error_kind=error_kind,
            error_message=error_msg,
        )


class LatestObservationMailbox:
    """Thread-safe capacity-1 mailbox holding only the newest FrameLandmarks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: FrameLandmarks | None = None
        self._published = 0
        self._dropped = 0

    def put(self, observation: FrameLandmarks) -> bool:
        with self._lock:
            replaced = self._latest is not None
            if replaced:
                self._dropped += 1
            self._latest = observation
            self._published += 1
            return replaced

    def take(self, min_epoch: int | None = None) -> FrameLandmarks | None:
        with self._lock:
            obs = self._latest
            self._latest = None
            if obs is None:
                return None
            if min_epoch is not None and obs.epoch < min_epoch:
                return None
            return obs

    def clear(self) -> None:
        with self._lock:
            self._latest = None

    def stats(self) -> tuple[int, int]:
        with self._lock:
            return self._published, self._dropped


# Standard 21-point MediaPipe hand skeleton connections.
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm arches
    (5, 9), (9, 13), (13, 17),
)

KEY_LANDMARK_LABELS: dict[int, str] = {
    0: "0",
    4: "4",
    8: "8",
    12: "12",
}

RETAINED_FINGERTIP_INDICES: tuple[int, ...] = (4, 8, 12, 16, 20)


def observations_match_frame(
    observations: FrameLandmarks | None,
    epoch: int,
    sequence: int,
) -> bool:
    """Return True only when ``observations`` belongs to the exact frame ID."""
    if observations is None:
        return False
    return observations.epoch == epoch and observations.sequence == sequence
