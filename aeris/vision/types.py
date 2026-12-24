"""Immutable data types for Phase 3 hand landmark observations.

Pure standard-library module with no Qt, OpenCV, or MediaPipe imports.
Observations always carry the source frame's epoch, sequence, monotonic
timestamp, and unmirrored frame dimensions. Handedness and list order are
never treated as user or control-hand identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

LANDMARKS_PER_HAND = 21


class DetectionErrorKind(str, Enum):
    """Typed error categories for hand landmark detection."""

    NONE = "none"
    MALFORMED_RESULT = "malformed_result"
    INFERENCE_ERROR = "inference_error"
    DETECTOR_UNAVAILABLE = "detector_unavailable"


@dataclass(frozen=True)
class HandDetectorConfig:
    """Configurable MediaPipe Hand Landmarker parameters (starting trial values)."""

    num_hands: int = 2
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


@dataclass(frozen=True)
class LandmarkPoint:
    """Single normalized 3D hand landmark coordinate from an unmirrored frame."""

    x: float
    y: float
    z: float


@dataclass(frozen=True)
class HandObservation:
    """Validated 21-landmark observation for a single detected hand."""

    landmarks: tuple[LandmarkPoint, ...]
    handedness: str | None = None
    handedness_score: float | None = None


@dataclass(frozen=True)
class FrameLandmarks:
    """Immutable landmark result tied to one specific captured FramePacket."""

    epoch: int
    sequence: int
    timestamp_s: float
    timestamp_ms: int
    width: int
    height: int
    hands: tuple[HandObservation, ...]
    error_kind: DetectionErrorKind = DetectionErrorKind.NONE
    error_message: str = ""


ALLOWED_MARKER_IDS: tuple[int, ...] = (7, 23)


@dataclass(frozen=True)
class MarkerCorner:
    """Single ArUco corner coordinate in unmirrored source pixel space."""

    x: float
    y: float


@dataclass(frozen=True)
class MarkerObservation:
    """Validated ArUco marker observation on an unmirrored analysis frame."""

    marker_id: int
    corners: tuple[MarkerCorner, MarkerCorner, MarkerCorner, MarkerCorner]
    center_x: float
    center_y: float
    area_px: float
    perimeter_px: float
    aspect_ratio: float


@dataclass(frozen=True)
class FrameMarkers:
    """Immutable marker detections tied to one specific source frame."""

    epoch: int
    sequence: int
    timestamp_s: float
    width: int
    height: int
    markers: tuple[MarkerObservation, ...]
    unexpected_ids: tuple[int, ...] = ()
    duplicate_ids: tuple[int, ...] = ()
    rejected_invalid_count: int = 0


UNMIRRORED_ANALYSIS = "unmirrored_analysis"


class FusionStatus(str, Enum):
    """Explicit outcome of attempting to fuse hand and marker results for one frame."""

    MATCHED = "matched"
    MISSING_HAND = "missing_hand"
    MISSING_MARKER = "missing_marker"
    INCONSISTENT_FRAME = "inconsistent_frame"


@dataclass(frozen=True)
class FusedFrame:
    """Immutable merged observation strictly tied to one unmirrored source frame."""

    status: FusionStatus
    epoch: int
    sequence: int
    timestamp_s: float
    width: int
    height: int
    hand_result: FrameLandmarks | None
    marker_result: FrameMarkers | None
    coordinate_convention: str = UNMIRRORED_ANALYSIS
    reason: str = ""

    @property
    def is_uncertain(self) -> bool:
        return self.status is not FusionStatus.MATCHED
